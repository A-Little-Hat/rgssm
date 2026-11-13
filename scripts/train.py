#!/usr/bin/env python3
"""
RGSSM Training Entry Point
===========================

Train the RGSSM model with denoising pretraining or supervised classification on AMR graphs.

Usage:
    python scripts/train.py                                       # defaults (denoising, Stage A)
    python scripts/train.py task.task=graph_classification         # SST-2 classification
    python scripts/train.py model.stage=C task.task=graph_classification task.num_classes=2
    python scripts/train.py model.d_model=512                     # smaller model
    python scripts/train.py training.max_steps=5000               # fewer steps

Uses the built-in sample AMR graphs by default (for development).
Set data.amr_dir=/path/to/amr3.0 for full corpus training.
"""

from __future__ import annotations

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)
from pathlib import Path
import torch

# Ensure project root is on the path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from rgssm.data import AMRDataset, ConceptVocab, RelationVocab, load_amr_corpus, load_sample_graphs
from rgssm.models import build_rgssm
from rgssm.training import RGSSMTrainer
from rgssm.utils import config_to_dataclass, ensure_dirs, get_device, get_logger, load_config, seed_everything

log = get_logger(__name__)


def main() -> int:
    # Parse config name and CLI overrides from sys.argv
    config_name = "default"
    overrides = []
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        arg = args[i]
        if arg.startswith("config=") or arg.startswith("--config="):
            config_name = arg.split("=", 1)[1]
        elif arg == "--config" and i + 1 < len(args):
            config_name = args[i + 1]
            i += 1
        elif "=" in arg:
            overrides.append(arg)
        i += 1

    log.info(f"Loading configuration profile: {config_name}")
    cfg = load_config(config_name, overrides=overrides if overrides else None)
    typed = config_to_dataclass(cfg)

    # Seed & device
    seed_everything(typed.project.seed)
    device = get_device()

    # Ensure output directories exist
    ensure_dirs(typed)

    # Resolve task configuration
    task = typed.task.task
    num_classes = typed.task.num_classes
    log.info(f"Task: {task}" + (f" (num_classes={num_classes})" if "classification" in task else ""))

    # Load data
    train_graphs = []
    val_graphs = None
    test_graphs = None
    is_pair_task = "pair" in task

    if typed.data.amr_dir is not None:
        data_path = Path(typed.data.amr_dir)
        log.info(f"Loading AMR data from {data_path}")

        if is_pair_task:
            from rgssm.pair_data import AMRPairDataset
            train_s1 = data_path / "train_s1.penman"
            train_s2 = data_path / "train_s2.penman"
            val_s1 = data_path / "dev_s1.penman"
            val_s2 = data_path / "dev_s2.penman"

            log.info(f"Loading paired train datasets: {train_s1.name} + {train_s2.name}")
            train_dataset = AMRPairDataset.from_paired_files(train_s1, train_s2)
            log.info(f"Loaded {len(train_dataset):,d} training pairs.")

            val_dataset = None
            if val_s1.is_file() and val_s2.is_file():
                log.info(f"Loading paired validation datasets: {val_s1.name} + {val_s2.name}")
                val_dataset = AMRPairDataset.from_paired_files(val_s1, val_s2)
                log.info(f"Loaded {len(val_dataset):,d} validation pairs.")

            graphs = train_dataset.get_all_graphs() + (val_dataset.get_all_graphs() if val_dataset else [])
        else:
            # Check if amr_dir is a directory with explicit train / val / dev / test split files
            train_file = None
            val_file = None
            test_file = None
            if data_path.is_dir():
                for ext in (".txt", ".amr", ".penman"):
                    for stem in ("train", "training"):
                        cand = data_path / f"{stem}{ext}"
                        if cand.is_file() and train_file is None:
                            train_file = cand
                    for stem in ("val", "valid", "validation", "dev"):
                        cand = data_path / f"{stem}{ext}"
                        if cand.is_file() and val_file is None:
                            val_file = cand
                    for stem in ("test",):
                        cand = data_path / f"{stem}{ext}"
                        if cand.is_file() and test_file is None:
                            test_file = cand

            if train_file is not None:
                log.info(f"Found dedicated train file: {train_file.name}")
                train_graphs = load_amr_corpus(str(train_file))
                if val_file is not None:
                    log.info(f"Found dedicated val/dev file: {val_file.name}")
                    val_graphs = load_amr_corpus(str(val_file))
                if test_file is not None:
                    log.info(f"Found dedicated test file: {test_file.name}")
                graphs = train_graphs + (val_graphs or [])
            else:
                # Single file or directory without predefined split names -> split by ratios
                graphs = load_amr_corpus(str(data_path))
                n = len(graphs)
                ratios = typed.data.split_ratios
                train_end = int(n * ratios[0])
                val_end = train_end + int(n * ratios[1])
                train_graphs = graphs[:train_end] if train_end > 0 else graphs
                val_graphs = graphs[train_end:val_end] if val_end > train_end else None

            train_dataset = AMRDataset(train_graphs)
            val_dataset = AMRDataset(val_graphs) if val_graphs else None
    else:
        log.info("No AMR corpus specified, using built-in samples")
        graphs = load_sample_graphs()
        train_graphs = graphs
        val_graphs = graphs
        train_dataset = AMRDataset(train_graphs)
        val_dataset = AMRDataset(val_graphs) if val_graphs else None

    # Build vocabularies
    concept_vocab = ConceptVocab.from_graphs(graphs)
    relation_vocab = RelationVocab.from_graphs(graphs)

    # Save vocabularies for inference
    vocab_dir = Path(typed.paths.checkpoint_dir)
    vocab_dir.mkdir(parents=True, exist_ok=True)
    concept_vocab.save(str(vocab_dir / "concept_vocab.json"))
    relation_vocab.save(str(vocab_dir / "relation_vocab.json"))
    log.info(f"Saved vocabularies to {vocab_dir}")

    # Bind vocabularies to datasets for fast zero-overhead in-memory collation
    train_dataset.bind_vocab(concept_vocab, relation_vocab)
    if val_dataset is not None:
        val_dataset.bind_vocab(concept_vocab, relation_vocab)
    log.info("Pre-bound vocabularies to dataset samples for zero-overhead in-memory collation.")

    # Build model
    graph_readout = getattr(typed.task, "graph_readout", "mean")
    use_co_scanning = getattr(typed.model, "use_co_scanning", True)
    use_relational_composer = getattr(typed.model, "use_relational_composer", True)
    use_morphemes = getattr(typed.model, "use_morphemes", True)
    use_relational_highway = getattr(typed.model, "use_relational_highway", True)
    use_edge_ssm = getattr(typed.model, "use_edge_ssm", True)
    use_directional_gate = getattr(typed.model, "use_directional_gate", True)
    use_polarity_reflection = getattr(typed.model, "use_polarity_reflection", True)
    model = build_rgssm(
        stage=typed.model.stage,
        task=task,
        vocab_size=len(concept_vocab),
        d_model=typed.model.d_model,
        n_layers=typed.model.n_layers,
        d_state=typed.model.d_state,
        d_conv=typed.model.d_conv,
        expand=typed.model.expand,
        dropout=typed.model.dropout,
        num_relations=len(relation_vocab),
        num_classes=num_classes,
        graph_readout=graph_readout,
        use_co_scanning=use_co_scanning,
        use_relational_composer=use_relational_composer,
        use_morphemes=use_morphemes,
        use_relational_highway=use_relational_highway,
        use_edge_ssm=use_edge_ssm,
        use_directional_gate=use_directional_gate,
        use_polarity_reflection=use_polarity_reflection,
    )

    # Load pretrained backbone if specified
    backbone_ckpt = getattr(getattr(typed, "pretrain", None), "backbone_checkpoint", None)
    if backbone_ckpt:
        ckpt_path = Path(backbone_ckpt)
        if ckpt_path.is_file():
            log.info(f"Loading pretrained backbone weights from {ckpt_path}")
            checkpoint = torch.load(ckpt_path, map_location=device)
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            backbone_state = {}
            for k, v in state_dict.items():
                if k.startswith("backbone."):
                    backbone_state[k[len("backbone."):]] = v
                elif not k.startswith("task_head."):
                    backbone_state[k] = v
            missing, unexpected = model.backbone.load_state_dict(backbone_state, strict=False)
            log.info(f"Loaded backbone checkpoint (missing keys: {len(missing)}, unexpected keys: {len(unexpected)})")
        else:
            log.warning(f"Backbone checkpoint file not found: {ckpt_path}")

    # Train
    trainer = RGSSMTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        concept_vocab=concept_vocab,
        relation_vocab=relation_vocab,
        lr=typed.training.lr,
        weight_decay=typed.training.weight_decay,
        warmup_steps=typed.training.warmup_steps,
        max_steps=typed.training.max_steps,
        batch_size=typed.training.batch_size,
        grad_clip=typed.training.grad_clip,
        accumulation_steps=typed.training.accumulation_steps,
        eval_every=typed.training.eval_every,
        save_every=typed.training.save_every,
        patience=typed.training.patience,
        use_amp=typed.training.use_amp,
        amp_dtype=typed.training.amp_dtype,
        checkpoint_dir=typed.paths.checkpoint_dir,
        log_dir=typed.logging.log_dir,
        log_every=typed.logging.log_every,
        max_nodes=typed.data.max_nodes,
        device=device,
        task=task,
        label_smoothing=getattr(typed.training, "label_smoothing", 0.0),
        use_ema=getattr(typed.training, "use_ema", False),
        ema_decay=getattr(typed.training, "ema_decay", 0.999),
        freeze_backbone_steps=getattr(getattr(typed, "pretrain", None), "freeze_backbone_steps", 0),
        use_rdrop=getattr(typed.training, "use_rdrop", False),
        rdrop_alpha=getattr(typed.training, "rdrop_alpha", 2.0),
        dropedge=getattr(typed.training, "dropedge", 0.0),
        use_curriculum=getattr(typed.training, "use_curriculum", False),
        curriculum_warmup_steps=getattr(typed.training, "curriculum_warmup_steps", 1000),
        curriculum_min_nodes=getattr(typed.training, "curriculum_min_nodes", 3),
        primary_metric=getattr(typed.training, "primary_metric", "accuracy"),
    )

    final_metrics = trainer.train()
    log.info(f"Final metrics: {final_metrics}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
