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
from pathlib import Path

# Ensure project root is on the path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from rgssm.data import AMRDataset, ConceptVocab, RelationVocab, load_amr_corpus, load_sample_graphs
from rgssm.models import build_rgssm
from rgssm.training import RGSSMTrainer
from rgssm.utils import config_to_dataclass, ensure_dirs, get_device, get_logger, load_config, seed_everything

log = get_logger(__name__)


def main() -> int:
    # Parse CLI overrides from sys.argv
    overrides = [arg for arg in sys.argv[1:] if "=" in arg]
    cfg = load_config("default", overrides=overrides if overrides else None)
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

    if typed.data.amr_dir is not None:
        data_path = Path(typed.data.amr_dir)
        log.info(f"Loading AMR data from {data_path}")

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
    else:
        log.info("No AMR corpus specified, using built-in samples")
        graphs = load_sample_graphs()
        train_graphs = graphs
        val_graphs = graphs

    # If we have very few graphs (dev mode), use all for both
    if len(train_graphs) < 3:
        log.warning("Very few training graphs — using all graphs for both train and val")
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

    # Build model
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
    )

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
    )

    final_metrics = trainer.train()
    log.info(f"Final metrics: {final_metrics}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
