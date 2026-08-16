#!/usr/bin/env python3
"""
RGSSM Training Entry Point
===========================

Train the RGSSM model with denoising pretraining on AMR graphs.

Usage:
    python scripts/train.py                            # defaults (Stage A)
    python scripts/train.py model.stage=C              # Stage C
    python scripts/train.py model.d_model=512          # smaller model
    python scripts/train.py training.max_steps=5000    # fewer steps

Uses the built-in sample AMR graphs by default (for development).
Set data.amr_dir=/path/to/amr3.0 for full corpus training.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on the path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from rgssm.data.amr_parser import load_amr_corpus, load_sample_graphs
from rgssm.data.collate import ConceptVocab, RelationVocab
from rgssm.data.dataset import AMRDataset
from rgssm.models.backbone import build_rgssm
from rgssm.training.trainer import RGSSMTrainer
from rgssm.utils.config import config_to_dataclass, ensure_dirs, load_config
from rgssm.utils.device import get_device, seed_everything
from rgssm.utils.logging import get_logger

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

    # Load data
    if typed.data.amr_dir is not None:
        log.info(f"Loading AMR corpus from {typed.data.amr_dir}")
        graphs = load_amr_corpus(typed.data.amr_dir)
    else:
        log.info("No AMR corpus specified, using built-in samples")
        graphs = load_sample_graphs()

    # Split into train / val
    n = len(graphs)
    ratios = typed.data.split_ratios
    train_end = int(n * ratios[0])
    val_end = train_end + int(n * ratios[1])

    train_graphs = graphs[:train_end] if train_end > 0 else graphs
    val_graphs = graphs[train_end:val_end] if val_end > train_end else None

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

    # Build model
    model = build_rgssm(
        stage=typed.model.stage,
        task="denoising",
        vocab_size=len(concept_vocab),
        d_model=typed.model.d_model,
        n_layers=typed.model.n_layers,
        d_state=typed.model.d_state,
        d_conv=typed.model.d_conv,
        expand=typed.model.expand,
        dropout=typed.model.dropout,
        use_cuda_mamba=device.type == "cuda",
        num_relations=len(relation_vocab),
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
    )

    final_metrics = trainer.train()
    log.info(f"Final metrics: {final_metrics}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
