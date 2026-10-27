#!/usr/bin/env python3
"""
RGSSM Inference CLI Script
==========================

Run inference on AMR graphs using a trained RGSSM checkpoint.

Usage:
    # 1. Single AMR prediction from a string:
    python scripts/infer.py --checkpoint checkpoints/best.pt --amr "(w / want-01 :ARG0 (b / boy) :ARG1 (g / go-02 :ARG0 b))"

    # 2. Predict on an entire test/eval AMR file:
    python scripts/infer.py --checkpoint checkpoints/best.pt --file data/amr3.0/test.txt

    # 3. Specify custom stage (e.g. Stage C) or custom labels:
    python scripts/infer.py --checkpoint checkpoints/best.pt --stage C --file data/sst2/test.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from rgssm.data import load_amr_corpus
from rgssm.inference import RGSSMPredictor
from rgssm.utils import get_logger

log = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Run RGSSM model inference")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best.pt",
        help="Path to checkpoint file (default: checkpoints/best.pt)",
    )
    parser.add_argument(
        "--concept-vocab",
        type=str,
        default="checkpoints/concept_vocab.json",
        help="Path to saved concept vocabulary JSON",
    )
    parser.add_argument(
        "--relation-vocab",
        type=str,
        default="checkpoints/relation_vocab.json",
        help="Path to saved relation vocabulary JSON",
    )
    parser.add_argument(
        "--amr",
        type=str,
        default=None,
        help="A raw AMR PENMAN string to classify",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to a .txt/.amr file containing one or more AMR graphs",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="A",
        choices=["A", "B", "C"],
        help="Model stage: A (single-order), B (multi-order), or C (multi-order + bias)",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="graph_classification",
        help="Task type (default: graph_classification)",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=2,
        help="Number of classes (default: 2)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        log.error(f"Checkpoint not found at: {checkpoint_path}")
        return 1

    concept_vocab_path = Path(args.concept_vocab)
    relation_vocab_path = Path(args.relation_vocab)

    if not concept_vocab_path.exists() or not relation_vocab_path.exists():
        log.error(
            f"Vocab files not found: {concept_vocab_path} or {relation_vocab_path}. "
            f"Ensure training was completed and vocabs were saved to checkpoints directory."
        )
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Loading RGSSM predictor on {device}...")

    predictor = RGSSMPredictor.from_checkpoint(
        checkpoint_path=str(checkpoint_path),
        concept_vocab_path=str(concept_vocab_path),
        relation_vocab_path=str(relation_vocab_path),
        task=args.task,
        num_classes=args.num_classes,
        stage=args.stage,
        device=device,
        label_names={0: "class 0 (negative)", 1: "class 1 (positive)"} if args.num_classes == 2 else None,
    )

    if args.amr:
        log.info("Classifying single AMR input:")
        pred_label, probs = predictor.predict(args.amr)
        label_name = f" ({predictor.label_names[pred_label]})" if predictor.label_names else ""
        print(f"\n--- Prediction Result ---")
        print(f"Predicted Label: {pred_label}{label_name}")
        print(f"Confidence:      {probs[pred_label]:.2%}")
        print(f"Probabilities:   {probs}")
        return 0

    if args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            log.error(f"Data file not found: {file_path}")
            return 1

        log.info(f"Loading AMR graphs from {file_path}...")
        graphs = load_amr_corpus(str(file_path))
        log.info(f"Loaded {len(graphs)} graphs. Running batch inference...")

        results = predictor.predict_batch(graphs, batch_size=32)

        correct = 0
        has_labels = False
        print("\n" + "=" * 60)
        print(f"{'Graph Index':<12} | {'Predicted':<10} | {'True Label':<10} | {'Confidence':<10}")
        print("-" * 60)

        for i, (g, res) in enumerate(zip(graphs, results)):
            true_lbl = getattr(g, "label", None)
            true_str = str(true_lbl) if true_lbl is not None else "N/A"
            if true_lbl is not None:
                has_labels = True
                if res["label"] == true_lbl:
                    correct += 1

            if i < 20:  # print first 20 in terminal
                print(f"{i:<12} | {res['label']:<10} | {true_str:<10} | {res['confidence']:.2%}")

        if len(graphs) > 20:
            print(f"... and {len(graphs) - 20} more graphs.")

        print("=" * 60)
        if has_labels:
            acc = correct / len(graphs)
            print(f"Total Accuracy: {acc:.2%} ({correct}/{len(graphs)} correct)")
        print(f"Completed inference on {len(graphs)} graphs.")
        return 0

    # If neither --amr nor --file was given
    print("Please provide either --amr '<string>' or --file <path/to/amr.txt>")
    return 1


if __name__ == "__main__":
    sys.exit(main())
