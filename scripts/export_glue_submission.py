#!/usr/bin/env python3
"""
Official GLUE Leaderboard Submission Exporter.
==============================================
Generates TSV prediction files formatted according to the official GLUE specifications:
https://gluebenchmark.com/faq

File format per task:
  - CoLA.tsv:  index <tab> prediction (0 or 1)
  - SST-2.tsv: index <tab> prediction (0 or 1)
  - MRPC.tsv:  index <tab> prediction (0 or 1)
  - RTE.tsv:   index <tab> prediction (entailment or not_entailment)
  - WNLI.tsv:  index <tab> prediction (0 or 1)
  - STS-B.tsv: index <tab> prediction (float between 0.000 and 5.000)

Usage:
  # Export CoLA predictions:
  python scripts/export_glue_submission.py --task cola --checkpoint checkpoints/cola/best.pt --test-file data/cola/test.penman

  # Package all generated TSVs into a zip for upload:
  python scripts/export_glue_submission.py --package-zip
"""

import argparse
import sys
import zipfile
from pathlib import Path
from typing import List, Dict, Any

import torch
from rgssm.data import load_amr_corpus, ConceptVocab, RelationVocab
from rgssm.inference import RGSSMPredictor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUBMISSION_DIR = PROJECT_ROOT / "glue_submissions"

TASK_FILENAMES = {
    "cola": "CoLA.tsv",
    "sst2": "SST-2.tsv",
    "mrpc": "MRPC.tsv",
    "rte": "RTE.tsv",
    "wnli": "WNLI.tsv",
    "stsb": "STS-B.tsv",
}

RTE_LABEL_MAP = {0: "entailment", 1: "not_entailment"}


def export_task_submission(
    task: str,
    checkpoint_path: str,
    test_file: str,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Path:
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    task_key = task.lower()
    if task_key not in TASK_FILENAMES:
        raise ValueError(f"Unknown GLUE task: {task}. Must be one of {list(TASK_FILENAMES.keys())}")

    tsv_name = TASK_FILENAMES[task_key]
    out_tsv = SUBMISSION_DIR / tsv_name

    ckpt_path = Path(checkpoint_path)
    ckpt_dir = ckpt_path.parent
    c_vocab = ckpt_dir / "concept_vocab.json"
    r_vocab = ckpt_dir / "relation_vocab.json"
    if not c_vocab.exists() or not r_vocab.exists():
        # Fallback to base checkpoints directory
        c_vocab = PROJECT_ROOT / "checkpoints" / "concept_vocab.json"
        r_vocab = PROJECT_ROOT / "checkpoints" / "relation_vocab.json"

    is_pair = task_key in ("mrpc", "rte", "wnli", "stsb")
    if is_pair:
        from rgssm.pair_data import AMRPairDataset
        test_path = Path(test_file)
        if test_path.is_dir():
            s1_file = test_path / "test_s1.penman"
            s2_file = test_path / "test_s2.penman"
        elif "_s1" in test_path.name:
            s1_file = test_path
            s2_file = test_path.parent / test_path.name.replace("_s1", "_s2")
        else:
            s1_file = test_path.parent / "test_s1.penman"
            s2_file = test_path.parent / "test_s2.penman"

        print(f"[{tsv_name}] Loading test pair graphs from: {s1_file.name} + {s2_file.name}")
        pair_dataset = AMRPairDataset.from_paired_files(s1_file, s2_file)
        print(f"[{tsv_name}] Loaded {len(pair_dataset)} test pairs.")

        print(f"[{tsv_name}] Loading checkpoint from: {checkpoint_path}")
        task_type = "pair_regression" if task_key == "stsb" else "pair_classification"
        predictor = RGSSMPredictor.from_checkpoint(
            checkpoint_path=str(ckpt_path),
            concept_vocab_path=str(c_vocab),
            relation_vocab_path=str(r_vocab),
            task=task_type,
            device=device,
        )

        print(f"[{tsv_name}] Running inference...")
        results = predictor.predict_pair_batch(pair_dataset, batch_size=32)

        entries: List[Dict[str, Any]] = []
        for pair_sample, r in zip(pair_dataset.pairs, results):
            graph_idx = pair_sample.pair_id
            pred_val = r["label"]

            if task_key == "rte":
                pred_formatted = RTE_LABEL_MAP.get(int(pred_val), "not_entailment")
            elif task_key == "stsb":
                pred_formatted = f"{float(r.get('score', pred_val)):.3f}"
            else:
                pred_formatted = str(int(pred_val))

            entries.append({"index": graph_idx, "prediction": pred_formatted})
    else:
        print(f"[{tsv_name}] Loading test graphs from: {test_file}")
        graphs = load_amr_corpus(test_file)
        print(f"[{tsv_name}] Loaded {len(graphs)} test graphs.")

        print(f"[{tsv_name}] Loading checkpoint from: {checkpoint_path}")
        predictor = RGSSMPredictor.from_checkpoint(
            checkpoint_path=str(ckpt_path),
            concept_vocab_path=str(c_vocab),
            relation_vocab_path=str(r_vocab),
            task="graph_classification",
            device=device,
        )

        print(f"[{tsv_name}] Running inference...")
        results = predictor.predict_batch(graphs, batch_size=32)

        # Extract indices and predictions
        entries = []
        for idx, (g, r) in enumerate(zip(graphs, results)):
            meta_idx = getattr(g, "metadata", {}).get("idx", None) if hasattr(g, "metadata") else None
            if meta_idx is None and hasattr(g, "penman_graph") and g.penman_graph is not None:
                meta_idx = g.penman_graph.metadata.get("idx", None)

            graph_idx = int(meta_idx) if meta_idx is not None else idx
            pred_val = r["label"]
            pred_formatted = str(int(pred_val))

            entries.append({"index": graph_idx, "prediction": pred_formatted})

    # Sort strictly by index
    entries.sort(key=lambda x: x["index"])

    print(f"[{tsv_name}] Writing {len(entries)} predictions to {out_tsv}...")
    with open(out_tsv, "w", encoding="utf-8") as f:
        f.write("index\tprediction\n")
        for e in entries:
            f.write(f"{e['index']}\t{e['prediction']}\n")

    print(f"[+] Successfully generated official submission file: {out_tsv}")
    return out_tsv


def package_submission_zip() -> Path:
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = SUBMISSION_DIR / "submission.zip"
    
    tsv_files = list(SUBMISSION_DIR.glob("*.tsv"))
    if not tsv_files:
        print("[!] No TSV submission files found to package in glue_submissions/", file=sys.stderr)
        return zip_path

    print(f"Creating submission zip at: {zip_path}")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for tsv in tsv_files:
            print(f"  Adding {tsv.name} ({tsv.stat().st_size} bytes)")
            zf.write(tsv, arcname=tsv.name)

    print(f"[+] Submission ZIP created: {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")
    print("Ready to upload directly to https://gluebenchmark.com/submit")
    return zip_path


def main():
    parser = argparse.ArgumentParser(description="Official GLUE Leaderboard Submission Exporter")
    parser.add_argument("--task", type=str, help="Task name (cola, sst2, mrpc, rte, wnli, stsb)")
    parser.add_argument("--checkpoint", type=str, help="Path to trained checkpoint (.pt)")
    parser.add_argument("--test-file", type=str, help="Path to unlabeled test PENMAN file")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--package-zip", action="store_true", help="Package all generated TSVs into submission.zip")

    args = parser.parse_args()

    if args.task:
        if not args.checkpoint or not args.test_file:
            print("Error: --checkpoint and --test-file are required when specifying --task.", file=sys.stderr)
            sys.exit(1)
        export_task_submission(args.task, args.checkpoint, args.test_file, args.device)

    if args.package_zip:
        package_submission_zip()

    if not args.task and not args.package_zip:
        parser.print_help()


if __name__ == "__main__":
    main()

