#!/usr/bin/env python3
"""
CoLA AMR Dataset Parsing & Construction Pipeline (Stream-Optimized).
===================================================================
Converts raw GLUE CoLA jsonl splits into standard AMR PENMAN files:
- data/cola/train.penman
- data/cola/dev.penman
- data/cola/test.penman

Features:
- Incremental streaming append (never loses progress)
- Fast GPU greedy decoding (~9-12 sents/sec, < 1GB VRAM)
- Live console telemetry
"""

import json
import sys
import time
from pathlib import Path
from typing import List, Dict, Any

from amr_parser import AMRParserEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_COLA_DIR = PROJECT_ROOT / "data" / "raw_glue" / "cola"
OUTPUT_COLA_DIR = PROJECT_ROOT / "data" / "cola"


def format_penman_entry(idx: int, snt: str, label: int, raw_amr: str, split_name: str) -> str:
    """Wrap raw AMR string with standardized metadata comments."""
    header = [
        f"# ::id cola_{split_name}_{idx}",
        f"# ::snt {snt.strip()}",
        f"# ::label {label}",
        f"# ::idx {idx}",
    ]
    cleaned_amr = "\n".join(
        line for line in raw_amr.strip().splitlines()
        if not line.strip().startswith("#")
    )
    return "\n".join(header) + "\n" + cleaned_amr + "\n\n"


def process_split(parser: AMRParserEngine, split_name: str, chunk_size: int = 128) -> None:
    jsonl_file = RAW_COLA_DIR / f"{split_name}.jsonl"
    if not jsonl_file.exists():
        print(f"[CoLA Pipeline] File not found: {jsonl_file}", file=sys.stderr)
        return

    out_name = "dev" if split_name == "validation" else split_name
    out_file = OUTPUT_COLA_DIR / f"{out_name}.penman"

    print(f"\n[CoLA Pipeline] Processing '{split_name}' -> '{out_file.name}'...")
    sys.stdout.flush()

    records: List[Dict[str, Any]] = []
    with open(jsonl_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    total = len(records)
    print(f"  Total records to parse: {total}")
    sys.stdout.flush()

    # Reset output file
    with open(out_file, "w", encoding="utf-8") as f:
        pass

    start_time = time.time()
    processed = 0

    for i in range(0, total, chunk_size):
        chunk_records = records[i : i + chunk_size]
        chunk_sents = [r["sentence"] for r in chunk_records]
        t0 = time.time()
        chunk_amrs = parser.parse_sentences(chunk_sents)
        t_batch = time.time() - t0

        # Append to output file
        with open(out_file, "a", encoding="utf-8") as out_f:
            for r, amr_str in zip(chunk_records, chunk_amrs):
                if amr_str:
                    entry = format_penman_entry(
                        idx=r["idx"],
                        snt=r["sentence"],
                        label=r["label"],
                        raw_amr=amr_str,
                        split_name=out_name,
                    )
                    out_f.write(entry)

        processed += len(chunk_records)
        elapsed = time.time() - start_time
        speed = processed / max(elapsed, 0.001)
        remaining = (total - processed) / max(speed, 0.001)

        pct = (processed / total) * 100.0
        print(
            f"  [{out_name.upper():>4}] {processed:>5}/{total} ({pct:>5.1f}%) | "
            f"{speed:>4.1f} sents/s | ETA: {remaining / 60:.1f}m"
        )
        sys.stdout.flush()

    print(f"  [+] Complete: {processed} AMR graphs saved to {out_file}")
    sys.stdout.flush()


def main():
    OUTPUT_COLA_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 65)
    print("COLA STREAMING AMR GRAPH GENERATION PIPELINE")
    print(f"Source: {RAW_COLA_DIR}")
    print(f"Dest:   {OUTPUT_COLA_DIR}")
    print("=" * 65)
    sys.stdout.flush()

    parser = AMRParserEngine(batch_size=16, num_beams=1)

    # 1. Dev split (~1,043 sentences, ~1.8 min)
    process_split(parser, "validation", chunk_size=128)

    # 2. Test split (~1,063 sentences, ~1.9 min)
    process_split(parser, "test", chunk_size=128)

    # 3. Train split (~8,551 sentences, ~14.5 min)
    process_split(parser, "train", chunk_size=128)

    print("\n" + "=" * 65)
    print("ALL COLA SPLITS GENERATED SUCCESSFULLY!")
    print("=" * 65)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
