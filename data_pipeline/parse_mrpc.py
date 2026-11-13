#!/usr/bin/env python3
"""
MRPC Raw GLUE -> AMR Graph Parsing Pipeline.
============================================
Converts raw GLUE MRPC sentence pairs into structured AMR graphs using amrlib.
Optimized for 4GB VRAM laptop GPUs (greedy decoding, streaming chunk writes).

Outputs for each split (validation, test, train):
  - data/mrpc/{split}_s1.penman
  - data/mrpc/{split}_s2.penman
  - data/mrpc/{split}_pairs.jsonl
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Any

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Offline HF tokenizers
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

RAW_MRPC_DIR = PROJECT_ROOT / "data" / "raw_glue" / "mrpc"
PROCESSED_MRPC_DIR = PROJECT_ROOT / "data" / "mrpc"


def parse_mrpc_split(
    parser_engine,
    split_name: str,
    raw_filename: str,
    batch_size: int = 16,
) -> None:
    raw_path = RAW_MRPC_DIR / raw_filename
    if not raw_path.exists():
        print(f"[!] Raw file not found: {raw_path}")
        return

    # Standardize split prefix: validation -> dev
    prefix = "dev" if split_name == "validation" else split_name
    out_s1_path = PROCESSED_MRPC_DIR / f"{prefix}_s1.penman"
    out_s2_path = PROCESSED_MRPC_DIR / f"{prefix}_s2.penman"
    out_pairs_path = PROCESSED_MRPC_DIR / f"{prefix}_pairs.jsonl"

    print(f"\n[MRPC Pipeline] Processing '{split_name}' -> '{prefix}_*'...")
    records: List[Dict[str, Any]] = []
    with open(raw_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line.strip()))

    total = len(records)
    print(f"  Total sentence pairs to parse: {total}")

    # Remove existing files before writing fresh
    for p in (out_s1_path, out_s2_path, out_pairs_path):
        if p.exists():
            p.unlink()

    t0 = time.time()
    chunk_size = 64  # Write to disk every 64 pairs (128 sentences)

    with open(out_s1_path, "a", encoding="utf-8") as f_s1, \
         open(out_s2_path, "a", encoding="utf-8") as f_s2, \
         open(out_pairs_path, "a", encoding="utf-8") as f_pairs:

        for i in range(0, total, chunk_size):
            chunk = records[i : i + chunk_size]
            s1_sents = [item["sentence1"] for item in chunk]
            s2_sents = [item["sentence2"] for item in chunk]

            # Batch parse s1 and s2
            s1_penmans = parser_engine.parse_sentences(s1_sents)
            s2_penmans = parser_engine.parse_sentences(s2_sents)

            for item, p1, p2 in zip(chunk, s1_penmans, s2_penmans):
                idx = item.get("idx", i)
                lbl = item.get("label", -1)
                s1_text = item["sentence1"]
                s2_text = item["sentence2"]

                # Format s1 penman
                p1_clean = p1.strip()
                s1_block = f"# ::id mrpc_{prefix}_{idx}_s1\n# ::pair_id {idx}\n# ::pair_role s1\n# ::label {lbl}\n# ::snt {s1_text}\n{p1_clean}\n\n"
                f_s1.write(s1_block)

                # Format s2 penman
                p2_clean = p2.strip()
                s2_block = f"# ::id mrpc_{prefix}_{idx}_s2\n# ::pair_id {idx}\n# ::pair_role s2\n# ::label {lbl}\n# ::snt {s2_text}\n{p2_clean}\n\n"
                f_s2.write(s2_block)

                # Format JSONL pair
                pair_obj = {
                    "idx": idx,
                    "label": lbl,
                    "sentence1": s1_text,
                    "sentence2": s2_text,
                    "penman1": p1_clean,
                    "penman2": p2_clean,
                }
                f_pairs.write(json.dumps(pair_obj) + "\n")

            f_s1.flush()
            f_s2.flush()
            f_pairs.flush()

            done = min(i + chunk_size, total)
            elapsed = max(time.time() - t0, 1e-4)
            speed = done / elapsed
            eta_min = (total - done) / speed / 60 if speed > 0 else 0
            pct = (done / total) * 100
            print(f"  [{prefix.upper():>4}] {done:>5}/{total} ({pct:>5.1f}%) | {speed * 2:>4.1f} sents/s | ETA: {eta_min:.1f}m")

    print(f"  [+] Complete: {total} MRPC pairs saved to {PROCESSED_MRPC_DIR}")


def main():
    PROCESSED_MRPC_DIR.mkdir(parents=True, exist_ok=True)

    from data_pipeline.amr_parser import AMRParserEngine
    parser = AMRParserEngine(batch_size=16, num_beams=1)

    # 1. Validation (408 pairs)
    parse_mrpc_split(parser, "validation", "validation.jsonl", batch_size=16)

    # 2. Test (1,725 pairs)
    parse_mrpc_split(parser, "test", "test.jsonl", batch_size=16)

    # 3. Train (3,668 pairs)
    parse_mrpc_split(parser, "train", "train.jsonl", batch_size=16)

    print("\n[+] All MRPC splits successfully parsed into AMR graphs!")


if __name__ == "__main__":
    main()

