#!/usr/bin/env python3
"""
Comprehensive GLUE Raw Data Acquisition Pipeline.
=================================================
Downloads official GLUE benchmark splits (train, validation, test) for:
- CoLA
- MRPC
- RTE
- WNLI
- STS-B

Exports organized splits into:
  data/raw_glue/{task}/{split}.jsonl
"""

import sys
import json
from pathlib import Path
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_GLUE_DIR = PROJECT_ROOT / "data" / "raw_glue"

TASKS = ["cola", "mrpc", "rte", "wnli", "stsb"]

def fetch_and_save_task(task_name: str) -> None:
    task_dir = RAW_GLUE_DIR / task_name
    task_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n[{task_name.upper()}] Loading official GLUE dataset...")
    # HF glue uses 'stsb' for STS-B
    dataset = load_dataset("nyu-mll/glue", task_name)
    
    for split_name in dataset.keys():
        split_data = dataset[split_name]
        out_file = task_dir / f"{split_name}.jsonl"
        print(f"  -> Split '{split_name}': {len(split_data)} samples. Writing to {out_file.name}...")
        
        with open(out_file, "w", encoding="utf-8") as f:
            for item in split_data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                
    print(f"[{task_name.upper()}] All splits saved to {task_dir}")

def main():
    RAW_GLUE_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 65)
    print("ACQUIRING OFFICIAL GLUE BENCHMARK SPLITS (HUGGINGFACE NY-MLL)")
    print(f"Destination: {RAW_GLUE_DIR}")
    print("=" * 65)
    
    for task in TASKS:
        try:
            fetch_and_save_task(task)
        except Exception as e:
            print(f"Error fetching {task}: {e}", file=sys.stderr)
            raise

    print("\n" + "=" * 65)
    print("ALL 5 GLUE DATASETS SUCCESSFULLY ACQUIRED AND SERIALIZED.")
    print("=" * 65)

if __name__ == "__main__":
    main()
