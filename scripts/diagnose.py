#!/usr/bin/env python3
"""Step 0 diagnostic: environment + prediction distributions + available data."""
import sys, platform
from pathlib import Path
from collections import Counter

print("=== ENV ===")
print("python:", sys.version.split()[0], "| OS:", platform.system())
try:
    import torch
    print("torch:", torch.__version__, "| cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0),
              f"({torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB)")
except Exception as e:
    print("torch import failed:", e)

print("\n=== PREDICTION DISTRIBUTIONS (collapse detector) ===")
sub = Path("glue_submissions")
for tsv in sorted(sub.glob("*.tsv")):
    try:
        lines = tsv.read_text().splitlines()[1:]
        preds = [l.split("\t")[1].strip() for l in lines if "\t" in l]
        c = Counter(preds)
        total = sum(c.values())
        flag = "  <-- COLLAPSE (one class)" if len(c) == 1 else ""
        print(f"{tsv.name:12s} n={total:5d}  {dict(c)}{flag}")
    except Exception as e:
        print(f"{tsv.name}: {e}")

print("\n=== AVAILABLE DATA ===")
data = Path("data")
if data.exists():
    for d in sorted(data.iterdir()):
        if d.is_dir():
            files = [f.name for f in d.glob("*.penman")]
            print(f"{d.name:10s}: {files}")
else:
    print("no data/ dir found")