#!/usr/bin/env python3
"""Step 2: from-scratch denoising probe, param-matched, bucketed.
Smoke: python scripts/step2_probe.py --smoke   |   Full: python scripts/step2_probe.py"""
import argparse, json, collections
import numpy as np, torch
from pathlib import Path
from torch.utils.data import DataLoader
from rgssm.data import (AMRDataset, ConceptVocab, RelationVocab, load_amr_corpus,
                        collate_amr_batch, apply_denoising_corruption)
from rgssm.models import build_rgssm
from rgssm.baselines import build_gnn_baseline, build_graph_transformer_baseline
from rgssm.training import RGSSMTrainer, eval_step
from rgssm.evaluation import classify_reentrancy, classify_dependency
from rgssm.utils import seed_everything, get_device

ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true")
ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--steps", type=int, default=1500)
a = ap.parse_args()
seeds = [42] if a.smoke else [42, 43, 44][:a.seeds]
steps = 150 if a.smoke else a.steps
models = ["rgssm_C", "gt"] if a.smoke else ["rgssm_A", "rgssm_B", "rgssm_C", "gcn", "gat", "gt"]
dev = get_device()
train_g = load_amr_corpus("data/sst2/train.penman"); val_g = load_amr_corpus("data/sst2/dev.penman")
for g in train_g: g.label = None
for g in val_g:   g.label = None
cv = ConceptVocab.from_graphs(train_g); rv = RelationVocab.from_graphs(train_g)
D, L = 192, 3
def np_(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)
def build(name, d, l):
    kw = dict(vocab_size=len(cv), num_relations=len(rv), task="denoising", d_model=d, n_layers=l, dropout=0.2)
    if name.startswith("rgssm"): return build_rgssm(stage=name[-1], graph_readout="mean", **kw)
    if name in ("gcn", "gat"): return build_gnn_baseline(gnn_type=name, n_heads=4, **kw)
    return build_graph_transformer_baseline(n_heads=4, **kw)
target = np_(build("rgssm_C", D, L)); shapes = {}
for name in models:
    if name.startswith("rgssm"): shapes[name] = (D, L)
    else:
        best = None
        for dc in [192, 256, 320, 384, 448]:
            for lc in [2, 4, 6, 8, 10, 12]:
                p = np_(build(name, dc, lc))
                if best is None or abs(p - target) < abs(best[2] - target): best = (dc, lc, p)
                if p > target * 1.15: break
        shapes[name] = (best[0], best[1])
print(f"RGSSM-C denoising target {target/1e6:.2f}M | shapes {shapes}")

buckets = {}
for g in val_g:
    buckets.setdefault(classify_reentrancy(g).value, []).append(g)
    buckets.setdefault(classify_dependency(g).value, []).append(g)

@torch.no_grad()
def bucket_eval(model, graphs):
    ds = AMRDataset(graphs); ds.bind_vocab(cv, rv)
    ld = DataLoader(ds, 32, shuffle=False, collate_fn=lambda s: collate_amr_batch(s, cv, rv))
    model.eval(); lo, ac = [], []
    for b in ld:
        b = {k: v.to(dev) for k, v in b.items() if torch.is_tensor(v)}
        c, m = apply_denoising_corruption(b["concept_ids"], b["padding_mask"], mask_idx=cv.mask_idx, vocab_size=len(cv))
        b["concept_ids"] = c; b["corruption_mask"] = m
        r = eval_step(model, b, use_amp=True, amp_dtype=torch.float16)
        lo.append(r["loss"]); ac.append(r["accuracy"])
    return float(np.mean(lo)), float(np.mean(ac))

rows = []
for name in models:
    d, l = shapes[name]
    for seed in seeds:
        seed_everything(seed)
        m = build(name, d, l).to(dev)
        tr = RGSSMTrainer(m, AMRDataset(train_g), AMRDataset(val_g), cv, rv, task="denoising",
            batch_size=32, lr=3e-4, weight_decay=0.02, warmup_steps=200, max_steps=steps,
            eval_every=max(50, steps // 10), patience=8, use_amp=True, amp_dtype="fp16",
            label_smoothing=0.0, use_rdrop=False, dropedge=0.05, use_ema=False,
            checkpoint_dir=f"checkpoints/probe/{name}/{seed}", log_every=1000)
        tr.train()
        ol, oa = bucket_eval(m, val_g)
        per = {k: bucket_eval(m, gs) for k, gs in buckets.items()}
        rows.append(dict(model=name, seed=seed, overall_loss=ol, overall_acc=oa,
                         **{f"{k}_acc": v[1] for k, v in per.items()}, **{f"{k}_loss": v[0] for k, v in per.items()}))
        print(f"{name} seed{seed} overall loss {ol:.3f} acc {oa:.3f}")
Path("probe_results.json").write_text(json.dumps(rows, indent=2))
agg = collections.defaultdict(list)
for r in rows: agg[r["model"]].append(r)
if "rgssm_C" in agg and "rgssm_B" in agg:
    print("\n=== RQ2: (C - B) denoising acc per bucket ===")
    for k in buckets:
        c = np.mean([r[f"{k}_acc"] for r in agg["rgssm_C"]]); b = np.mean([r[f"{k}_acc"] for r in agg["rgssm_B"]])
        print(f"{k:18s} C-B = {c-b:+.4f}")
print("done")