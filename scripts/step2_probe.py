#!/usr/bin/env python3
"""
Step 2: from-scratch denoising representation probe (param-matched, bucketed).

- Trains RGSSM A/B/C + GCN/GAT/GT from RANDOM INIT on masked-concept denoising.
- Same corpus (SST-2 train graphs, task labels stripped), train-only vocab, same recipe.
- Baselines param-matched (width+depth search) to RGSSM-C denoising params.
- Evaluates overall + per reentrancy/dependency bucket with FIXED eval corruption.
- Reports (C - B) per bucket = the reentrancy-mechanism signature (RQ2).

Smoke: python scripts/step2_probe.py --smoke
Full : python scripts/step2_probe.py --steps 2500 --seeds 3
"""
import argparse, json, time, collections
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader

from rgssm.data import (AMRDataset, ConceptVocab, RelationVocab, load_amr_corpus,
                        collate_amr_batch, apply_denoising_corruption)
from rgssm.models import build_rgssm
from rgssm.baselines import build_gnn_baseline, build_graph_transformer_baseline
from rgssm.training import RGSSMTrainer, eval_step
from rgssm.evaluation import classify_reentrancy, classify_dependency
from rgssm.utils import seed_everything, get_device

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--steps", type=int, default=2500)
a = ap.parse_args()

seeds  = [42] if a.smoke else [42, 43, 44, 45, 46][:a.seeds]
steps  = 150 if a.smoke else a.steps
models = (
    ["rgssm_C", "gt"]
    if a.smoke
    else ["rgssm_A", "rgssm_B", "rgssm_C", "gcn", "gat", "gt"][::-1]
)
dev = get_device()

# ---- corpus: SST-2 graphs as a self-supervised denoising corpus ----
train_g = load_amr_corpus("data/sst2/train.penman")
val_g   = load_amr_corpus("data/sst2/dev.penman")
# denoising is self-supervised: strip task labels so collate won't add a "labels"
# key (train_step dispatches on batch["labels"] presence, not on task).
for g in train_g: g.label = None
for g in val_g:   g.label = None
cv = ConceptVocab.from_graphs(train_g)   # TRAIN-ONLY vocab
rv = RelationVocab.from_graphs(train_g)

D, L = 192, 3
def nparams(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)

def build(name, d, l):
    kw = dict(vocab_size=len(cv), num_relations=len(rv), task="denoising",
              d_model=d, n_layers=l, dropout=0.2)
    if name.startswith("rgssm"):
        return build_rgssm(stage=name[-1], graph_readout="mean", **kw)
    if name in ("gcn", "gat"):
        return build_gnn_baseline(gnn_type=name, n_heads=4, **kw)
    return build_graph_transformer_baseline(n_heads=4, **kw)

# ---- param-match baselines to RGSSM-C (denoising head included) ----
target = nparams(build("rgssm_C", D, L))
shapes, params = {}, {}
for name in models:
    if name.startswith("rgssm"):
        shapes[name] = (D, L)
    else:
        best = None
        for dc in [192, 256, 320, 384, 448]:
            for lc in [2, 4, 6, 8, 10, 12]:
                p = nparams(build(name, dc, lc))
                if best is None or abs(p - target) < abs(best[2] - target):
                    best = (dc, lc, p)
                if p > target * 1.15:
                    break
        shapes[name] = (best[0], best[1])
    params[name] = nparams(build(name, *shapes[name]))
print(f"RGSSM-C denoising target {target/1e6:.2f}M | shapes {shapes}")

# ---- evaluation buckets (shared by all models) ----
buckets = {}
for g in val_g:
    buckets.setdefault(classify_reentrancy(g).value, []).append(g)
    buckets.setdefault(classify_dependency(g).value, []).append(g)
print("bucket sizes:", {k: len(v) for k, v in buckets.items()})

@torch.no_grad()
def bucket_eval(model, graphs):
    """Denoising eval on a bucket (leak-free, token-weighted).

    Leak fix: apply_denoising_corruption only replaces concept_ids, but
    concept_ngram_ids / concept_sense_ids still encode the ORIGINAL concept
    (its spelling + PropBank sense), and NodeEmbedding feeds those to the model.
    We zero them wherever the concept was actually replaced, so the answer
    cannot be read off the input. Unchanged positions (BERT's 10% "keep") are
    left intact — the concept id is visible there anyway, so no leak.

    Returns (loss, accuracy), weighted by the number of scored tokens.
    """
    if not graphs:
        return float("nan"), float("nan")
    torch.manual_seed(1234)  # fixed eval corruption -> comparable across models
    ds = AMRDataset(graphs); ds.bind_vocab(cv, rv)
    ld = DataLoader(ds, 32, shuffle=False,
                    collate_fn=lambda s: collate_amr_batch(s, cv, rv))
    model.eval()
    tot_w, sum_loss, sum_acc = 0.0, 0.0, 0.0
    for b in ld:
        b = {k: v.to(dev) for k, v in b.items() if torch.is_tensor(v)}
        c, m = apply_denoising_corruption(b["concept_ids"], b["padding_mask"],
                                          mask_idx=cv.mask_idx, vocab_size=len(cv))
        # ---- morpheme-leak fix ----
        ref = b.get("target_ids", b["concept_ids"])   # pre-corruption concept ids
        changed = c != ref
        for k in ("concept_ngram_ids", "concept_ngram_lens", "concept_sense_ids"):
            if k in b:
                b[k][changed] = 0
        b["concept_ids"] = c
        b["corruption_mask"] = m
        # token count for weighting (eval_step falls back to padding_mask if empty)
        n = int(m.sum().item())
        if n == 0:
            n = int(b["padding_mask"].sum().item())
        if n == 0:
            continue
        r = eval_step(model, b, use_amp=True, amp_dtype=torch.float16)
        if not (np.isfinite(r["loss"]) and np.isfinite(r["accuracy"])):
            continue
        tot_w    += n
        sum_loss += r["loss"] * n
        sum_acc  += r["accuracy"] * n
    if tot_w == 0:
        return float("nan"), float("nan")
    return float(sum_loss / tot_w), float(sum_acc / tot_w)

# ---- train + evaluate every model x seed ----
rows = []
for name in models:
    d, l = shapes[name]
    for seed in seeds:
        seed_everything(seed)
        m = build(name, d, l).to(dev)
        tr = RGSSMTrainer(
            m, AMRDataset(train_g), AMRDataset(val_g), cv, rv, task="denoising",
            batch_size=32, lr=3e-4, weight_decay=0.02,
            warmup_steps=min(200, max(1, steps // 5)), max_steps=steps,
            eval_every=max(50, steps // 10), patience=5,
            use_amp=True, amp_dtype="fp16", label_smoothing=0.0,
            use_rdrop=False, dropedge=0.05, use_ema=False,
            checkpoint_dir=f"checkpoints/probe/{name}/{seed}", log_every=1000)
        t0 = time.time()
        tr.train()
        train_seconds = time.time() - t0
        # evaluate the BEST (early-stopped) checkpoint — standard practice
        best_pt = Path(f"checkpoints/probe/{name}/{seed}/best.pt")
        if best_pt.is_file():
            ck = torch.load(best_pt, map_location=dev, weights_only=False)
            m.load_state_dict(ck["model_state_dict"])
        ol, oa = bucket_eval(m, val_g)
        per = {k: bucket_eval(m, gs) for k, gs in buckets.items()}
        rows.append(dict(model=name, seed=seed, d_model=d, layers=l,
                         params=params[name], train_seconds=round(train_seconds, 1),
                         overall_loss=ol, overall_acc=oa,
                         **{f"{k}_acc": v[1] for k, v in per.items()},
                         **{f"{k}_loss": v[0] for k, v in per.items()}))
        print(f"{name} seed{seed} overall loss {ol:.3f} acc {oa:.3f} "
              f"({train_seconds/60:.1f} min)")

Path("probe_results.json").write_text(json.dumps(rows, indent=2))
Path("probe_meta.json").write_text(json.dumps(
    dict(target_params=target, shapes=shapes, params=params,
         bucket_sizes={k: len(v) for k, v in buckets.items()},
         seeds=seeds, steps=steps), indent=2))

# ---- aggregate ----
agg = collections.defaultdict(list)
for r in rows: agg[r["model"]].append(r)
print("\n=== overall (mean +/- std across seeds) ===")
for name, rs in agg.items():
    o  = [r["overall_acc"]  for r in rs]
    ls = [r["overall_loss"] for r in rs]
    print(f"{name:8s} acc {np.mean(o):.4f} +/- {np.std(o):.4f} | "
          f"loss {np.mean(ls):.4f} | params {rs[0]['params']/1e6:.2f}M")

if "rgssm_C" in agg and "rgssm_B" in agg:
    print("\n=== RQ2: (C - B) denoising acc per bucket ===")
    for k in buckets:
        c = np.mean([r[f"{k}_acc"] for r in agg["rgssm_C"]])
        b = np.mean([r[f"{k}_acc"] for r in agg["rgssm_B"]])
        print(f"{k:18s} (n={len(buckets[k]):3d})  C-B = {c-b:+.4f}")
print("done")