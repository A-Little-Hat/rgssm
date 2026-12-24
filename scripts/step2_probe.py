#!/usr/bin/env python3
"""
Step 2: from-scratch denoising representation probe (param-matched, bucketed).

Durable logging + incremental results + resume, so a 10-30h run survives shutdown.

Usage:
  python scripts/step2_probe.py --smoke
  python scripts/step2_probe.py --steps 10000 --seeds 3
  python scripts/step2_probe.py --steps 10000 --seeds 3 --resume      # continue after crash
  python scripts/step2_probe.py --models rgssm_B,rgssm_C --resume     # only some models

Logs : logs/step2_probe_<timestamp>.log  and  logs/step2_probe_latest.log
Out  : probe_results.json (saved after EVERY run), probe_meta.json
"""
import argparse, collections, json, logging, os, re, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from rgssm.data import (AMRDataset, ConceptVocab, RelationVocab, load_amr_corpus,
                        collate_amr_batch, apply_denoising_corruption)
from rgssm.models import build_rgssm
from rgssm.baselines import build_gnn_baseline, build_graph_transformer_baseline
from rgssm.training import RGSSMTrainer, eval_step
from rgssm.evaluation import classify_reentrancy, classify_dependency
from rgssm.utils import seed_everything, get_device

# ----------------------------------------------------------------- args
ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--steps", type=int, default=10000)
ap.add_argument("--models", type=str, default="")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--results", type=str, default="probe_results.json")
ap.add_argument("--meta", type=str, default="probe_meta.json")
ap.add_argument("--log-dir", type=str, default="logs")
a = ap.parse_args()

seeds  = [42] if a.smoke else [42, 43, 44, 45, 46][:a.seeds]
steps  = 150 if a.smoke else a.steps
ALL    = ["rgssm_A", "rgssm_B", "rgssm_C", "gcn", "gat", "gt"]
models = ["rgssm_C", "gt"] if a.smoke else (
    [m.strip() for m in a.models.split(",") if m.strip()] if a.models else ALL)

# ----------------------------------------------------------------- durable logging
LOG_DIR = Path(a.log_dir); LOG_DIR.mkdir(parents=True, exist_ok=True)
stamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_PATH = LOG_DIR / f"step2_probe_{stamp}.log"
LATEST   = LOG_DIR / "step2_probe_latest.log"

_RICH = re.compile(r"\[/?\s*(?:green|yellow|red|blue|cyan|magenta|bold|dim|italic)\s*\]")

class CleanFmt(logging.Formatter):
    def format(self, record):
        record.msg = _RICH.sub("", str(record.msg))
        return super().format(record)

log = logging.getLogger("probe")
log.setLevel(logging.INFO)
root = logging.getLogger(); root.setLevel(logging.INFO)
_fmt = CleanFmt("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
for path, mode in ((LOG_PATH, "a"), (LATEST, "w")):
    fh = logging.FileHandler(path, mode=mode, encoding="utf-8")
    fh.setLevel(logging.INFO); fh.setFormatter(_fmt)
    root.addHandler(fh)          # repo loggers propagate here -> trainer logs captured

def say(msg):
    log.info(str(msg))           # goes to console AND both log files, flushed per line

def _excepthook(t, v, tb):
    log.error("UNCAUGHT EXCEPTION", exc_info=(t, v, tb))
    sys.__excepthook__(t, v, tb)
sys.excepthook = _excepthook

def save_json(path, obj):
    """Atomic write: never leaves a half-written JSON if the machine dies."""
    p = Path(path); tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)

say("=" * 70)
say(f"LOG FILE   : {LOG_PATH.resolve()}")
say(f"LATEST LOG : {LATEST.resolve()}")
say(f"argv       : {' '.join(sys.argv)}")
say(f"torch {torch.__version__} | cuda {torch.cuda.is_available()} | "
    f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
say(f"models={models} seeds={seeds} steps={steps}")
say("=" * 70)

# leak-patch sanity check on the training side
_tr = Path(__file__).resolve().parent.parent / "rgssm" / "training.py"
if _tr.is_file() and "concept_ngram_ids" not in _tr.read_text(encoding="utf-8", errors="ignore"):
    say("WARNING: rgssm/training.py has NO morpheme-leak patch. Training still leaks "
        "the original spelling/sense at masked positions. Patch BOTH corruption sites!")

# ----------------------------------------------------------------- data
dev = get_device()
train_g = load_amr_corpus("data/sst2/train.penman")
val_g   = load_amr_corpus("data/sst2/dev.penman")
# denoising is self-supervised: strip task labels so collate won't add "labels"
for g in train_g: g.label = None
for g in val_g:   g.label = None
cv = ConceptVocab.from_graphs(train_g)     # TRAIN-ONLY vocab
rv = RelationVocab.from_graphs(train_g)
say(f"corpus: train={len(train_g)} val={len(val_g)} vocab=({len(cv)},{len(rv)})")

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
                if best is None or abs(p - target) < abs(best[2] - target): best = (dc, lc, p)
                if p > target * 1.15: break
        shapes[name] = (best[0], best[1])
    params[name] = nparams(build(name, *shapes[name]))
say(f"RGSSM-C denoising target {target/1e6:.2f}M | shapes {shapes}")

buckets = {}
for g in val_g:
    buckets.setdefault(classify_reentrancy(g).value, []).append(g)
    buckets.setdefault(classify_dependency(g).value, []).append(g)
say(f"bucket sizes: { {k: len(v) for k, v in buckets.items()} }")

save_json(a.meta, dict(target_params=target, shapes=shapes, params=params,
                       bucket_sizes={k: len(v) for k, v in buckets.items()},
                       seeds=seeds, steps=steps, models=models,
                       vocab=(len(cv), len(rv)), started=stamp))

# ----------------------------------------------------------------- eval
@torch.no_grad()
def bucket_eval(model, graphs):
    """Leak-free, token-weighted denoising eval on a bucket."""
    if not graphs:
        return float("nan"), float("nan")
    torch.manual_seed(1234)                      # fixed corruption -> comparable
    ds = AMRDataset(graphs); ds.bind_vocab(cv, rv)
    ld = DataLoader(ds, 32, shuffle=False,
                    collate_fn=lambda s: collate_amr_batch(s, cv, rv))
    model.eval()
    tot_w, sum_loss, sum_acc = 0.0, 0.0, 0.0
    for b in ld:
        b = {k: v.to(dev) for k, v in b.items() if torch.is_tensor(v)}
        c, m = apply_denoising_corruption(b["concept_ids"], b["padding_mask"],
                                          mask_idx=cv.mask_idx, vocab_size=len(cv))
        ref = b.get("target_ids", b["concept_ids"])
        changed = c != ref
        for k in ("concept_ngram_ids", "concept_ngram_lens", "concept_sense_ids"):
            if k in b: b[k][changed] = 0         # hide original spelling / sense
        b["concept_ids"] = c; b["corruption_mask"] = m
        n = int(m.sum().item()) or int(b["padding_mask"].sum().item())
        if n == 0: continue
        r = eval_step(model, b, use_amp=True, amp_dtype=torch.float16)
        if not (np.isfinite(r["loss"]) and np.isfinite(r["accuracy"])): continue
        tot_w += n; sum_loss += r["loss"] * n; sum_acc += r["accuracy"] * n
    if tot_w == 0: return float("nan"), float("nan")
    return float(sum_loss / tot_w), float(sum_acc / tot_w)

# ----------------------------------------------------------------- resume
rows, done = [], set()
res_path = Path(a.results)
if a.resume and res_path.is_file():
    try:
        old = json.loads(res_path.read_text(encoding="utf-8"))
        rows = [{k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in r.items()}
                for r in old]
        done = {(r["model"], r["seed"]) for r in rows}
        say(f"RESUME: loaded {len(rows)} finished runs -> skipping {sorted(done)}")
    except Exception as e:
        say(f"RESUME failed ({e}); starting fresh")

# ----------------------------------------------------------------- train loop
for name in models:
    d, l = shapes[name]
    for seed in seeds:
        if (name, seed) in done:
            say(f"skip {name} seed{seed} (already done)"); continue
        say("-" * 70)
        say(f"START {name} seed{seed}  D={d} L={l}  params={params[name]/1e6:.2f}M")
        seed_everything(seed)
        m = build(name, d, l).to(dev)
        tr = RGSSMTrainer(
            m, AMRDataset(train_g), AMRDataset(val_g), cv, rv, task="denoising",
            batch_size=32, lr=3e-4, weight_decay=0.02,
            warmup_steps=min(200, max(1, steps // 5)), max_steps=steps,
            eval_every=max(50, steps // 10), patience=8,
            use_amp=True, amp_dtype="fp16", label_smoothing=0.0,
            use_rdrop=False, dropedge=0.05, use_ema=False,
            checkpoint_dir=f"checkpoints/probe/{name}/{seed}", log_every=1000)
        t0 = time.time()
        tr.train()
        secs = time.time() - t0
        best_pt = Path(f"checkpoints/probe/{name}/{seed}/best.pt")
        if best_pt.is_file():
            ck = torch.load(best_pt, map_location=dev, weights_only=False)
            m.load_state_dict(ck["model_state_dict"])
        ol, oa = bucket_eval(m, val_g)
        per = {k: bucket_eval(m, gs) for k, gs in buckets.items()}
        rows.append(dict(model=name, seed=seed, d_model=d, layers=l,
                         params=params[name], train_seconds=round(secs, 1),
                         overall_loss=ol, overall_acc=oa,
                         **{f"{k}_acc": v[1] for k, v in per.items()},
                         **{f"{k}_loss": v[0] for k, v in per.items()}))
        save_json(a.results, rows)               # <-- durable after EVERY run
        say(f"DONE  {name} seed{seed}  loss {ol:.4f} acc {oa:.4f}  ({secs/60:.1f} min)")
        del m, tr
        torch.cuda.empty_cache()

# ----------------------------------------------------------------- aggregate
save_json(a.results, rows)
agg = collections.defaultdict(list)
for r in rows: agg[r["model"]].append(r)
say("=" * 70)
say("=== overall (mean +/- std across seeds) ===")
for name, rs in agg.items():
    o  = [r["overall_acc"]  for r in rs]
    ls = [r["overall_loss"] for r in rs]
    say(f"{name:8s} n={len(rs)} acc {np.mean(o):.4f} +/- {np.std(o):.4f} | "
        f"loss {np.mean(ls):.4f} | params {rs[0]['params']/1e6:.2f}M")
if "rgssm_C" in agg and "rgssm_B" in agg:
    say("=== RQ2: (C - B) denoising acc per bucket ===")
    for k in buckets:
        c = np.mean([r[f"{k}_acc"] for r in agg["rgssm_C"]])
        b = np.mean([r[f"{k}_acc"] for r in agg["rgssm_B"]])
        say(f"{k:18s} (n={len(buckets[k]):3d})  C-B = {c-b:+.4f}")
say(f"results -> {res_path.resolve()}")
say(f"log     -> {LOG_PATH.resolve()}")
say("done")