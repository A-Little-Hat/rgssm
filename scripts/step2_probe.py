#!/usr/bin/env python3
"""
Step 2 probe — FINAL: leak-free + bf16 + NaN guard + logging + resume.
Self-contained: own training loop; does NOT use rgssm.training,
so training.py needs NO changes for this probe.

Built-in fixes:
  * morpheme leak: when a concept id is replaced, its n-grams/sense are hidden too
  * bf16 by default (no fp16 overflow); --precision fp16/fp32 available
  * NaN guard: non-finite loss skips the step; 20 in a row aborts the run
  * cross-entropy computed in fp32
  * log file probe_<tag>.log; results saved after every run; resume via last.pt

Usage:
  ./.cenv/python.exe scripts/step2_probe.py --steps 10000 --seeds 3 --tag probe_bf16 \
      --results probe_bf16.json --meta probe_bf16_meta.json
"""
import argparse, json, time, math, collections, datetime
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import DataLoader

from rgssm.data import (AMRDataset, ConceptVocab, RelationVocab, load_amr_corpus,
                        collate_amr_batch, apply_denoising_corruption)
from rgssm.models import build_rgssm
from rgssm.baselines import build_gnn_baseline, build_graph_transformer_baseline
from rgssm.evaluation import classify_reentrancy, classify_dependency
from rgssm.utils import seed_everything, get_device

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--steps", type=int, default=2500)
ap.add_argument("--results", default="probe_results.json")
ap.add_argument("--meta", default="probe_meta.json")
ap.add_argument("--models", default="rgssm_A,rgssm_B,rgssm_C,gcn,gat,gt")
ap.add_argument("--tag", default="probe")
ap.add_argument("--fresh", action="store_true")
ap.add_argument("--no-leak-fix", action="store_true")
ap.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
ap.add_argument("--compare-to", default=None, help="previous results json")
a = ap.parse_args()

seeds  = [42] if a.smoke else [42, 43, 44, 45, 46][:a.seeds]
steps  = 150 if a.smoke else a.steps
models = ["rgssm_C", "gt"] if a.smoke else [m.strip() for m in a.models.split(",")]
LEAK_FIX = not a.no_leak_fix
dev = get_device()
eval_every = max(50, steps // 10)
AMP_DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.precision]
USE_AMP = a.precision != "fp32"
USE_SCALER = (a.precision == "fp16")

LOG_PATH = Path(f"probe_{a.tag}.log")
def log(msg):
    line = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")

log("=" * 60)
log(f"START tag={a.tag} steps={steps} seeds={seeds} models={models} "
    f"leak_fix={LEAK_FIX} precision={a.precision}")

train_g = load_amr_corpus("data/sst2/train.penman")
val_g   = load_amr_corpus("data/sst2/dev.penman")
for g in train_g: g.label = None
for g in val_g:   g.label = None
cv = ConceptVocab.from_graphs(train_g)
rv = RelationVocab.from_graphs(train_g)
train_ds = AMRDataset(train_g); train_ds.bind_vocab(cv, rv)
log(f"corpus train={len(train_g)} val={len(val_g)} vocab=({len(cv)},{len(rv)})")

D, L = 192, 3
def nparams(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)

def build(name, d, l):
    kw = dict(vocab_size=len(cv), num_relations=len(rv), task="denoising",
              d_model=d, n_layers=l, dropout=0.2)
    if name.startswith("rgssm"):
        parts = name.split("_")          # ["rgssm", "C"] বা ["rgssm", "C", "nc"]
        stage = parts[1]
        if "nc" in parts[2:]:            # nc = no relational composer
            kw["use_relational_composer"] = False
        return build_rgssm(stage=stage, graph_readout="mean", **kw)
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
                if best is None or abs(p - target) < abs(best[2] - target):
                    best = (dc, lc, p)
                if p > target * 1.15:
                    break
        shapes[name] = (best[0], best[1])
    params[name] = nparams(build(name, *shapes[name]))
log(f"target {target/1e6:.2f}M | shapes {shapes}")

buckets = {}
for g in val_g:
    buckets.setdefault(classify_reentrancy(g).value, []).append(g)
    buckets.setdefault(classify_dependency(g).value, []).append(g)
log(f"bucket sizes: { {k: len(v) for k, v in buckets.items()} }")

def to_dev(b): return {k: v.to(dev) for k, v in b.items() if torch.is_tensor(v)}

def corrupt(b):
    orig = b["concept_ids"].clone()
    c, m = apply_denoising_corruption(b["concept_ids"], b["padding_mask"],
                                      mask_idx=cv.mask_idx, vocab_size=len(cv))
    b["concept_ids"] = c; b["corruption_mask"] = m
    if LEAK_FIX:
        changed = c != orig
        for k in ("concept_ngram_ids", "concept_ngram_lens", "concept_sense_ids"):
            if k in b:
                b[k][changed] = 0
    return b

@torch.no_grad()
def evaluate(model, graphs):
    if not graphs: return float("nan"), float("nan")
    torch.manual_seed(1234)
    ds = AMRDataset(graphs); ds.bind_vocab(cv, rv)
    ld = DataLoader(ds, 32, shuffle=False,
                    collate_fn=lambda s: collate_amr_batch(s, cv, rv))
    model.eval(); lo, ac = [], []
    for b in ld:
        b = corrupt(to_dev(b)); mask = b["corruption_mask"]
        if mask.sum() == 0: continue
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(dev.type == "cuda" and USE_AMP)):
            logits = model(**b)
        lg = logits[mask].float(); tg = b["target_ids"][mask]
        lo.append(F.cross_entropy(lg, tg).item())
        ac.append((lg.argmax(-1) == tg).float().mean().item())
    return float(np.mean(lo)), float(np.mean(ac))

def lr_at(step, warm=200):
    if step < warm: return 3e-4 * step / max(1, warm)
    prog = (step - warm) / max(1, steps - warm)
    return 3e-4 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

rows = []
if not a.fresh and Path(a.results).is_file():
    try:
        rows = json.loads(Path(a.results).read_text())
        log(f"loaded {len(rows)} existing rows from {a.results}")
    except Exception:
        rows = []
done = {(r["model"], r["seed"]) for r in rows
        if r.get("steps") == steps and r.get("leak_fix") == LEAK_FIX}

def save_rows():
    Path(a.results).write_text(json.dumps(rows, indent=2))

for name in models:
    d, l = shapes[name]
    for seed in seeds:
        if (name, seed) in done:
            log(f"SKIP {name} seed{seed} (already complete)")
            continue
        seed_everything(seed)
        m = build(name, d, l).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.02)
        scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and USE_SCALER))
        ck = Path(f"checkpoints/{a.tag}/{name}/{seed}"); ck.mkdir(parents=True, exist_ok=True)
        step, best_loss, patience, best_state, history = 0, float("inf"), 0, None, []

        last = ck / "last.pt"
        if not a.fresh and last.is_file():
            try:
                s = torch.load(last, map_location="cpu", weights_only=False)
                if s.get("steps_total") == steps:
                    m.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
                    scaler.load_state_dict(s["scaler"])
                    step, best_loss, patience = s["step"], s["best_loss"], s["patience"]
                    history = s.get("history", [])
                    bp = ck / "best.pt"
                    if bp.is_file():
                        best_state = torch.load(bp, map_location="cpu", weights_only=False)["model"]
                    log(f"RESUME {name} seed{seed} from step {step}")
            except Exception as e:
                log(f"resume failed ({e}); starting fresh")

        log(f"=== {name} seed{seed} D{d} L{l} params{params[name]/1e6:.2f}M ===")
        t0 = time.time()
        nan_count = 0
        while step < steps and patience < 8:
            m.train()
            for g in opt.param_groups: g["lr"] = lr_at(step)
            idx = np.random.randint(0, len(train_ds), 32)
            b = corrupt(to_dev(collate_amr_batch([train_ds[i] for i in idx], cv, rv)))
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(dev.type == "cuda" and USE_AMP)):
                logits = m(**b); mask = b["corruption_mask"]
                loss = F.cross_entropy(logits[mask].float(), b["target_ids"][mask])
            if not torch.isfinite(loss):
                nan_count += 1
                opt.zero_grad(set_to_none=True)
                step += 1
                log(f"  [warn] non-finite loss (count {nan_count}) at step {step}")
                if nan_count >= 20:
                    log("  ABORT: persistent NaN — stopping this run")
                    break
                continue
            opt.zero_grad()
            if USE_SCALER:
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            step += 1
            if step % 500 == 0:
                log(f"  step {step}/{steps} loss {loss.item():.3f} lr {lr_at(step):.2e}")
            if step % eval_every == 0 or step == steps:
                vl, va = evaluate(m, val_g)
                history.append({"step": step, "loss": vl, "acc": va})
                log(f"  [eval {step}] val loss {vl:.4f} acc {va:.4f}")
                if vl < best_loss:
                    best_loss, patience = vl, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                    torch.save({"model": best_state, "step": step}, ck / "best.pt")
                    log(f"    new best (loss {vl:.4f})")
                else:
                    patience += 1
                    log(f"    patience {patience}/8")
                torch.save({"model": m.state_dict(), "opt": opt.state_dict(),
                            "scaler": scaler.state_dict(), "step": step,
                            "best_loss": best_loss, "patience": patience,
                            "history": history, "steps_total": steps}, ck / "last.pt")
                save_rows()
        secs = time.time() - t0
        if best_state is not None: m.load_state_dict(best_state)
        ol, oa = evaluate(m, val_g)
        per = {k: evaluate(m, gs) for k, gs in buckets.items()}
        rows.append(dict(model=name, seed=seed, steps=steps, leak_fix=LEAK_FIX,
                         precision=a.precision, d_model=d, layers=l,
                         params=params[name], train_seconds=round(secs, 1),
                         history=history, overall_loss=ol, overall_acc=oa,
                         **{f"{k}_acc": v[1] for k, v in per.items()},
                         **{f"{k}_loss": v[0] for k, v in per.items()}))
        save_rows()
        log(f"DONE {name} seed{seed} loss {ol:.3f} acc {oa:.3f} ({secs/60:.1f} min)")

Path(a.meta).write_text(json.dumps(
    dict(target_params=target, shapes=shapes, params=params, leak_fix=LEAK_FIX,
         precision=a.precision,
         bucket_sizes={k: len(v) for k, v in buckets.items()},
         seeds=seeds, steps=steps), indent=2))

cur = [r for r in rows if r.get("steps") == steps and r.get("leak_fix") == LEAK_FIX]
agg = collections.defaultdict(list)
for r in cur: agg[r["model"]].append(r)
log("=== overall (mean +/- std) ===")
for name, rs in agg.items():
    o = [r["overall_acc"] for r in rs]; ls = [r["overall_loss"] for r in rs]
    log(f"{name:8s} acc {np.mean(o):.4f} +/- {np.std(o):.4f} | "
        f"loss {np.mean(ls):.4f} | params {rs[0]['params']/1e6:.2f}M | n={len(rs)}")
if "rgssm_C" in agg and "rgssm_B" in agg:
    log("=== RQ2: (C - B) per bucket ===")
    for k in buckets:
        c = np.mean([r[f"{k}_acc"] for r in agg["rgssm_C"]])
        b = np.mean([r[f"{k}_acc"] for r in agg["rgssm_B"]])
        log(f"{k:18s} (n={len(buckets[k]):3d})  C-B = {c-b:+.4f}")

if a.compare_to and Path(a.compare_to).is_file():
    prev = json.loads(Path(a.compare_to).read_text())
    pa = collections.defaultdict(list)
    for r in prev:
        if r.get("steps") == steps:
            pa[r["model"]].append(r["overall_acc"])
    log(f"=== delta vs {a.compare_to} ===")
    for name, rs in agg.items():
        cur = np.mean([r["overall_acc"] for r in rs])
        for pn, pv in pa.items():
            log(f"  {name} − {pn:8s} = {cur - np.mean(pv):+.4f}")

            
log("done")