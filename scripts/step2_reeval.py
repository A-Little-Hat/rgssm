#!/usr/bin/env python3
"""
Step 2 RE-EVALUATION (no retraining).

Fixes two measurement flaws in the original probe:
  1. MACRO-over-batches  -> now MICRO (sum correct / sum masked)
  2. per-call corruption -> now ONE shared corruption for all models & buckets

Consequence: overall == exact weighted average of buckets (additivity checked),
and reentrancy_0 becomes a valid NEGATIVE CONTROL (bias is mathematically zero
there, so any C-vs-B gap on that bucket is pure init/training noise).

Usage:
  ./.cenv/python.exe scripts/step2_reeval.py --run bf16:probe_bf16.json
  ./.cenv/python.exe scripts/step2_reeval.py --run bf16:probe_bf16.json \
        --run probe_nc:probe_nc.json --out reeval_all.json
"""
import argparse, json, math, collections, datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from rgssm.data import (AMRDataset, ConceptVocab, RelationVocab, load_amr_corpus,
                        collate_amr_batch, apply_denoising_corruption)
from rgssm.models import build_rgssm
from rgssm.baselines import build_gnn_baseline, build_graph_transformer_baseline
from rgssm.evaluation import classify_reentrancy, classify_dependency
from rgssm.utils import get_device

ap = argparse.ArgumentParser()
ap.add_argument("--run", action="append", default=[],
                help="TAG:RESULTS_JSON (repeatable), e.g. bf16:probe_bf16.json")
ap.add_argument("--tag", default=None); ap.add_argument("--results", default=None)
ap.add_argument("--train", default="data/sst2/train.penman")
ap.add_argument("--val", default="data/sst2/dev.penman")
ap.add_argument("--batch-size", type=int, default=32)
ap.add_argument("--corruption-seed", type=int, default=1234)
ap.add_argument("--precision", default="fp32", choices=["fp32", "bf16", "fp16"])
ap.add_argument("--no-leak-fix", action="store_true")
ap.add_argument("--out", default="reeval_results.json")
a = ap.parse_args()

runs = list(a.run)
if a.tag and a.results: runs.append(f"{a.tag}:{a.results}")
if not runs: raise SystemExit("give --run TAG:RESULTS.json (or --tag + --results)")
LEAK_FIX = not a.no_leak_fix
dev = get_device()
LOG = Path("reeval.log")

def log(m):
    line = f"[{datetime.datetime.now():%H:%M:%S}] {m}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f: f.write(line + "\n")

def clean(row):  # tolerate stray whitespace in keys/str values
    return {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items()}

# ---------------- vocab (must match training) ----------------
vc_path = Path("reeval_vocab_cache.json")
if vc_path.is_file():
    cv = ConceptVocab.load(str(vc_path)); rv = RelationVocab.load(str(vc_path.with_name("reeval_relvocab_cache.json")))
    log(f"vocab from cache: {len(cv)} concepts, {len(rv)} relations")
else:
    tg = load_amr_corpus(a.train)
    for g in tg: g.label = None
    cv = ConceptVocab.from_graphs(tg); rv = RelationVocab.from_graphs(tg)
    cv.save(str(vc_path)); rv.save(str(vc_path.with_name("reeval_relvocab_cache.json")))
    log(f"vocab built: {len(cv)} concepts, {len(rv)} relations")

# ---------------- val graphs + bucket labels ----------------
val_g = load_amr_corpus(a.val)
for g in val_g: g.label = None
rb = [classify_reentrancy(g).value for g in val_g]
db = [classify_dependency(g).value for g in val_g]
ds = AMRDataset(val_g); ds.bind_vocab(cv, rv)
log(f"val graphs={len(val_g)}")

# ---------------- ONE shared corruption, cached ----------------
def build_cached_batches():
    torch.manual_seed(a.corruption_seed)
    np.random.seed(a.corruption_seed)
    cached = []
    for s in range(0, len(ds), a.batch_size):
        rows = list(range(s, min(s + a.batch_size, len(ds))))
        b = collate_amr_batch([ds[i] for i in rows], cv, rv)
        orig = b["concept_ids"].clone()
        c, m = apply_denoising_corruption(b["concept_ids"], b["padding_mask"],
                                          mask_idx=cv.mask_idx, vocab_size=len(cv))
        b["concept_ids"] = c; b["corruption_mask"] = m
        if LEAK_FIX:
            changed = c != orig
            for k in ("concept_ngram_ids", "concept_ngram_lens", "concept_sense_ids"):
                if k in b: b[k][changed] = 0
        cached.append((rows, b))
    return cached

CACHED = build_cached_batches()
TOT = sum(int(b["corruption_mask"].sum()) for _, b in CACHED)
log(f"shared corruption: {len(CACHED)} batches, {TOT} masked positions, leak_fix={LEAK_FIX}")

# ---------------- model factory ----------------
def build(name, d, l):
    kw = dict(vocab_size=len(cv), num_relations=len(rv), task="denoising",
              d_model=d, n_layers=l, dropout=0.2)
    if name.startswith("rgssm"):
        nc = name.endswith("_nc")
        stage = name.replace("rgssm_", "").replace("_nc", "")
        return build_rgssm(stage=stage, graph_readout="mean",
                           use_relational_composer=(not nc), **kw)
    if name in ("gcn", "gat"):
        return build_gnn_baseline(gnn_type=name, n_heads=4, **kw)
    if name == "gt":
        return build_graph_transformer_baseline(n_heads=4, **kw)
    raise ValueError(name)

def nparams(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)

AMP = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(a.precision)

@torch.no_grad()
def measure(model):
    model.eval()
    oc, ot, ols = 0, 0, 0.0
    bc = collections.defaultdict(int); bt = collections.defaultdict(int)
    bls = collections.defaultdict(float)
    for rows, b in CACHED:
        bd = {k: v.to(dev) for k, v in b.items() if torch.is_tensor(v)}
        if AMP is not None:
            with torch.amp.autocast("cuda", dtype=AMP, enabled=(dev.type == "cuda")):
                logits = model(**bd)
        else:
            logits = model(**bd)
        mask = bd["corruption_mask"]; tgt = bd["target_ids"]
        lg = logits.float()
        pred = lg.argmax(-1)
        corr = (pred == tgt) & mask
        per_c = corr.sum(dim=1).tolist(); per_t = mask.sum(dim=1).tolist()
        # per-position loss, attributed per row
        lp = F.cross_entropy(lg.permute(0, 2, 1), tgt, reduction="none")  # (B,N)
        per_l = (lp * mask).sum(dim=1).tolist()
        for i, gid in enumerate(rows):
            oc += per_c[i]; ot += per_t[i]; ols += per_l[i]
            for key in (rb[gid], db[gid]):
                bc[key] += per_c[i]; bt[key] += per_t[i]; bls[key] += per_l[i]
    out = dict(correct=oc, total=ot, acc=oc / max(ot, 1), loss=ols / max(ot, 1),
               buckets={k: dict(correct=bc[k], total=bt[k],
                                acc=bc[k] / max(bt[k], 1), loss=bls[k] / max(bt[k], 1))
                        for k in bt})
    return out

# ---------------- run over all checkpoints ----------------
per_run = []
for spec in runs:
    tag, path = spec.split(":", 1)
    rows = [clean(r) for r in json.loads(Path(path).read_text())]
    log(f"=== run tag={tag} file={path} ({len(rows)} entries) ===")
    for r in rows:
        name, seed = r["model"], int(r["seed"])
        d, l = int(r["d_model"]), int(r["layers"])
        ck = Path(f"checkpoints/{tag}/{name}/{seed}/best.pt")
        if not ck.is_file():
            log(f"  MISSING {ck} — skipped"); continue
        m = build(name, d, l).to(dev)
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        state = sd.get("model", sd.get("model_state_dict", sd))
        missing, unexpected = m.load_state_dict(state, strict=False)
        if missing or unexpected:
            log(f"  WARN {name}/{seed}: missing={len(missing)} unexpected={len(unexpected)}")
        p = nparams(m)
        if "params" in r and abs(p - int(r["params"])) > 1000:
            log(f"  WARN param mismatch: built {p} vs recorded {r['params']}")
        res = measure(m)
        res.update(model=name, seed=seed, tag=tag, d_model=d, layers=l, params=p)
        per_run.append(res)
        log(f"  {name:12s} seed{seed} micro-acc {res['acc']:.4f} loss {res['loss']:.4f} "
            f"(n={res['total']})")
        del m; torch.cuda.empty_cache()

if not per_run: raise SystemExit("no checkpoints measured — check --tag / paths")

# ---------------- additivity check ----------------
add_ok = True
for r in per_run:
    for part in (("reentrancy_0", "reentrancy_1", "reentrancy_2", "reentrancy_3plus"),
                 ("dep_short", "dep_medium", "dep_long")):
        s = sum(r["buckets"][k]["correct"] for k in part if k in r["buckets"])
        t = sum(r["buckets"][k]["total"] for k in part if k in r["buckets"])
        if s != r["correct"] or t != r["total"]: add_ok = False
log(f"additivity (overall == sum of buckets): {'OK ✅' if add_ok else 'FAILED ❌'}")

# ---------------- aggregate ----------------
by = collections.defaultdict(list)
for r in per_run: by[r["model"]].append(r)
log("=== MAIN TABLE (micro-average, mean ± std over seeds) ===")
summary = {}
for name, rs in sorted(by.items(), key=lambda kv: -np.mean([r["acc"] for r in kv[1]])):
    accs = [r["acc"] for r in rs]; losses = [r["loss"] for r in rs]
    summary[name] = dict(acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs)),
                         loss_mean=float(np.mean(losses)), n=len(rs),
                         params=rs[0]["params"])
    log(f"{name:12s} acc {np.mean(accs):.4f} ± {np.std(accs):.4f} | "
        f"loss {np.mean(losses):.4f} | params {rs[0]['params']/1e6:.2f}M | n={len(rs)}")

BUCKETS = ["reentrancy_0", "reentrancy_1", "reentrancy_2", "reentrancy_3plus",
           "dep_short", "dep_medium", "dep_long"]
bsum = {}
log("=== BUCKET ACCURACY (micro) ===")
hdr = "bucket            n_g  " + "".join(f"{n:>13s}" for n in by)
log(hdr)
for k in BUCKETS:
    ng = sum(1 for x in rb if x == k) if k.startswith("reent") else sum(1 for x in db if x == k)
    line = f"{k:16s} {ng:4d}  "; bsum[k] = {}
    for name, rs in by.items():
        vals = [r["buckets"][k]["acc"] for r in rs if k in r["buckets"]]
        if vals:
            bsum[k][name] = float(np.mean(vals))
            line += f"{np.mean(vals):13.4f}"
        else: line += f"{'-':>13s}"
    log(line)

# ---------------- paired comparisons ----------------
def paired(x, y):
    d = np.array(x) - np.array(y)
    n = len(d); mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    t = mean / (sd / math.sqrt(n)) if sd > 0 else float("inf")
    p = None
    try:
        from scipy import stats
        p = float(stats.ttest_rel(x, y).pvalue)
    except Exception:
        pass
    pos = int((d > 0).sum())
    return dict(diffs=[float(v) for v in d], mean=mean, std=sd, t=float(t), p=p,
                positive=f"{pos}/{n}")

PAIRS = [("rgssm_C", "rgssm_B"), ("rgssm_B", "rgssm_A"),
         ("rgssm_C", "rgssm_C_nc"), ("rgssm_C", "gt"),
         ("rgssm_C_nc", "gt"), ("rgssm_C", "gcn"), ("rgssm_C", "gat")]
comps = {}
log("=== PAIRED COMPARISONS (overall, per-seed) ===")
for A, B in PAIRS:
    if A not in by or B not in by: continue
    sa = {r["seed"]: r for r in by[A]}; sb = {r["seed"]: r for r in by[B]}
    seeds = sorted(set(sa) & set(sb))
    if len(seeds) < 2: continue
    st = paired([sa[s]["acc"] for s in seeds], [sb[s]["acc"] for s in seeds])
    comps[f"{A}-{B}"] = {"overall": st, "buckets": {}}
    ps = f"{st['p']:.4f}" if st["p"] is not None else "n/a"
    log(f"{A} − {B}: {st['mean']*100:+.2f} pts | seeds {st['positive']} positive | "
        f"t={st['t']:.2f} p={ps}")
    for k in BUCKETS:
        xa = [sa[s]["buckets"][k]["acc"] for s in seeds if k in sa[s]["buckets"]]
        yb = [sb[s]["buckets"][k]["acc"] for s in seeds if k in sb[s]["buckets"]]
        if len(xa) == len(yb) and len(xa) >= 2:
            comps[f"{A}-{B}"]["buckets"][k] = paired(xa, yb)

if "rgssm_C-rgssm_B" in comps:
    log("=== RQ2 SIGNATURE TEST: (C − B) per bucket ===")
    for k in BUCKETS:
        if k not in comps["rgssm_C-rgssm_B"]["buckets"]: continue
        st = comps["rgssm_C-rgssm_B"]["buckets"][k]
        tagtxt = "  <-- NEGATIVE CONTROL (bias == 0 here)" if k == "reentrancy_0" else ""
        log(f"{k:16s} {st['mean']*100:+.2f} pts | {st['positive']} positive | "
            f"std {st['std']*100:.2f}{tagtxt}")
    ctrl = comps["rgssm_C-rgssm_B"]["buckets"].get("reentrancy_0")
    if ctrl:
        noise = abs(ctrl["mean"])
        gains = [abs(comps["rgssm_C-rgssm_B"]["buckets"][k]["mean"])
                 for k in ("reentrancy_1", "reentrancy_2", "reentrancy_3plus")
                 if k in comps["rgssm_C-rgssm_B"]["buckets"]]
        log(f"noise floor (|control|) = {noise*100:.2f} pts; "
            f"max reentrant gain = {max(gains)*100:.2f} pts")
        log("VERDICT: " + ("mechanism NOT distinguishable from noise ❌"
                           if max(gains) <= noise else
                           "reentrant gain exceeds control noise — investigate further ✅"))

Path(a.out).write_text(json.dumps(
    dict(protocol=dict(leak_fix=LEAK_FIX, precision=a.precision,
                       corruption_seed=a.corruption_seed, masked_positions=TOT,
                       additivity_ok=add_ok),
         per_run=per_run, summary=summary, bucket_acc=bsum, comparisons=comps), indent=2))
log(f"saved {a.out} ; done")