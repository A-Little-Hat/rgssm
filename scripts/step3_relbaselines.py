#!/usr/bin/env python3
"""Relation-aware baselines, from-scratch, same recipe/leak-fix as step2_probe.
  ./.cenv/python.exe scripts/step3_relbaselines.py --steps 15000 --seeds 3 --tag probe_rel
"""
import argparse, json, time, math, collections, datetime
import numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from torch.utils.data import DataLoader
from rgssm.data import (AMRDataset, ConceptVocab, RelationVocab, load_amr_corpus,
                        collate_amr_batch, apply_denoising_corruption)
from rgssm.models import build_rgssm
from rgssm.relbaselines import build_rel_baseline, build_relation_matrix
from rgssm.evaluation import classify_reentrancy, classify_dependency
from rgssm.utils import seed_everything, get_device

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=15000)
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--models", default="rgcn,relgt")
ap.add_argument("--tag", default="probe_rel")
ap.add_argument("--results", default="probe_rel.json")
ap.add_argument("--meta", default="probe_rel_meta.json")
ap.add_argument("--fresh", action="store_true")
a = ap.parse_args()
seeds = [42, 43, 44, 45, 46][:a.seeds]
models = [m.strip() for m in a.models.split(",")]
dev = get_device(); eval_every = max(50, a.steps // 10)
LOG = Path(f"probe_{a.tag}.log")

def log(m):
    line = f"[{datetime.datetime.now():%H:%M:%S}] {m}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f: f.write(line + "\n")

log("=" * 60)
log(f"START relbaselines steps={a.steps} seeds={seeds} models={models} leak_fix=True")

train_g = load_amr_corpus("data/sst2/train.penman")
val_g = load_amr_corpus("data/sst2/dev.penman")
for g in train_g: g.label = None
for g in val_g: g.label = None
cv = ConceptVocab.from_graphs(train_g); rv = RelationVocab.from_graphs(train_g)
train_ds = AMRDataset(train_g); train_ds.bind_vocab(cv, rv)
log(f"corpus train={len(train_g)} val={len(val_g)} vocab=({len(cv)},{len(rv)})")

def np_(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)
target = np_(build_rgssm(stage="C", task="denoising", vocab_size=len(cv), num_relations=len(rv),
                         d_model=192, n_layers=3, dropout=0.2, graph_readout="mean"))
shapes, params = {}, {}
for name in models:
    best = None
    for d in [192, 224, 256, 288, 320]:
        for l in [2, 4, 6, 8, 10, 12]:
            p = np_(build_rel_baseline(name, len(cv), len(rv), d, l))
            if best is None or abs(p - target) < abs(best[2] - target): best = (d, l, p)
            if p > target * 1.15: break
    shapes[name] = (best[0], best[1]); params[name] = best[2]
log(f"target {target/1e6:.2f}M | shapes {shapes} | params " +
    str({k: round(v/1e6, 2) for k, v in params.items()}))

rb = [classify_reentrancy(g).value for g in val_g]
db = [classify_dependency(g).value for g in val_g]
rr = ["no_reentrant" if x.num_reentrant == 0 else
      ("root_reentrant" if x.root in set(x.reentrant_nodes) else "nonroot_reentrant") for x in val_g]
BUCKETS = sorted(set(rb) | set(db) | set(rr))
log(f"buckets: {dict(collections.Counter(rb))}")

def collate(samples):
    b = collate_amr_batch(samples, cv, rv)
    b["relation_matrix"] = build_relation_matrix(samples, rv, b["concept_ids"].shape[1])
    return b

def to_dev(b): return {k: v.to(dev) for k, v in b.items() if torch.is_tensor(v)}

def corrupt(b):
    orig = b["concept_ids"].clone()
    c, m = apply_denoising_corruption(b["concept_ids"], b["padding_mask"],
                                      mask_idx=cv.mask_idx, vocab_size=len(cv))
    b["concept_ids"] = c; b["corruption_mask"] = m
    changed = c != orig
    for k in ("concept_ngram_ids", "concept_ngram_lens", "concept_sense_ids"):
        if k in b: b[k][changed] = 0
    return b

val_ds = AMRDataset(val_g); val_ds.bind_vocab(cv, rv)

@torch.no_grad()
def evaluate(model, indices):
    torch.manual_seed(1234)
    model.eval()
    oc, ot, ols = 0, 0, 0.0
    bc, bt = collections.defaultdict(int), collections.defaultdict(int)
    for s in range(0, len(indices), 32):
        rows = indices[s:s + 32]
        b = corrupt(to_dev(collate([val_ds[i] for i in rows])))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            lg = model(**b).float()
        mask = b["corruption_mask"]; tgt = b["target_ids"]
        if mask.sum() == 0: continue
        corr = (lg.argmax(-1) == tgt) & mask
        pc, pt = corr.sum(1).tolist(), mask.sum(1).tolist()
        loss = F.cross_entropy(lg.permute(0, 2, 1), tgt, reduction="none")
        pl = (loss * mask).sum(1).tolist()
        for i, gid in enumerate(rows):
            oc += pc[i]; ot += pt[i]; ols += pl[i]
            for k in (rb[gid], db[gid], rr[gid]): bc[k] += pc[i]; bt[k] += pt[i]
    return (ols / max(ot, 1), oc / max(ot, 1),
            {k: bc[k] / max(bt[k], 1) for k in bt})

def lr_at(step, warm=200):
    if step < warm: return 3e-4 * step / max(1, warm)
    prog = (step - warm) / max(1, a.steps - warm)
    return 3e-4 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

rows_out = []
if not a.fresh and Path(a.results).is_file():
    rows_out = json.loads(Path(a.results).read_text())
done = {(r["model"], r["seed"]) for r in rows_out if r.get("steps") == a.steps}

for name in models:
    d, l = shapes[name]
    for seed in seeds:
        if (name, seed) in done: log(f"SKIP {name} seed{seed}"); continue
        seed_everything(seed)
        m = build_rel_baseline(name, len(cv), len(rv), d, l).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.02)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        ck = Path(f"checkpoints/{a.tag}/{name}/{seed}"); ck.mkdir(parents=True, exist_ok=True)
        step, best, pat, best_state, hist = 0, float("inf"), 0, None, []
        last = ck / "last.pt"
        if not a.fresh and last.is_file():
            s = torch.load(last, map_location="cpu", weights_only=False)
            if s.get("steps_total") == a.steps:
                m.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
                step, best, pat, hist = s["step"], s["best"], s["pat"], s.get("hist", [])
                bp = ck / "best.pt"
                if bp.is_file():
                    best_state = torch.load(bp, map_location="cpu", weights_only=False)["model"]
                log(f"RESUME {name} seed{seed} @ {step}")
        log(f"=== {name} seed{seed} D{d} L{l} params{params[name]/1e6:.2f}M ===")
        t0 = time.time()
        while step < a.steps and pat < 8:
            m.train()
            for g in opt.param_groups: g["lr"] = lr_at(step)
            idx = np.random.randint(0, len(train_ds), 32)
            b = corrupt(to_dev(collate([train_ds[i] for i in idx])))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                logits = m(**b); mask = b["corruption_mask"]
                loss = F.cross_entropy(logits[mask], b["target_ids"][mask])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            step += 1
            if step % 1000 == 0: log(f"  step {step}/{a.steps} loss {loss.item():.3f}")
            if step % eval_every == 0 or step == a.steps:
                vl, va, _ = evaluate(m, list(range(len(val_ds))))
                hist.append({"step": step, "loss": vl, "acc": va})
                log(f"  [eval {step}] val loss {vl:.4f} acc {va:.4f}")
                if vl < best:
                    best, pat = vl, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                    torch.save({"model": best_state, "step": step}, ck / "best.pt")
                    log("    new best")
                else:
                    pat += 1
                torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "step": step,
                            "best": best, "pat": pat, "hist": hist, "steps_total": a.steps}, last)
        secs = time.time() - t0
        if best_state is not None: m.load_state_dict(best_state)
        ol, oa, per = evaluate(m, list(range(len(val_ds))))
        row = dict(model=name, seed=seed, steps=a.steps, leak_fix=True, precision="bf16",
                   d_model=d, layers=l, params=params[name], train_seconds=round(secs, 1),
                   history=hist, overall_loss=ol, overall_acc=oa)
        for k in BUCKETS: row[f"{k}_acc"] = per.get(k, float("nan"))
        rows_out.append(row)
        Path(a.results).write_text(json.dumps(rows_out, indent=2))
        log(f"DONE {name} seed{seed} loss {ol:.4f} acc {oa:.4f} ({secs/60:.1f} min)")
        del m
        if torch.cuda.is_available(): torch.cuda.empty_cache()

Path(a.meta).write_text(json.dumps(dict(target_params=target, shapes=shapes, params=params,
                                        leak_fix=True, precision="bf16", seeds=seeds,
                                        steps=a.steps), indent=2))
agg = collections.defaultdict(list)
for r in rows_out:
    if r.get("steps") == a.steps: agg[r["model"]].append(r["overall_acc"])
log("=== overall (micro, mean ± std) ===")
for k, v in agg.items(): log(f"{k:8s} acc {np.mean(v):.4f} ± {np.std(v):.4f} | n={len(v)}")
log("done")