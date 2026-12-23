#!/usr/bin/env python3
"""MRPC: class-weighted CE + dev F1 threshold tuning + early stop.
Breaks the all-positive attractor (dev F1 81.22). From-scratch only."""
import numpy as np, torch
import torch.nn.functional as F
from pathlib import Path
from sklearn.metrics import f1_score, accuracy_score
from rgssm.pair_data import AMRPairDataset, collate_amr_pair_batch
from rgssm.data import ConceptVocab, RelationVocab
from rgssm.models import build_rgssm
from rgssm.utils import seed_everything, get_device

def to_dev(b, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else {kk: vv.to(dev) for kk, vv in v.items()})
            for k, v in b.items()}

seed_everything(42); dev = get_device()
root = Path("data/mrpc")
train = AMRPairDataset.from_paired_files(root/"train_s1.penman", root/"train_s2.penman")
val   = AMRPairDataset.from_paired_files(root/"dev_s1.penman",   root/"dev_s2.penman")
cv = ConceptVocab.from_graphs(train.get_all_graphs()); rv = RelationVocab.from_graphs(train.get_all_graphs())
train.bind_vocab(cv, rv); val.bind_vocab(cv, rv)

lab = np.array([p.label for p in train.pairs], dtype=int)
n0, n1 = (lab == 0).sum(), (lab == 1).sum(); tot = len(lab)
w = torch.tensor([tot/(2*n0), tot/(2*n1)], dtype=torch.float32, device=dev)
print(f"class counts 0:{n0} 1:{n1} -> weights {w.cpu().numpy()}")

model = build_rgssm(stage="C", task="pair_classification", vocab_size=len(cv), num_relations=len(rv),
                    d_model=256, n_layers=4, num_classes=2, dropout=0.2,
                    graph_readout="root_anchored").to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.02)
scaler = torch.amp.GradScaler("cuda")
print(f"params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")

@torch.no_grad()
def dev_probs():
    model.eval(); P, Y = [], []
    for i in range(0, len(val), 32):
        b = to_dev(collate_amr_pair_batch(val.pairs[i:i+32], cv, rv), dev)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(**b)
        P.append(F.softmax(logits.float(), -1)[:, 1].cpu().numpy()); Y.append(b["labels"].cpu().numpy())
    return np.concatenate(P), np.concatenate(Y)

def best_thr_f1(p, y):
    best = (0, 0, 0.5)
    for t in np.arange(0.05, 0.96, 0.01):
        pred = (p >= t).astype(int)
        f = f1_score(y, pred, zero_division=0); a = accuracy_score(y, pred)
        if f > best[0]: best = (f, a, t)
    return best

ck = Path("checkpoints/mrpc_focused"); ck.mkdir(parents=True, exist_ok=True)
best_f1, patience, step = 0.0, 0, 0
while step < 1500 and patience < 8:
    model.train()
    bp = [train.pairs[i] for i in np.random.randint(0, len(train), 16)]
    b = to_dev(collate_amr_pair_batch(bp, cv, rv), dev)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        logits = model(**b); loss = F.cross_entropy(logits, b["labels"], weight=w)
    opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
    step += 1
    if step % 100 == 0:
        p, y = dev_probs(); f, a, t = best_thr_f1(p, y)
        fa = f1_score(y, (p >= 0.5).astype(int), zero_division=0)
        aa = accuracy_score(y, (p >= 0.5).astype(int))
        print(f"step {step:4d}: argmax F1 {fa:.4f}/acc {aa:.4f} | tuned F1 {f:.4f}/acc {a:.4f} @thr {t:.2f}")
        if f > best_f1:
            best_f1 = f; patience = 0
            torch.save({"model": model.state_dict(), "thr": float(t), "f1": float(f), "acc": float(a)}, ck/"best.pt")
            print(f"   [*] new best tuned F1 {f:.4f}")
        else:
            patience += 1
print(f"BEST tuned dev F1 = {best_f1:.4f}")