#!/usr/bin/env python3
"""Step 0 gate: can RGSSM overfit 100 MRPC pairs with ZERO regularization?
If acc->1.0: architecture can learn; collapse is a recipe issue.
If acc stuck + cos(h1,h2)~1: representation collapse / bug -> debug first.
"""
import numpy as np, torch
import torch.nn.functional as F
from pathlib import Path
from rgssm.pair_data import AMRPairDataset, collate_amr_pair_batch
from rgssm.data import ConceptVocab, RelationVocab
from rgssm.models import build_rgssm
from rgssm.utils import seed_everything, get_device

def to_dev(batch, dev):
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v): out[k] = v.to(dev)
        elif isinstance(v, dict): out[k] = {kk: vv.to(dev) for kk, vv in v.items()}
        else: out[k] = v
    return out

seed_everything(42)
dev = get_device()
root = Path("data/mrpc")
ds = AMRPairDataset.from_paired_files(root / "train_s1.penman", root / "train_s2.penman")
small = ds.pairs[:100]
graphs = [g for p in small for g in (p.sample_1.graph, p.sample_2.graph)]
cv = ConceptVocab.from_graphs(graphs); rv = RelationVocab.from_graphs(graphs)
for p in small: p.bind_vocab(cv, rv)

model = build_rgssm(stage="C", task="pair_classification", vocab_size=len(cv),
                    num_relations=len(rv), d_model=128, n_layers=2, num_classes=2,
                    dropout=0.0, graph_readout="root_anchored").to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)
print(f"params={sum(p.numel() for p in model.parameters())/1e6:.2f}M | overfitting 100 pairs, NO reg")

model.train()
for step in range(1, 401):
    bp = [small[i] for i in np.random.randint(0, len(small), 16)]
    batch = to_dev(collate_amr_pair_batch(bp, cv, rv), dev)
    logits = model(**batch)
    loss = F.cross_entropy(logits, batch["labels"])
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if step % 50 == 0:
        acc = (logits.argmax(-1) == batch["labels"]).float().mean().item()
        print(f"step {step:3d}: loss {loss.item():.3f}  batch_acc {acc:.2f}")

# final: full-100 acc + cos(h1,h2), chunked to fit 4GB
model.eval(); accs, coss = [], []
with torch.no_grad():
    for i in range(0, len(small), 32):
        batch = to_dev(collate_amr_pair_batch(small[i:i+32], cv, rv), dev)
        logits = model(**batch)
        accs.append((logits.argmax(-1) == batch["labels"]).float().mean().item())
        r1 = model.backbone(**batch["premise"]); r2 = model.backbone(**batch["hypothesis"])
        h1 = model.task_head._pool(r1, batch["premise"].get("padding_mask"), batch["premise"].get("root_indices"))
        h2 = model.task_head._pool(r2, batch["hypothesis"].get("padding_mask"), batch["hypothesis"].get("root_indices"))
        coss.append(F.cosine_similarity(h1, h2, dim=-1).mean().item())
print(f"\nFINAL overfit-100 acc = {np.mean(accs):.3f}   mean cos(h1,h2) = {np.mean(coss):.3f}")