#!/usr/bin/env python3
"""Step 1: lock the fair from-scratch protocol. Measures param-matched depths,
train-only vocabs, canonical recipe, seeds. Writes protocol.json for Step 2/3."""
import json
from pathlib import Path
from rgssm.data import load_amr_corpus, ConceptVocab, RelationVocab
from rgssm.models import build_rgssm
from rgssm.baselines import build_gnn_baseline, build_graph_transformer_baseline

D, L = 192, 3                      # first-pass size (fits 4GB)
SEEDS = [42, 43, 44, 45, 46]
RECIPE = dict(lr=3e-4, warmup_steps=200, scheduler="cosine", weight_decay=0.02,
              dropout=0.2, label_smoothing=0.05, dropedge=0.05, use_rdrop=False,
              use_ema=False, batch_single=32, batch_pair=16, max_steps=2000,
              eval_every=100, patience=8, amp="fp16", head="mean")

def nparams(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)

def matched_depth(builder, target, **kw):
    best = None
    for n in range(2, 13):
        p = nparams(builder(n_layers=n, d_model=D, **kw))
        if best is None or abs(p - target) < abs(best[1] - target): best = (n, p)
        if p > target * 1.2: break
    return best

protocol = {"seeds": SEEDS, "recipe": RECIPE, "d_model": D, "rgssm_layers": L, "tasks": {}}
for task in ["sst2", "cola"]:
    train = load_amr_corpus(f"data/{task}/train.penman")     # TRAIN ONLY
    cv = ConceptVocab.from_graphs(train); rv = RelationVocab.from_graphs(train)
    kw = dict(vocab_size=len(cv), num_relations=len(rv), num_classes=2,
              task="graph_classification", graph_readout="mean")
    target = nparams(build_rgssm(stage="C", n_layers=L, d_model=D, **kw))
    row = {"n_train": len(train), "vocab_concept": len(cv), "vocab_relation": len(rv),
           "node_sum": sum(g.num_nodes for g in train),
           "rgssm_A": nparams(build_rgssm(stage="A", n_layers=L, d_model=D, **kw)),
           "rgssm_B": nparams(build_rgssm(stage="B", n_layers=L, d_model=D, **kw)),
           "rgssm_C": target, "baselines": {}}
    for name, b in [("gcn", lambda **k: build_gnn_baseline(gnn_type="gcn", **k)),
                    ("gat", lambda **k: build_gnn_baseline(gnn_type="gat", n_heads=4, **k)),
                    ("gt",  lambda **k: build_graph_transformer_baseline(n_heads=4, **k))]:
        n, p = matched_depth(b, target, vocab_size=len(cv), num_relations=len(rv),
                             num_classes=2, task="graph_classification")
        row["baselines"][name] = {"layers": n, "params": p, "ratio": round(p / target, 3)}
    protocol["tasks"][task] = row
    print(f"\n=== {task} === train={len(train)} vocab=({len(cv)},{len(rv)})")
    print(f"  RGSSM A/B/C params: {row['rgssm_A']/1e6:.2f}/{row['rgssm_B']/1e6:.2f}/{row['rgssm_C']/1e6:.2f} M")
    for name, b in row["baselines"].items():
        print(f"  {name:4s} layers={b['layers']:2d} params={b['params']/1e6:.2f}M ratio={b['ratio']}")

Path("protocol.json").write_text(json.dumps(protocol, indent=2))
print("\nLocked protocol.json written. Seeds:", SEEDS)
print("Recipe:", RECIPE)