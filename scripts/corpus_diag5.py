import collections, numpy as np
from rgssm.data import load_amr_corpus, generate_dual_traversal

g = load_amr_corpus("data/sst2/train.penman")
tot, root_re = collections.Counter(), collections.Counter()
cov_all, cov_nonroot = collections.defaultdict(list), collections.defaultdict(list)
for x in g:
    k = x.num_reentrant
    b = "0" if k == 0 else ("1" if k == 1 else ("2" if k == 2 else "3plus"))
    tot[b] += 1
    if k == 0: continue
    if x.root in set(x.reentrant_nodes): root_re[b] += 1
    dt = generate_dual_traversal(x)
    cov_all[b].append(dt.coverage_ratio)
    nr = [v for v in x.reentrant_nodes if v != x.root]
    cov_nonroot[b].append(
        sum(1 for v in nr if dt.order_a.get_entry_edge(v) != dt.order_b.get_entry_edge(v)) / len(nr)
        if nr else float("nan"))
for b in ["1", "2", "3plus"]:
    n, r = tot[b], root_re[b]
    print(f"bucket {b}: n={n} root_reentrant={r} ({100*r/n:.1f}%) "
          f"cov_all={np.mean(cov_all[b]):.4f} cov_nonroot={np.nanmean(cov_nonroot[b]):.4f}")