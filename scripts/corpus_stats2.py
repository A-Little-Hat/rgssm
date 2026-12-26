import numpy as np, collections
from rgssm.data import load_amr_corpus, generate_dual_traversal
g = load_amr_corpus("data/sst2/train.penman")
multi, parentless, maxdeg = 0, [], collections.Counter()
cov = collections.defaultdict(list)
for x in g:
    degs = [n.reentrancy_degree for n in x.nodes.values()]
    if any(d >= 3 for d in degs): multi += 1
    parentless.append(sum(1 for d in degs if d == 0))
    maxdeg[max(degs) if degs else 0] += 1
    if x.has_reentrancy:
        k = x.num_reentrant
        cov["1" if k == 1 else ("2" if k == 2 else "3plus")].append(
            generate_dual_traversal(x).coverage_ratio)
print(f"graphs with >=1 node having >=3 parents: {multi} ({100*multi/len(g):.2f}%)")
print("parentless nodes per graph:", dict(sorted(collections.Counter(parentless).items())))
print("max in-degree per graph:", dict(sorted(maxdeg.items())))
for b, v in sorted(cov.items()):
    print(f"coverage | reentrant_nodes={b}: n={len(v)} mean={np.mean(v):.4f} full={np.mean(np.array(v)==1.0):.4f}")