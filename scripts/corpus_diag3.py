import collections
from rgssm.data import load_amr_corpus, generate_dual_traversal
g = load_amr_corpus("data/sst2/train.penman")
fail_same_parent, fail_other, examples = 0, 0, []
for x in g:
    if x.num_reentrant != 1: continue
    if generate_dual_traversal(x).coverage_ratio == 1.0: continue
    v = x.reentrant_nodes[0]
    ps = x.nodes[v].parents
    same = len({p for p, _ in ps}) < len(ps)
    if same: fail_same_parent += 1
    else:
        fail_other += 1
        if len(examples) < 3: examples.append((v, ps))
print(f"coverage-fail (1 reentrant): same-parent-diff-role={fail_same_parent}, other={fail_other}")
for v, ps in examples: print("  other example:", v, ps)
# repair check
import inspect, rgssm.data as D
src = inspect.getsource(D.AMRGraph.from_penman_graph)
print("connectivity repair called:", "_validate_and_ensure_connectivity" in src)