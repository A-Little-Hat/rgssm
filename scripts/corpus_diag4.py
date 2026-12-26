import inspect
import rgssm.data as D
from rgssm.data import load_amr_corpus, generate_dual_traversal

g = load_amr_corpus("data/sst2/train.penman")
shown = 0
for x in g:
    if x.num_reentrant != 1: continue
    dt = generate_dual_traversal(x)
    if dt.coverage_ratio == 1.0: continue
    v = x.reentrant_nodes[0]
    ps = x.nodes[v].parents
    if len({p for p, _ in ps}) < len(ps): continue   # same-parent case বাদ
    a, b = dt.order_a, dt.order_b
    print("=" * 60)
    print("root:", x.root, "| nodes:", x.num_nodes,
          "| parentless:", sum(1 for n in x.nodes.values() if n.reentrancy_degree == 0))
    print("reentrant:", v, "parents:", ps)
    print("A entry:", a.get_entry_edge(v), "| B entry:", b.get_entry_edge(v))
    print("tree_parents of v:", [p for p in x.nodes
                                 if any(c == v for c, _ in x.nodes[p].tree_children)])
    print("A seq:", a.sequence)
    print("B seq:", b.sequence)
    print("A step:", [(s.visit_index, s.parent_var, s.edge_label) for s in a.steps if s.variable == v])
    print("B step:", [(s.visit_index, s.parent_var, s.edge_label) for s in b.steps if s.variable == v])
    shown += 1
    if shown >= 3: break

print("\n" + "#" * 60 + "\n# ACTUAL SOURCE (your branch)\n" + "#" * 60)
print(inspect.getsource(D.generate_order_b))
print(inspect.getsource(D.AMRGraph._validate_and_ensure_connectivity))