import numpy as np
from rgssm.data import load_amr_corpus, compute_corpus_stats, generate_dual_traversal
import json
g = load_amr_corpus("data/sst2/train.penman")
s = compute_corpus_stats(g).summary()
print(json.dumps(s, indent=2))
cov = [generate_dual_traversal(x).coverage_ratio for x in g if x.has_reentrancy]
print(f"graphs with reentrancy: {len(cov)}")
print(f"Order-B coverage ratio: mean {np.mean(cov):.4f}  full-coverage {np.mean(np.array(cov)==1.0):.4f}")