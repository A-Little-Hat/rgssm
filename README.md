# RGSSM: Reentrant Graph Selective State-Space Model

A selective state-space model architecture for encoding Abstract Meaning Representation (AMR) graphs, combining long-range accuracy with linear computational cost.

## Architecture Overview

RGSSM routes AMR graphs through a 7-stage pipeline:

1. **Parsing** — existing AMR parser (AMRBART)
2. **Graph Construction** — explicit graph with reentrancy preserved
3. **Multi-Traversal** — Order A (PENMAN DFS) + Order B (reentrancy-complementary)
4. **Reentrancy Bias** — sparse O(r) bias at reentrant nodes only
5. **Bidirectional Scan** — two Mamba branches, one per ordering
6. **Cross-Traversal Pooling** — learned attention pool over both representations
7. **Readout** — task-specific head

## Setup

```bash
# 1. Create environment (Python 3.10+)
python -m venv .venv
.venv\Scripts\activate     # Windows
# source .venv/bin/activate  # Linux/macOS

# 2. Install PyTorch with CUDA
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 3. Install CUDA dependencies (requires GPU)
pip install causal-conv1d --no-build-isolation
pip install mamba-ssm --no-build-isolation

# 4. Install RGSSM and remaining dependencies
pip install -e ".[dev]"

# 5. Verify installation
python scripts/sanity_check.py
```

## Project Structure

```
RGSSM/
├── configs/          # Hydra YAML configs
├── plans/            # Research proposal & implementation plan
├── rgssm/
│   ├── utils/        # Config, logging, device management
│   ├── data/         # AMR parsing, graph construction, traversals
│   ├── models/       # RGSSM architecture (scan, bias, pooling)
│   ├── baselines/    # GNN and Graph Transformer baselines
│   ├── training/     # Training loop and metrics
│   └── evaluation/   # Benchmarks and profiling
├── scripts/          # Entry points
└── tests/            # Unit tests
```

## Quick Start

```bash
# Run tests
pytest tests/

# Run sanity check
python scripts/sanity_check.py
```

## References

See [plans/rgssm-proposal.md](plans/rgssm-proposal.md) for the full research proposal and literature review.

See [plans/rgssm-implementation-plan.md](plans/rgssm-implementation-plan.md) for the implementation plan and timeline.
 
See [plans/rgssm-architecture.md](plans/rgssm-architecture.md) for a detailed architecture diagram and explanation of the RGSSM model.

See [/guide.md](guide.md) for a user guide and instructions for running experiments.

See [/init.txt](init.txt) for a list of initial experiments and benchmarks to run.