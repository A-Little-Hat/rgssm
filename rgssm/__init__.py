"""
RGSSM: A Reentrant Graph Selective State-Space Model
for Abstract Meaning Representation.

This package implements the RGSSM architecture, which routes AMR graphs
through a selective state-space backbone with:
  - Multi-traversal generation (Order A + Order B)
  - Sparse reentrancy bias (O(r) cost, not O(n²))
  - Cross-traversal pooling

See plans/rgssm-proposal.md for the full research proposal.
"""

__version__ = "0.1.0"
