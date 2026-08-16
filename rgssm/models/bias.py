"""
Sparse reentrancy bias for RGSSM (Architecture Stage 4).

Constructs a bias vector for reentrant nodes and injects it into the
selective scan's step-size computation. The bias is sparse: it only touches
reentrant nodes, with cost O(r) where r is the number of reentrant nodes.

From the proposal:
  "A small feature built from the relation labels along the alternate parent
   path, and how many hops that path is from the root, passes through a small
   learned projection to produce a bias vector, added into the state space
   model's input-dependent step-size and gating computation at that single step."

Implemented early (alongside Phase 3) so Stage C is ready when needed in Phase 5.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ReentrancyBiasModule(nn.Module):
    """Computes sparse reentrancy bias vectors for injection into the Mamba scan.

    For each reentrant node, produces a bias vector from:
      1. Relation labels along the alternate parent edge(s)
      2. Hop count from root for each alternate parent
      3. Number of alternate paths

    The bias is zero for non-reentrant nodes.
    """

    def __init__(
        self,
        d_inner: int,
        d_hidden: int = 64,
        num_relations: int = 128,
        relation_embed_dim: int = 32,
        max_hops: int = 50,
        use_hop_count: bool = True,
        use_relation_labels: bool = True,
    ) -> None:
        """
        Args:
            d_inner: Output dimension (must match Mamba's inner dimension).
            d_hidden: Hidden dimension of the bias projection MLP.
            num_relations: Size of the relation label vocabulary.
            relation_embed_dim: Embedding dimension for relation labels.
            max_hops: Maximum hop count to embed.
            use_hop_count: Whether to include hop-count features.
            use_relation_labels: Whether to include relation-label features.
        """
        super().__init__()
        self.d_inner = d_inner
        self.use_hop_count = use_hop_count
        self.use_relation_labels = use_relation_labels

        # Feature dimensions
        input_dim = 1  # num_alternates is always included
        if use_relation_labels:
            self.relation_embed = nn.Embedding(num_relations, relation_embed_dim, padding_idx=0)
            input_dim += relation_embed_dim
        if use_hop_count:
            self.hop_embed = nn.Embedding(max_hops + 1, 16)
            input_dim += 16

        # MLP: feature -> bias vector
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_inner),
        )

    def forward(
        self,
        num_alternates: torch.Tensor,         # (B, N)  int
        relation_indices: Optional[torch.Tensor] = None,  # (B, N)  int
        hop_counts: Optional[torch.Tensor] = None,        # (B, N)  int
        reentrant_mask: Optional[torch.Tensor] = None,     # (B, N)  bool
    ) -> torch.Tensor:
        """Compute reentrancy bias vectors.

        Args:
            num_alternates: Number of alternate parent paths per node.
            relation_indices: Index into relation vocabulary for the primary
                              alternate relation label.
            hop_counts: Hop count from root for the primary alternate parent.
            reentrant_mask: Boolean mask, True for reentrant nodes.

        Returns:
            Bias tensor (B, N, d_inner), zero for non-reentrant nodes.
        """
        B, N = num_alternates.shape

        # Build feature vector
        features = [num_alternates.float().unsqueeze(-1)]  # (B, N, 1)

        if self.use_relation_labels and relation_indices is not None:
            rel_feat = self.relation_embed(relation_indices)  # (B, N, rel_dim)
            features.append(rel_feat)

        if self.use_hop_count and hop_counts is not None:
            hop_feat = self.hop_embed(hop_counts.clamp(min=0))  # (B, N, 16)
            features.append(hop_feat)

        feat = torch.cat(features, dim=-1)  # (B, N, input_dim)

        # MLP projection
        bias = self.mlp(feat)  # (B, N, d_inner)

        # Zero out non-reentrant positions (sparse: cost O(r))
        if reentrant_mask is not None:
            bias = bias * reentrant_mask.unsqueeze(-1).float()

        return bias
