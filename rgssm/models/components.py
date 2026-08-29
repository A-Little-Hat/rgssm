"""
Model components for RGSSM: reentrancy bias, cross-traversal pooling, and readout heads.

Consolidates the bias, pooling, and readout modules into a single file.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Sparse reentrancy bias (Architecture Stage 4)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Cross-traversal pooling (Architecture Stage 6)
# ---------------------------------------------------------------------------

class AttentionPooling(nn.Module):
    """Learned attention pooling over two representations per node.

    For each node, computes attention weights over its Order A and Order B
    representations, then returns the weighted combination.

    Reentrant nodes will have genuinely different representations from the
    two orderings; non-reentrant nodes will have nearly identical ones,
    so pooling changes little.
    """

    def __init__(self, d_model: int, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        self.head_dim = d_model // n_heads

        # Query, Key projections for attention weights
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)

        # Output projection
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        rep_a: torch.Tensor,  # (B, N, D) — Order A representations
        rep_b: torch.Tensor,  # (B, N, D) — Order B representations
    ) -> torch.Tensor:
        """Pool two representations per node into one.

        Args:
            rep_a: Node representations from Order A scan (batch, num_nodes, d_model)
            rep_b: Node representations from Order B scan (batch, num_nodes, d_model)

        Returns:
            Pooled representation (batch, num_nodes, d_model)
        """
        B, N, D = rep_a.shape

        # Stack the two representations: (B, N, 2, D)
        stacked = torch.stack([rep_a, rep_b], dim=2)

        # Use the mean as query to attend over the two representations
        query = self.query(stacked.mean(dim=2))  # (B, N, D)
        keys = self.key(stacked.view(B * N, 2, D)).view(B, N, 2, D)
        values = self.value(stacked.view(B * N, 2, D)).view(B, N, 2, D)

        # Multi-head attention
        query = query.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, N, d_h)
        keys = keys.view(B, N, 2, self.n_heads, self.head_dim).permute(0, 3, 1, 2, 4)  # (B, H, N, 2, d_h)
        values = values.view(B, N, 2, self.n_heads, self.head_dim).permute(0, 3, 1, 2, 4)  # (B, H, N, 2, d_h)

        # Attention scores: (B, H, N, 1, d_h) @ (B, H, N, d_h, 2) -> (B, H, N, 1, 2)
        scores = torch.matmul(
            query.unsqueeze(3),
            keys.transpose(-1, -2),
        ) / math.sqrt(self.head_dim)
        weights = F.softmax(scores, dim=-1)  # (B, H, N, 1, 2)

        # Weighted combination: (B, H, N, 1, 2) @ (B, H, N, 2, d_h) -> (B, H, N, 1, d_h)
        pooled = torch.matmul(weights, values).squeeze(3)  # (B, H, N, d_h)
        pooled = pooled.transpose(1, 2).contiguous().view(B, N, D)  # (B, N, D)

        # Output projection + residual from mean
        output = self.out_proj(pooled)
        output = self.norm(output + stacked.mean(dim=2))

        return output


class MeanPooling(nn.Module):
    """Simple mean pooling over two representations (baseline)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, rep_a: torch.Tensor, rep_b: torch.Tensor) -> torch.Tensor:
        return self.norm((rep_a + rep_b) / 2.0)


class MaxPooling(nn.Module):
    """Element-wise max pooling over two representations."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, rep_a: torch.Tensor, rep_b: torch.Tensor) -> torch.Tensor:
        return self.norm(torch.max(rep_a, rep_b))


def build_pooling(method: str, d_model: int, n_heads: int = 4) -> nn.Module:
    """Factory for pooling modules.

    Args:
        method: "attention", "mean", or "max"
        d_model: Model dimension
        n_heads: Number of attention heads (for attention pooling)
    """
    if method == "attention":
        return AttentionPooling(d_model, n_heads)
    elif method == "mean":
        return MeanPooling(d_model)
    elif method == "max":
        return MaxPooling(d_model)
    else:
        raise ValueError(f"Unknown pooling method: {method!r}")


# ---------------------------------------------------------------------------
# Task-specific readout heads (Architecture Stage 7)
# ---------------------------------------------------------------------------

class GraphClassificationHead(nn.Module):
    """Readout for graph-level classification tasks.

    Pools node representations into a graph-level vector, then classifies.
    """

    def __init__(self, d_model: int, num_classes: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.pool = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(
        self,
        node_reps: torch.Tensor,  # (B, N, D)
        padding_mask: Optional[torch.Tensor] = None,  # (B, N) bool, True=valid
    ) -> torch.Tensor:
        """
        Returns:
            Logits (B, num_classes)
        """
        if padding_mask is not None:
            # Masked mean pooling
            mask = padding_mask.unsqueeze(-1).float()  # (B, N, 1)
            pooled = (node_reps * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            pooled = node_reps.mean(dim=1)  # (B, D)

        pooled = self.pool(pooled)
        return self.classifier(pooled)


class NodeClassificationHead(nn.Module):
    """Readout for node-level classification tasks."""

    def __init__(self, d_model: int, num_classes: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, node_reps: torch.Tensor) -> torch.Tensor:
        """
        Args:
            node_reps: (B, N, D)
        Returns:
            Logits (B, N, num_classes)
        """
        return self.head(node_reps)


class DenoisingHead(nn.Module):
    """Readout for denoising / masked node prediction.

    Used for self-supervised pretraining following AMRBART's approach:
    predict the original concept for masked/corrupted nodes.
    """

    def __init__(self, d_model: int, vocab_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, vocab_size),
        )

    def forward(self, node_reps: torch.Tensor) -> torch.Tensor:
        """
        Args:
            node_reps: (B, N, D)
        Returns:
            Logits (B, N, vocab_size)
        """
        return self.head(node_reps)
