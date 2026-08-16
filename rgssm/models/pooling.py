"""
Cross-traversal pooling for RGSSM (Architecture Stage 6).

Combines node representations from two traversal orderings into a single
per-node representation using a learned attention mechanism.

From the proposal:
  "Each node now has two representations, one from each ordering's
   bidirectional scan. A small learned attention pool combines them into
   a single representation per node, weighted by how much each ordering's
   context actually mattered for that node."
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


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
