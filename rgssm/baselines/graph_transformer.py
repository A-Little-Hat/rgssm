"""
Graph Transformer baseline implemented in pure PyTorch (following Cai & Lam design).

Provides a dense O(N^2) full-attention Graph Transformer with structural attention
biases for AMR graph encoding. This is the primary efficiency comparison target (Phase 1 & 7).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from rgssm.models.backbone import NodeEmbedding
from rgssm.models.readout import DenoisingHead, GraphClassificationHead, NodeClassificationHead
from rgssm.utils.logging import get_logger

log = get_logger(__name__)


class GraphTransformerAttention(nn.Module):
    """Multi-Head Self-Attention for graphs with structural edge bias.

    Cost is O(N^2) in sequence length, serving as the benchmark for
    RGSSM's linear-time claim.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        dropout: float = 0.1,
        use_edge_bias: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.use_edge_bias = use_edge_bias
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        if use_edge_bias:
            # Learned bias for connected vs non-connected pairs
            self.edge_bias = nn.Embedding(2, n_heads)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,                                    # (B, N, D)
        adjacency_matrix: Optional[torch.Tensor] = None,    # (B, N, N) bool
        padding_mask: Optional[torch.Tensor] = None,        # (B, N) bool
    ) -> torch.Tensor:
        B, N, D = x.shape

        q = self.q_proj(x).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, N, d)
        k = self.k_proj(x).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, N, d)
        v = self.v_proj(x).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, N, d)

        # Scaled dot-product: (B, H, N, N)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)

        # Add edge bias if enabled and adjacency is available
        if self.use_edge_bias and adjacency_matrix is not None:
            # adjacency_matrix is (B, N, N) bool/int -> embedding: (B, N, N, H)
            adj_indices = adjacency_matrix.long().clamp(min=0, max=1)
            bias = self.edge_bias(adj_indices).permute(0, 3, 1, 2)  # (B, H, N, N)
            scores = scores + bias

        # Apply padding mask: mask out keys from padding nodes
        if padding_mask is not None:
            # padding_mask is (B, N), True=valid
            key_mask = padding_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N)
            scores = scores.masked_fill(~key_mask, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        attn_weights = self.dropout(attn_weights)

        # Attention output: (B, H, N, d) -> (B, N, D)
        context = torch.matmul(attn_weights, v)
        context = context.transpose(1, 2).contiguous().view(B, N, D)
        out = self.out_proj(context)

        return out


class GraphTransformerLayer(nn.Module):
    """Full Graph Transformer layer with Pre-LayerNorm and MLP."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_ff: int = 2048,
        dropout: float = 0.1,
        use_edge_bias: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = GraphTransformerAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            use_edge_bias=use_edge_bias,
        )
        self.dropout1 = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,                                    # (B, N, D)
        adjacency_matrix: Optional[torch.Tensor] = None,    # (B, N, N)
        padding_mask: Optional[torch.Tensor] = None,        # (B, N)
    ) -> torch.Tensor:
        # Pre-LN Self-Attention
        residual = x
        x_norm = self.norm1(x)
        attn_out = self.attn(x_norm, adjacency_matrix, padding_mask)
        x = residual + self.dropout1(attn_out)

        # Pre-LN FFN
        residual = x
        x = residual + self.ffn(self.norm2(x))

        if padding_mask is not None:
            x = x * padding_mask.unsqueeze(-1).float()

        return x


class GraphTransformerBackbone(nn.Module):
    """Graph Transformer encoder backbone."""

    def __init__(
        self,
        d_model: int = 768,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ff: int = 2048,
        vocab_size: int = 10000,
        max_nodes: int = 512,
        dropout: float = 0.1,
        use_edge_bias: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = NodeEmbedding(vocab_size, d_model, max_nodes)

        self.layers = nn.ModuleList([
            GraphTransformerLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                use_edge_bias=use_edge_bias,
            )
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        concept_ids: torch.Tensor,                          # (B, N)
        adjacency_matrix: Optional[torch.Tensor] = None,    # (B, N, N)
        padding_mask: Optional[torch.Tensor] = None,         # (B, N)
        **kwargs: Any,
    ) -> torch.Tensor:
        x = self.embedding(concept_ids)

        for layer in self.layers:
            x = layer(x, adjacency_matrix, padding_mask=padding_mask)

        return self.final_norm(x)


class GraphTransformerBaseline(nn.Module):
    """Complete Graph Transformer baseline (backbone + readout head)."""

    def __init__(self, backbone: GraphTransformerBackbone, task_head: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.task_head = task_head

    def forward(self, **kwargs: Any) -> torch.Tensor:
        padding_mask = kwargs.get("padding_mask")
        node_reps = self.backbone(**kwargs)

        if hasattr(self.task_head, "forward"):
            try:
                return self.task_head(node_reps, padding_mask=padding_mask)
            except TypeError:
                return self.task_head(node_reps)
        return self.task_head(node_reps)


def build_graph_transformer_baseline(
    task: str = "denoising",
    vocab_size: int = 10000,
    d_model: int = 768,
    n_layers: int = 6,
    n_heads: int = 8,
    d_ff: Optional[int] = None,
    dropout: float = 0.1,
    use_edge_bias: bool = True,
    num_classes: int = 10,
    **kwargs: Any,
) -> GraphTransformerBaseline:
    """Factory function for building Graph Transformer baseline."""
    if d_ff is None:
        d_ff = d_model * 4

    backbone = GraphTransformerBackbone(
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        vocab_size=vocab_size,
        dropout=dropout,
        use_edge_bias=use_edge_bias,
    )

    if task == "denoising":
        head = DenoisingHead(d_model, vocab_size, dropout=dropout)
    elif task == "graph_classification":
        head = GraphClassificationHead(d_model, num_classes, dropout=dropout)
    elif task == "node_classification":
        head = NodeClassificationHead(d_model, num_classes, dropout=dropout)
    else:
        raise ValueError(f"Unknown task: {task}")

    return GraphTransformerBaseline(backbone, head)
