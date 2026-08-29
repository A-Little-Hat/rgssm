"""
Baseline models for comparison: GCN, GAT, and Graph Transformer.

Provides GCN, GAT, and Graph Transformer graph encoders that operate on the same
AMR graph inputs as RGSSM for apples-to-apples accuracy and efficiency comparisons.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from rgssm.models.backbone import NodeEmbedding
from rgssm.models.components import DenoisingHead, GraphClassificationHead, NodeClassificationHead
from rgssm.utils.utils import get_logger

log = get_logger(__name__)


# ===========================================================================
# GNN Baselines (GCN and GAT)
# ===========================================================================

class GCNLayer(nn.Module):
    """Batched Graph Convolutional Network (GCN) layer.

    Computes: H' = Activation(D_hat^{-1/2} A_hat D_hat^{-1/2} H W)
    where A_hat = A + I (adjacency with self-loops).
    """

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.norm = nn.LayerNorm(out_features)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,                # (B, N, D_in)
        adj: torch.Tensor,              # (B, N, N) bool or float
        padding_mask: Optional[torch.Tensor] = None,  # (B, N) bool
    ) -> torch.Tensor:
        B, N, D = x.shape
        device = x.device

        # Convert adj to float
        adj_float = adj.float()

        # Add self-loops: A_hat = A + I
        eye = torch.eye(N, device=device).unsqueeze(0).expand(B, -1, -1)
        a_hat = adj_float + eye

        # Apply padding mask to adjacency if provided
        if padding_mask is not None:
            mask_2d = padding_mask.unsqueeze(1) & padding_mask.unsqueeze(2)  # (B, N, N)
            a_hat = a_hat * mask_2d.float()

        # Degree matrix D_hat: row sum of A_hat
        deg = a_hat.sum(dim=-1)  # (B, N)
        deg_inv_sqrt = torch.pow(deg.clamp(min=1e-6), -0.5)
        # For completely disconnected/padded nodes, set to 0
        if padding_mask is not None:
            deg_inv_sqrt = deg_inv_sqrt * padding_mask.float()

        deg_inv_sqrt_mat = torch.diag_embed(deg_inv_sqrt)  # (B, N, N)

        # Normalized adjacency: D_hat^{-1/2} A_hat D_hat^{-1/2}
        norm_adj = torch.bmm(torch.bmm(deg_inv_sqrt_mat, a_hat), deg_inv_sqrt_mat)  # (B, N, N)

        # Message passing: norm_adj @ (x @ W)
        support = self.linear(x)  # (B, N, D_out)
        out = torch.bmm(norm_adj, support) + self.bias  # (B, N, D_out)

        out = F.relu(out)
        out = self.norm(out)
        out = self.dropout(out)

        if padding_mask is not None:
            out = out * padding_mask.unsqueeze(-1).float()

        return out


class GATLayer(nn.Module):
    """Batched Graph Attention Network (GAT) layer with multi-head attention."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        n_heads: int = 4,
        dropout: float = 0.1,
        alpha: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.n_heads = n_heads
        self.alpha = alpha

        assert out_features % n_heads == 0, "out_features must be divisible by n_heads"
        self.head_dim = out_features // n_heads

        self.lin_src = nn.Linear(in_features, out_features, bias=False)
        self.lin_dst = nn.Linear(in_features, out_features, bias=False)

        # Attention parameters per head
        self.att_src = nn.Parameter(torch.Tensor(1, n_heads, 1, self.head_dim))
        self.att_dst = nn.Parameter(torch.Tensor(1, n_heads, 1, self.head_dim))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

        self.bias = nn.Parameter(torch.zeros(out_features))
        self.norm = nn.LayerNorm(out_features)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,                # (B, N, D_in)
        adj: torch.Tensor,              # (B, N, N) bool or float
        padding_mask: Optional[torch.Tensor] = None,  # (B, N) bool
    ) -> torch.Tensor:
        B, N, _ = x.shape
        device = x.device

        # Linear transformations
        h_src = self.lin_src(x).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, N, d)
        h_dst = self.lin_dst(x).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, N, d)

        # Attention scores
        alpha_src = (h_src * self.att_src).sum(dim=-1, keepdim=True)  # (B, H, N, 1)
        alpha_dst = (h_dst * self.att_dst).sum(dim=-1, keepdim=True)  # (B, H, N, 1)

        scores = alpha_src + alpha_dst.transpose(-1, -2)  # (B, H, N, N)
        scores = F.leaky_relu(scores, negative_slope=self.alpha)

        # Self-loops & edge masking
        eye = torch.eye(N, device=device).unsqueeze(0).unsqueeze(0)  # (1, 1, N, N)
        edge_mask = (adj.unsqueeze(1).bool() | eye.bool())  # (B, 1, N, N)

        if padding_mask is not None:
            node_mask_2d = (padding_mask.unsqueeze(1) & padding_mask.unsqueeze(2)).unsqueeze(1)  # (B, 1, N, N)
            edge_mask = edge_mask & node_mask_2d

        # Mask non-edges with -inf
        scores = scores.masked_fill(~edge_mask, -1e9)
        att_weights = F.softmax(scores, dim=-1)  # (B, H, N, N)
        att_weights = torch.nan_to_num(att_weights, nan=0.0)
        att_weights = self.dropout(att_weights)

        # Weighted combination
        out = torch.matmul(att_weights, h_dst)  # (B, H, N, d)
        out = out.transpose(1, 2).contiguous().view(B, N, self.out_features)  # (B, N, D_out)
        out = out + self.bias

        out = F.elu(out)
        out = self.norm(out)

        if padding_mask is not None:
            out = out * padding_mask.unsqueeze(-1).float()

        return out


class GNNBackbone(nn.Module):
    """Stacked GCN or GAT encoder backbone for graph representation."""

    def __init__(
        self,
        gnn_type: str = "gcn",
        d_model: int = 768,
        n_layers: int = 4,
        vocab_size: int = 10000,
        max_nodes: int = 512,
        n_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.gnn_type = gnn_type.lower()
        self.d_model = d_model
        assert self.gnn_type in ("gcn", "gat"), f"Unsupported gnn_type: {gnn_type}"

        self.embedding = NodeEmbedding(vocab_size, d_model, max_nodes)

        layers = []
        for _ in range(n_layers):
            if self.gnn_type == "gcn":
                layers.append(GCNLayer(d_model, d_model, dropout=dropout))
            else:
                layers.append(GATLayer(d_model, d_model, n_heads=n_heads, dropout=dropout))
        self.layers = nn.ModuleList(layers)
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
        B, N = concept_ids.shape
        x = self.embedding(concept_ids)

        if adjacency_matrix is None:
            # Fallback to empty adjacency if not provided
            adjacency_matrix = torch.zeros(B, N, N, device=concept_ids.device, dtype=torch.bool)

        for layer in self.layers:
            residual = x
            x = layer(x, adjacency_matrix, padding_mask=padding_mask)
            x = x + residual

        return self.final_norm(x)


class GNNBaseline(nn.Module):
    """Complete GNN baseline (backbone + readout head)."""

    def __init__(self, backbone: GNNBackbone, task_head: nn.Module) -> None:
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


def build_gnn_baseline(
    gnn_type: str = "gcn",
    task: str = "denoising",
    vocab_size: int = 10000,
    d_model: int = 768,
    n_layers: int = 4,
    n_heads: int = 4,
    dropout: float = 0.1,
    num_classes: int = 10,
    **kwargs: Any,
) -> GNNBaseline:
    """Factory function for building GCN/GAT baselines."""
    backbone = GNNBackbone(
        gnn_type=gnn_type,
        d_model=d_model,
        n_layers=n_layers,
        vocab_size=vocab_size,
        n_heads=n_heads,
        dropout=dropout,
    )

    if task == "denoising":
        head = DenoisingHead(d_model, vocab_size, dropout=dropout)
    elif task == "graph_classification":
        head = GraphClassificationHead(d_model, num_classes, dropout=dropout)
    elif task == "node_classification":
        head = NodeClassificationHead(d_model, num_classes, dropout=dropout)
    else:
        raise ValueError(f"Unknown task: {task}")

    return GNNBaseline(backbone, head)


# ===========================================================================
# Graph Transformer Baseline (following Cai & Lam design)
# ===========================================================================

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


# ---------------------------------------------------------------------------
# Convenience factory functions
# ---------------------------------------------------------------------------

def build_gcn_baseline(**kwargs):
    return build_gnn_baseline(gnn_type="gcn", **kwargs)


def build_gat_baseline(**kwargs):
    return build_gnn_baseline(gnn_type="gat", **kwargs)
