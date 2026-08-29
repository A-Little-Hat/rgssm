"""
Baseline neural graph models for comparative evaluation: GCN, GAT, and Graph Transformer.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from rgssm.models import DenoisingHead, GraphClassificationHead, NodeClassificationHead, NodeEmbedding
from rgssm.utils import get_logger

log = get_logger(__name__)


# ===========================================================================
# GNN Baselines (GCN and GAT)
# ===========================================================================

class GCNLayer(nn.Module):
    """Batched Graph Convolutional Network (GCN) layer."""

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.norm = nn.LayerNorm(out_features)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, _ = x.shape
        device = x.device

        adj_float = adj.float()
        eye = torch.eye(N, device=device).unsqueeze(0).expand(B, -1, -1)
        a_hat = adj_float + eye

        if padding_mask is not None:
            mask_2d = padding_mask.unsqueeze(1) & padding_mask.unsqueeze(2)
            a_hat = a_hat * mask_2d.float()

        deg = a_hat.sum(dim=-1)
        deg_inv_sqrt = torch.pow(deg.clamp(min=1e-6), -0.5)
        if padding_mask is not None:
            deg_inv_sqrt = deg_inv_sqrt * padding_mask.float()

        deg_inv_sqrt_mat = torch.diag_embed(deg_inv_sqrt)
        norm_adj = torch.bmm(torch.bmm(deg_inv_sqrt_mat, a_hat), deg_inv_sqrt_mat)

        support = self.linear(x)
        out = torch.bmm(norm_adj, support) + self.bias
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

        self.att_src = nn.Parameter(torch.Tensor(1, n_heads, 1, self.head_dim))
        self.att_dst = nn.Parameter(torch.Tensor(1, n_heads, 1, self.head_dim))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

        self.bias = nn.Parameter(torch.zeros(out_features))
        self.norm = nn.LayerNorm(out_features)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, _ = x.shape
        device = x.device

        h_src = self.lin_src(x).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        h_dst = self.lin_dst(x).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)

        alpha_src = (h_src * self.att_src).sum(dim=-1, keepdim=True)
        alpha_dst = (h_dst * self.att_dst).sum(dim=-1, keepdim=True)

        scores = alpha_src + alpha_dst.transpose(-1, -2)
        scores = F.leaky_relu(scores, negative_slope=self.alpha)

        eye = torch.eye(N, device=device).unsqueeze(0).unsqueeze(0)
        edge_mask = adj.unsqueeze(1).bool() | eye.bool()

        if padding_mask is not None:
            node_mask_2d = (padding_mask.unsqueeze(1) & padding_mask.unsqueeze(2)).unsqueeze(1)
            edge_mask = edge_mask & node_mask_2d

        scores = scores.masked_fill(~edge_mask, -1e9)
        att_weights = F.softmax(scores, dim=-1)
        att_weights = torch.nan_to_num(att_weights, nan=0.0)
        att_weights = self.dropout(att_weights)

        out = torch.matmul(att_weights, h_dst).transpose(1, 2).contiguous().view(B, N, self.out_features)
        out = out + self.bias
        out = F.elu(out)
        out = self.norm(out)

        if padding_mask is not None:
            out = out * padding_mask.unsqueeze(-1).float()
        return out


class GNNBackbone(nn.Module):
    """Stacked GCN or GAT encoder backbone."""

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
        concept_ids: torch.Tensor,
        adjacency_matrix: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        B, N = concept_ids.shape
        x = self.embedding(concept_ids)
        if adjacency_matrix is None:
            adjacency_matrix = torch.zeros(B, N, N, device=concept_ids.device, dtype=torch.bool)
        for layer in self.layers:
            residual = x
            x = layer(x, adjacency_matrix, padding_mask=padding_mask)
            x = x + residual
        return self.final_norm(x)


class GNNBaseline(nn.Module):
    """Complete GNN baseline (backbone + task head)."""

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
# Graph Transformer Baseline
# ===========================================================================

class GraphTransformerAttention(nn.Module):
    """Multi-Head Self-Attention with structural edge bias."""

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
            self.edge_bias = nn.Embedding(2, n_heads)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        adjacency_matrix: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, _ = x.shape
        q = self.q_proj(x).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if self.use_edge_bias and adjacency_matrix is not None:
            adj_indices = adjacency_matrix.long().clamp(min=0, max=1)
            bias = self.edge_bias(adj_indices).permute(0, 3, 1, 2)
            scores = scores + bias

        if padding_mask is not None:
            key_mask = padding_mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(~key_mask, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, v).transpose(1, 2).contiguous().view(B, N, self.d_model)
        return self.out_proj(context)


class GraphTransformerLayer(nn.Module):
    """Pre-LayerNorm Graph Transformer layer."""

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
        x: torch.Tensor,
        adjacency_matrix: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = x
        x = residual + self.dropout1(self.attn(self.norm1(x), adjacency_matrix, padding_mask))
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
        concept_ids: torch.Tensor,
        adjacency_matrix: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        x = self.embedding(concept_ids)
        for layer in self.layers:
            x = layer(x, adjacency_matrix, padding_mask=padding_mask)
        return self.final_norm(x)


class GraphTransformerBaseline(nn.Module):
    """Complete Graph Transformer baseline (backbone + task head)."""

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


def build_gcn_baseline(**kwargs: Any) -> GNNBaseline:
    return build_gnn_baseline(gnn_type="gcn", **kwargs)


def build_gat_baseline(**kwargs: Any) -> GNNBaseline:
    return build_gnn_baseline(gnn_type="gat", **kwargs)
