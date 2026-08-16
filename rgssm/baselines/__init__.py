"""Baseline models for comparison: GCN, GAT, and Graph Transformer."""

from rgssm.baselines.gnn import (
    GATLayer,
    GCNLayer,
    GNNBackbone,
    GNNBaseline,
    build_gnn_baseline,
)
from rgssm.baselines.graph_transformer import (
    GraphTransformerAttention,
    GraphTransformerBackbone,
    GraphTransformerBaseline,
    GraphTransformerLayer,
    build_graph_transformer_baseline,
)

def build_gcn_baseline(**kwargs):
    return build_gnn_baseline(gnn_type="gcn", **kwargs)


def build_gat_baseline(**kwargs):
    return build_gnn_baseline(gnn_type="gat", **kwargs)


__all__ = [
    "GCNLayer",
    "GATLayer",
    "GNNBackbone",
    "GNNBaseline",
    "build_gnn_baseline",
    "build_gcn_baseline",
    "build_gat_baseline",
    "GraphTransformerAttention",
    "GraphTransformerLayer",
    "GraphTransformerBackbone",
    "GraphTransformerBaseline",
    "build_graph_transformer_baseline",
]
