"""
Tests for Baseline Models (Phase 1): GCN, GAT, and Graph Transformer.

Tests verify:
  1. GCNLayer and GATLayer produce correct output shapes and handle padding
  2. Full GNNBaselines (GCN and GAT) run forward and backward passes
  3. GraphTransformerLayer and GraphTransformerBaseline produce correct shapes with O(N^2) attention
  4. All baselines seamlessly consume collated batches from collate_amr_batch
"""

from __future__ import annotations

import pytest
import torch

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
from rgssm.data.amr_parser import load_sample_graphs
from rgssm.data.collate import ConceptVocab, RelationVocab, collate_amr_batch
from rgssm.data.dataset import AMRDataset


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_data():
    graphs = load_sample_graphs()
    c_vocab = ConceptVocab.from_graphs(graphs)
    r_vocab = RelationVocab.from_graphs(graphs)
    dataset = AMRDataset(graphs)
    batch = collate_amr_batch([dataset[0], dataset[1]], c_vocab, r_vocab)
    return {
        "graphs": graphs,
        "concept_vocab": c_vocab,
        "relation_vocab": r_vocab,
        "dataset": dataset,
        "batch": batch,
    }


# ── Test: GNN Layers ────────────────────────────────────────────────────────

class TestGNNLayers:
    """Unit tests for individual GCN and GAT layers."""

    def test_gcn_layer_shape(self):
        B, N, D_in, D_out = 2, 6, 32, 64
        layer = GCNLayer(D_in, D_out)
        x = torch.randn(B, N, D_in)
        adj = torch.randint(0, 2, (B, N, N)).bool()
        padding_mask = torch.tensor([[True, True, True, True, False, False],
                                     [True, True, True, True, True, True]])

        out = layer(x, adj, padding_mask=padding_mask)
        assert out.shape == (B, N, D_out)
        # Padding positions in batch 0 should be masked to zero
        assert torch.all(out[0, 4:] == 0)

    def test_gat_layer_shape(self):
        B, N, D_in, D_out = 2, 6, 32, 64
        layer = GATLayer(D_in, D_out, n_heads=4)
        x = torch.randn(B, N, D_in)
        adj = torch.randint(0, 2, (B, N, N)).bool()
        padding_mask = torch.tensor([[True, True, True, True, False, False],
                                     [True, True, True, True, True, True]])

        out = layer(x, adj, padding_mask=padding_mask)
        assert out.shape == (B, N, D_out)
        assert torch.all(out[0, 4:] == 0)


# ── Test: GNN Baselines ─────────────────────────────────────────────────────

class TestGNNBaseline:
    """Tests for full GNN models (GCN and GAT variants)."""

    def test_gcn_baseline_forward(self, sample_data):
        batch = sample_data["batch"]
        vocab_size = len(sample_data["concept_vocab"])

        model = build_gnn_baseline(
            gnn_type="gcn",
            task="denoising",
            vocab_size=vocab_size,
            d_model=64,
            n_layers=2,
        )

        out = model(**batch)
        B, N = batch["concept_ids"].shape
        assert out.shape == (B, N, vocab_size)

    def test_gat_baseline_forward(self, sample_data):
        batch = sample_data["batch"]
        vocab_size = len(sample_data["concept_vocab"])

        model = build_gnn_baseline(
            gnn_type="gat",
            task="denoising",
            vocab_size=vocab_size,
            d_model=64,
            n_layers=2,
            n_heads=4,
        )

        out = model(**batch)
        B, N = batch["concept_ids"].shape
        assert out.shape == (B, N, vocab_size)

    def test_gnn_gradient_flow(self, sample_data):
        batch = sample_data["batch"]
        vocab_size = len(sample_data["concept_vocab"])

        model = build_gnn_baseline(
            gnn_type="gcn",
            task="denoising",
            vocab_size=vocab_size,
            d_model=32,
            n_layers=2,
        )

        out = model(**batch)
        loss = out.sum()
        loss.backward()

        has_grad = any(p.grad is not None for p in model.parameters() if p.requires_grad)
        assert has_grad


# ── Test: Graph Transformer Baseline ────────────────────────────────────────

class TestGraphTransformerBaseline:
    """Tests for Graph Transformer baseline."""

    def test_graph_transformer_attention_shape(self):
        B, N, D = 2, 8, 64
        attn = GraphTransformerAttention(d_model=D, n_heads=4, use_edge_bias=True)
        x = torch.randn(B, N, D)
        adj = torch.randint(0, 2, (B, N, N)).bool()
        padding_mask = torch.ones(B, N, dtype=torch.bool)

        out = attn(x, adj, padding_mask=padding_mask)
        assert out.shape == (B, N, D)

    def test_graph_transformer_baseline_forward(self, sample_data):
        batch = sample_data["batch"]
        vocab_size = len(sample_data["concept_vocab"])

        model = build_graph_transformer_baseline(
            task="denoising",
            vocab_size=vocab_size,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=128,
        )

        out = model(**batch)
        B, N = batch["concept_ids"].shape
        assert out.shape == (B, N, vocab_size)

    def test_graph_transformer_gradient_flow(self, sample_data):
        batch = sample_data["batch"]
        vocab_size = len(sample_data["concept_vocab"])

        model = build_graph_transformer_baseline(
            task="denoising",
            vocab_size=vocab_size,
            d_model=32,
            n_layers=2,
            n_heads=4,
        )

        out = model(**batch)
        loss = out.sum()
        loss.backward()

        has_grad = any(p.grad is not None for p in model.parameters() if p.requires_grad)
        assert has_grad
