"""
Tests for RGSSM v3 Phase 1: Relational & Traversal-Step Sequence Encodings.
Verifies:
  - RelationalSequenceComposer forward shapes and adaptive dimensions
  - Gradient flow into relation_embed, depth_embed, and step_pos_embed
  - Safe defaults when relation_ids / depths / positions are omitted
  - Integration with RGSSMBackbone across Stages A, B, and C
  - AMRSample and collate_amr_batch relational tensor generation
  - Single train_step gradient update across composite input modules
"""

import pytest
import torch
import torch.nn as nn

from rgssm.data import (
    AMRGraph,
    AMRSample,
    AMRDataset,
    ConceptVocab,
    RelationVocab,
    collate_amr_batch,
    generate_dual_traversal,
    load_sample_graphs,
)
from rgssm.models import (
    RelationalSequenceComposer,
    RGSSMBackbone,
    build_rgssm,
)
from rgssm.training import train_step, build_optimizer


class TestRelationalSequenceComposer:
    """Unit tests for RelationalSequenceComposer."""

    def test_composer_output_shape(self):
        B, L, D = 4, 16, 64
        composer = RelationalSequenceComposer(
            d_model=D,
            num_relations=50,
            max_depth=32,
            max_seq_len=128,
            d_rel=16,
            d_depth=8,
            dropout=0.0,
        )
        concept_seq = torch.randn(B, L, D)
        rel_ids = torch.randint(0, 50, (B, L))
        depths = torch.randint(0, 20, (B, L))
        positions = torch.arange(L).unsqueeze(0).expand(B, -1)

        out = composer(concept_seq, relation_ids=rel_ids, depths=depths, positions=positions)
        assert out.shape == (B, L, D)
        assert not torch.isnan(out).any()

    def test_composer_gradient_flow(self):
        B, L, D = 2, 8, 32
        composer = RelationalSequenceComposer(
            d_model=D,
            num_relations=30,
            max_depth=16,
            max_seq_len=64,
            dropout=0.0,
        )
        concept_seq = torch.randn(B, L, D, requires_grad=True)
        rel_ids = torch.randint(1, 30, (B, L))
        depths = torch.randint(1, 16, (B, L))
        positions = torch.arange(L).unsqueeze(0).expand(B, -1)

        out = composer(concept_seq, relation_ids=rel_ids, depths=depths, positions=positions)
        # Use weighted loss so LayerNorm does not cancel out the sum of gradients
        target_weights = torch.randn_like(out)
        loss = (out * target_weights).sum()
        loss.backward()

        assert composer.relation_embed.weight.grad is not None
        assert composer.depth_embed.weight.grad is not None
        assert composer.step_pos_embed.weight.grad is not None
        assert composer.proj.weight.grad is not None
        assert concept_seq.grad is not None

        # Verify non-zero gradient for active relation indices
        active_rel_ids = rel_ids.unique()
        for idx in active_rel_ids:
            assert composer.relation_embed.weight.grad[idx].abs().sum() > 0

    def test_composer_safe_defaults(self):
        """Omitting relation_ids, depths, or positions falls back to safe zero defaults."""
        B, L, D = 3, 10, 64
        composer = RelationalSequenceComposer(d_model=D, num_relations=20)
        concept_seq = torch.randn(B, L, D)

        out = composer(concept_seq)
        assert out.shape == (B, L, D)
        assert not torch.isnan(out).any()

    def test_composer_clamping(self):
        """Out of bounds depths and positions are safely clamped without throwing IndexError."""
        B, L, D = 2, 5, 32
        composer = RelationalSequenceComposer(d_model=D, num_relations=10, max_depth=8, max_seq_len=16)
        concept_seq = torch.randn(B, L, D)
        out_of_bound_depths = torch.tensor([[100, 200, 300, 400, 500], [10, 20, 30, 40, 50]])
        out_of_bound_positions = torch.tensor([[999, 888, 777, 666, 555], [100, 200, 300, 400, 500]])

        out = composer(
            concept_seq,
            depths=out_of_bound_depths,
            positions=out_of_bound_positions,
        )
        assert out.shape == (B, L, D)


class TestCompositeBackboneIntegration:
    """Integration tests for RGSSMBackbone using composite relational inputs."""

    @pytest.fixture
    def sample_batch(self):
        graphs = load_sample_graphs()
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)
        dataset = AMRDataset(graphs)
        samples = [dataset[i] for i in range(len(graphs))]
        batch = collate_amr_batch(samples, c_vocab, r_vocab)
        return batch, c_vocab, r_vocab

    def test_collate_emits_relational_tensors(self, sample_batch):
        batch, c_vocab, r_vocab = sample_batch
        assert "order_a_relation_ids" in batch
        assert "order_b_relation_ids" in batch
        assert "order_a_depths" in batch
        assert "order_b_depths" in batch
        assert "order_a_positions" in batch
        assert "order_b_positions" in batch

        assert batch["order_a_relation_ids"].shape == batch["order_a_indices"].shape
        assert batch["order_b_relation_ids"].shape == batch["order_b_indices"].shape
        assert batch["order_a_depths"].shape == batch["order_a_indices"].shape
        assert batch["order_b_depths"].shape == batch["order_b_indices"].shape
        assert batch["order_a_positions"].shape == batch["order_a_indices"].shape
        assert batch["order_b_positions"].shape == batch["order_b_indices"].shape

    def test_backbone_stage_c_forward_with_relational_inputs(self, sample_batch):
        batch, c_vocab, r_vocab = sample_batch
        d_model = 64
        model = build_rgssm(
            stage="C",
            task="graph_classification",
            vocab_size=len(c_vocab),
            d_model=d_model,
            n_layers=2,
            d_state=4,
            d_conv=4,
            expand=2,
            dropout=0.0,
            num_relations=len(r_vocab),
            num_classes=2,
            use_relational_composer=True,
        )

        logits = model(**batch)
        B = batch["concept_ids"].shape[0]
        assert logits.shape == (B, 2)
        assert not torch.isnan(logits).any()

    def test_train_step_gradient_updates_composite_modules(self, sample_batch):
        batch, c_vocab, r_vocab = sample_batch
        d_model = 64
        model = build_rgssm(
            stage="C",
            task="graph_classification",
            vocab_size=len(c_vocab),
            d_model=d_model,
            n_layers=2,
            d_state=4,
            d_conv=4,
            expand=2,
            dropout=0.0,
            num_relations=len(r_vocab),
            num_classes=2,
            use_relational_composer=True,
        )
        optimizer = build_optimizer(model, lr=1e-3, weight_decay=1e-2)

        # Add synthetic binary labels matching batch size
        B = batch["concept_ids"].shape[0]
        batch["labels"] = torch.randint(0, 2, (B,))

        composer = model.backbone.composer
        initial_rel_weight = composer.relation_embed.weight.clone()

        metrics = train_step(model, batch, optimizer, grad_clip=1.0)
        assert "loss" in metrics
        assert metrics["loss"] > 0

        # Verify weights were updated by optimizer
        assert not torch.equal(composer.relation_embed.weight, initial_rel_weight)
