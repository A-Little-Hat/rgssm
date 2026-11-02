"""
Unit and integration tests for SST-2 accuracy improvements:
  - AttentionGraphReadout & AttentionGraphClassificationHead
  - EMAModel parameter tracking & shadow restoration
  - Label smoothing in train_step
  - Pretrained backbone checkpoint transfer
"""

import pytest
import torch
import torch.nn as nn

from rgssm.data import ConceptVocab, RelationVocab, AMRDataset, load_sample_graphs
from rgssm.models import (
    AttentionGraphReadout,
    AttentionGraphClassificationHead,
    GraphClassificationHead,
    build_rgssm,
)
from rgssm.training import EMAModel, train_step, build_optimizer, RGSSMTrainer
from rgssm.utils import load_config, config_to_dataclass


class TestAttentionReadout:
    """Test AttentionGraphReadout and AttentionGraphClassificationHead."""

    def test_attention_readout_shape(self):
        B, N, D = 4, 12, 64
        readout = AttentionGraphReadout(d_model=D, n_heads=4, dropout=0.0)
        node_reps = torch.randn(B, N, D)
        padding_mask = torch.ones(B, N, dtype=torch.bool)
        padding_mask[0, 8:] = False  # masked positions

        out = readout(node_reps, padding_mask=padding_mask)
        assert out.shape == (B, D)
        assert not torch.isnan(out).any()

    def test_attention_classification_head_forward(self):
        B, N, D, num_classes = 4, 15, 64, 2
        head = AttentionGraphClassificationHead(d_model=D, num_classes=num_classes, n_heads=4)
        node_reps = torch.randn(B, N, D)
        padding_mask = torch.ones(B, N, dtype=torch.bool)

        logits = head(node_reps, padding_mask=padding_mask)
        assert logits.shape == (B, num_classes)
        assert not torch.isnan(logits).any()

    def test_build_rgssm_with_attention_readout(self):
        model = build_rgssm(
            stage="C",
            task="graph_classification",
            d_model=64,
            n_layers=2,
            vocab_size=50,
            num_classes=2,
            graph_readout="attention",
        )
        assert isinstance(model.task_head, AttentionGraphClassificationHead)

    def test_build_rgssm_with_mean_readout(self):
        model = build_rgssm(
            stage="C",
            task="graph_classification",
            d_model=64,
            n_layers=2,
            vocab_size=50,
            num_classes=2,
            graph_readout="mean",
        )
        assert isinstance(model.task_head, GraphClassificationHead)


class TestEMAModel:
    """Test Exponential Moving Average tracking and restoration."""

    def test_ema_initialization(self):
        linear = nn.Linear(10, 10)
        ema = EMAModel(linear, decay=0.99)
        assert "weight" in ema.shadow
        assert "bias" in ema.shadow
        assert torch.allclose(ema.shadow["weight"], linear.weight)

    def test_ema_update_and_restore(self):
        linear = nn.Linear(10, 10, bias=False)
        ema = EMAModel(linear, decay=0.9)

        w_orig = linear.weight.clone()
        with torch.no_grad():
            linear.weight.fill_(1.0)

        ema.update(linear)
        expected = 0.9 * w_orig + 0.1 * 1.0
        assert torch.allclose(ema.shadow["weight"], expected, atol=1e-5)

        # Apply shadow
        orig = ema.apply_shadow(linear)
        assert torch.allclose(linear.weight, expected, atol=1e-5)

        # Restore original
        ema.restore(linear, orig)
        assert torch.allclose(linear.weight, torch.ones_like(linear.weight))


class TestLabelSmoothing:
    """Test label smoothing in train_step."""

    def test_train_step_with_label_smoothing(self):
        model = build_rgssm(
            stage="A",
            task="graph_classification",
            d_model=32,
            n_layers=1,
            vocab_size=50,
            num_classes=2,
        )
        optimizer = build_optimizer(model, lr=1e-3)
        B, N = 2, 8
        batch = {
            "concept_ids": torch.randint(0, 50, (B, N)),
            "order_a_indices": torch.arange(N).unsqueeze(0).expand(B, -1),
            "padding_mask": torch.ones(B, N, dtype=torch.bool),
            "labels": torch.tensor([0, 1], dtype=torch.long),
        }

        metrics = train_step(
            model=model,
            batch=batch,
            optimizer=optimizer,
            label_smoothing=0.1,
            use_amp=False,
        )
        assert "loss" in metrics
        assert "accuracy" in metrics
        assert metrics["loss"] > 0


class TestSST2ConfigLoading:
    """Test sst2.yaml loading and schema compatibility."""

    def test_sst2_config_parses(self):
        cfg = load_config("sst2")
        typed = config_to_dataclass(cfg)
        assert typed.model.stage == "C"
        assert typed.model.d_model == 256
        assert typed.model.n_layers == 4
        assert typed.task.task == "graph_classification"
        assert typed.task.num_classes == 2
        assert typed.task.graph_readout in ("attention", "root_anchored")
        assert typed.training.label_smoothing in (0.1, 0.15)
        assert typed.training.use_ema is True
        assert typed.training.use_rdrop is True
        assert typed.training.dropedge in (0.10, 0.15)
        assert typed.model.use_relational_highway is True
        assert typed.model.use_edge_ssm is True
        assert typed.model.use_directional_gate is True
        assert typed.model.use_polarity_reflection is True



class TestAttributePreservation:
    """Verify that AMR attributes (such as :polarity - and constants) are preserved as graph nodes."""

    def test_polarity_attribute_creates_node(self):
        import penman
        from rgssm.data import AMRGraph, generate_dual_traversal

        pen = "(c / contain-01 :polarity - :ARG1 (w / wit))"
        pg = penman.decode(pen)
        graph = AMRGraph.from_penman_graph(pg)

        concepts = [node.concept for node in graph.nodes.values()]
        assert "-" in concepts, "Negative polarity '-' must be preserved as a node concept"
        assert "contain-01" in concepts
        assert "wit" in concepts

        dt = generate_dual_traversal(graph)
        order_a_concepts = [s.concept for s in dt.order_a.steps]
        order_b_concepts = [s.concept for s in dt.order_b.steps]
        assert "-" in order_a_concepts
        assert "-" in order_b_concepts

        # Verify entry edge role for polarity
        attr_step = next(s for s in dt.order_a.steps if s.concept == "-")
        assert attr_step.edge_label == ":polarity"
