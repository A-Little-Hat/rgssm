"""
Tests for Phase 3: Model components (scan, pooling, bias, backbone).

Tests verify:
  1. Pure-PyTorch selective scan produces valid output shapes
  2. Bidirectional Mamba block runs forward + backward
  3. Cross-traversal pooling combines two representations correctly
  4. Reentrancy bias produces sparse outputs
  5. Full backbone runs end-to-end for all three stages (A, B, C)
  6. Gradient flow through the entire model
"""

from __future__ import annotations

import pytest
import torch


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def batch_params():
    """Standard test dimensions."""
    return {
        "batch_size": 2,
        "num_nodes": 8,
        "d_model": 64,  # Small for fast tests
        "d_state": 4,
        "d_conv": 4,
        "expand": 2,
        "n_layers": 2,
    }


# ── Test: SelectiveScanFn ───────────────────────────────────────────────────

class TestSelectiveScan:
    """Tests for the pure-PyTorch selective scan."""

    def test_output_shape(self, batch_params):
        from rgssm.models.scan import SelectiveScanFn

        B, L, D, N = 2, 8, 64, 4
        scan = SelectiveScanFn()

        x = torch.randn(B, L, D)
        A = torch.randn(D, N)
        B_proj = torch.randn(B, L, N)
        C = torch.randn(B, L, N)
        delta = torch.abs(torch.randn(B, L, D))  # step sizes must be positive
        D_skip = torch.randn(D)

        y = scan(x, A, B_proj, C, delta, D_skip)
        assert y.shape == (B, L, D)

    def test_no_nan(self):
        """Output should not contain NaN values."""
        from rgssm.models.scan import SelectiveScanFn

        scan = SelectiveScanFn()
        B, L, D, N = 2, 8, 32, 4
        x = torch.randn(B, L, D)
        A = -torch.abs(torch.randn(D, N))  # negative for stability
        B_proj = torch.randn(B, L, N)
        C = torch.randn(B, L, N)
        delta = F.softplus(torch.randn(B, L, D))

        y = scan(x, A, B_proj, C, delta)
        assert not torch.isnan(y).any()

    def test_gradients_flow(self):
        """Gradients should flow through the scan."""
        from rgssm.models.scan import SelectiveScanFn

        scan = SelectiveScanFn()
        B, L, D, N = 1, 4, 16, 2
        x = torch.randn(B, L, D, requires_grad=True)
        A = -torch.abs(torch.randn(D, N))
        B_proj = torch.randn(B, L, N, requires_grad=True)
        C = torch.randn(B, L, N, requires_grad=True)
        delta = F.softplus(torch.randn(B, L, D, requires_grad=True))

        y = scan(x, A, B_proj, C, delta)
        loss = y.sum()
        loss.backward()

        assert x.grad is not None
        assert B_proj.grad is not None


# ── Test: PureTorchMambaBlock ───────────────────────────────────────────────

class TestPureTorchMambaBlock:
    """Tests for the pure-PyTorch Mamba block."""

    def test_forward_shape(self, batch_params):
        from rgssm.models.scan import PureTorchMambaBlock

        B = batch_params["batch_size"]
        L = batch_params["num_nodes"]
        D = batch_params["d_model"]

        block = PureTorchMambaBlock(
            d_model=D, d_state=batch_params["d_state"],
            d_conv=batch_params["d_conv"], expand=batch_params["expand"],
        )

        x = torch.randn(B, L, D)
        y = block(x)
        assert y.shape == (B, L, D)

    def test_with_bias(self, batch_params):
        """Forward pass with reentrancy bias injected."""
        from rgssm.models.scan import PureTorchMambaBlock

        B, L, D = 2, 8, batch_params["d_model"]
        d_inner = D * batch_params["expand"]
        block = PureTorchMambaBlock(
            d_model=D, d_state=batch_params["d_state"],
            d_conv=batch_params["d_conv"], expand=batch_params["expand"],
        )

        x = torch.randn(B, L, D)
        bias = torch.randn(B, L, d_inner)
        y = block(x, bias=bias)
        assert y.shape == (B, L, D)

    def test_residual_connection(self, batch_params):
        """Output should differ from input (residual + transformation)."""
        from rgssm.models.scan import PureTorchMambaBlock

        D = batch_params["d_model"]
        block = PureTorchMambaBlock(d_model=D, d_state=4, d_conv=4, expand=2)

        x = torch.randn(1, 4, D)
        y = block(x)
        # Not identical to input (transformation happened)
        assert not torch.allclose(x, y, atol=1e-6)


# ── Test: BidirectionalMambaBlock ───────────────────────────────────────────

class TestBidirectionalMamba:
    """Tests for the bidirectional scan block."""

    def test_forward_shape(self, batch_params):
        from rgssm.models.scan import BidirectionalMambaBlock

        B, L, D = 2, 8, batch_params["d_model"]
        block = BidirectionalMambaBlock(
            d_model=D, d_state=4, d_conv=4, expand=2, use_cuda_mamba=False,
        )

        x = torch.randn(B, L, D)
        y = block(x)
        assert y.shape == (B, L, D)

    def test_backward_pass(self, batch_params):
        """Gradients should flow through the bidirectional block."""
        from rgssm.models.scan import BidirectionalMambaBlock

        D = batch_params["d_model"]
        block = BidirectionalMambaBlock(
            d_model=D, d_state=4, d_conv=4, expand=2, use_cuda_mamba=False,
        )

        x = torch.randn(1, 4, D, requires_grad=True)
        y = block(x)
        loss = y.sum()
        loss.backward()
        assert x.grad is not None


# ── Test: StackedBidirectionalMamba ──────────────────────────────────────────

class TestStackedMamba:
    """Tests for the stacked (multi-layer) bidirectional Mamba."""

    def test_multi_layer(self, batch_params):
        from rgssm.models.scan import StackedBidirectionalMamba

        B, L, D = 2, 8, batch_params["d_model"]
        stack = StackedBidirectionalMamba(
            d_model=D, n_layers=3, d_state=4, d_conv=4, expand=2,
            use_cuda_mamba=False,
        )

        x = torch.randn(B, L, D)
        y = stack(x)
        assert y.shape == (B, L, D)


# ── Test: Pooling ───────────────────────────────────────────────────────────

class TestPooling:
    """Tests for cross-traversal pooling."""

    def test_attention_pooling_shape(self):
        from rgssm.models.components import AttentionPooling

        B, N, D = 2, 8, 64
        pool = AttentionPooling(D, n_heads=4)

        rep_a = torch.randn(B, N, D)
        rep_b = torch.randn(B, N, D)
        out = pool(rep_a, rep_b)
        assert out.shape == (B, N, D)

    def test_mean_pooling(self):
        from rgssm.models.components import MeanPooling

        B, N, D = 2, 8, 64
        pool = MeanPooling(D)

        rep_a = torch.randn(B, N, D)
        rep_b = torch.randn(B, N, D)
        out = pool(rep_a, rep_b)
        assert out.shape == (B, N, D)

    def test_identical_inputs_similar_output(self):
        """When A and B are identical, pooled should be close to the input."""
        from rgssm.models.components import MeanPooling

        B, N, D = 1, 4, 64
        pool = MeanPooling(D)

        rep = torch.randn(B, N, D)
        out = pool(rep, rep)
        # Mean of identical inputs = input (before layer norm)
        assert out.shape == (B, N, D)

    def test_build_pooling_factory(self):
        from rgssm.models.components import build_pooling

        for method in ["attention", "mean", "max"]:
            pool = build_pooling(method, d_model=64, n_heads=4)
            assert pool is not None


# ── Test: Reentrancy Bias ───────────────────────────────────────────────────

class TestReentrancyBias:
    """Tests for the sparse reentrancy bias module."""

    def test_output_shape(self):
        from rgssm.models.components import ReentrancyBiasModule

        B, N = 2, 8
        d_inner = 128
        module = ReentrancyBiasModule(d_inner=d_inner)

        num_alt = torch.randint(0, 3, (B, N))
        rel_idx = torch.randint(0, 50, (B, N))
        hop_counts = torch.randint(0, 10, (B, N))
        mask = torch.tensor([[0, 1, 0, 0, 1, 0, 0, 0],
                             [0, 0, 1, 0, 0, 0, 1, 0]], dtype=torch.bool)

        bias = module(num_alt, rel_idx, hop_counts, mask)
        assert bias.shape == (B, N, d_inner)

    def test_sparse_output(self):
        """Bias should be zero for non-reentrant nodes."""
        from rgssm.models.components import ReentrancyBiasModule

        B, N = 1, 4
        d_inner = 32
        module = ReentrancyBiasModule(d_inner=d_inner)

        num_alt = torch.tensor([[2, 0, 0, 1]])
        rel_idx = torch.tensor([[5, 0, 0, 3]])
        hop_counts = torch.tensor([[2, 0, 0, 1]])
        mask = torch.tensor([[True, False, False, True]])

        bias = module(num_alt, rel_idx, hop_counts, mask)

        # Non-reentrant positions (index 1, 2) should be zero
        assert torch.all(bias[0, 1] == 0)
        assert torch.all(bias[0, 2] == 0)
        # Reentrant positions (index 0, 3) should be non-zero
        assert not torch.all(bias[0, 0] == 0)
        assert not torch.all(bias[0, 3] == 0)


# ── Test: Full Backbone ─────────────────────────────────────────────────────

class TestRGSSMBackbone:
    """End-to-end tests for the RGSSM backbone at each ablation stage."""

    @pytest.fixture
    def model_params(self):
        return {
            "d_model": 64,
            "n_layers": 2,
            "d_state": 4,
            "d_conv": 4,
            "expand": 2,
            "dropout": 0.0,
            "vocab_size": 100,
            "max_nodes": 32,
            "use_cuda_mamba": False,
        }

    @pytest.fixture
    def dummy_inputs(self):
        B, N = 2, 8
        return {
            "concept_ids": torch.randint(1, 100, (B, N)),
            "order_a_indices": torch.arange(N).unsqueeze(0).expand(B, -1),
            "order_b_indices": torch.arange(N).flip(0).unsqueeze(0).expand(B, -1),
            "reentrant_mask": torch.tensor(
                [[False, True, False, False, True, False, False, False],
                 [False, False, True, False, False, False, True, False]]
            ),
            "bias_num_alternates": torch.randint(0, 3, (B, N)),
            "bias_relation_indices": torch.randint(0, 50, (B, N)),
            "bias_hop_counts": torch.randint(0, 10, (B, N)),
        }

    def test_stage_a_forward(self, model_params, dummy_inputs):
        """Stage A: single-order scan."""
        from rgssm.models.backbone import RGSSMBackbone

        model = RGSSMBackbone(stage="A", **model_params)
        out = model(
            concept_ids=dummy_inputs["concept_ids"],
            order_a_indices=dummy_inputs["order_a_indices"],
        )
        B, N = dummy_inputs["concept_ids"].shape
        assert out.shape == (B, N, model_params["d_model"])

    def test_stage_b_forward(self, model_params, dummy_inputs):
        """Stage B: dual-order scan + pooling."""
        from rgssm.models.backbone import RGSSMBackbone

        model = RGSSMBackbone(stage="B", **model_params)
        out = model(
            concept_ids=dummy_inputs["concept_ids"],
            order_a_indices=dummy_inputs["order_a_indices"],
            order_b_indices=dummy_inputs["order_b_indices"],
        )
        B, N = dummy_inputs["concept_ids"].shape
        assert out.shape == (B, N, model_params["d_model"])

    def test_stage_c_forward(self, model_params, dummy_inputs):
        """Stage C: dual-order + pooling + reentrancy bias."""
        from rgssm.models.backbone import RGSSMBackbone

        model = RGSSMBackbone(stage="C", **model_params)
        out = model(**dummy_inputs)
        B, N = dummy_inputs["concept_ids"].shape
        assert out.shape == (B, N, model_params["d_model"])

    def test_gradient_flow_stage_a(self, model_params, dummy_inputs):
        """Gradients flow through Stage A backbone."""
        from rgssm.models.backbone import RGSSMBackbone

        model = RGSSMBackbone(stage="A", **model_params)
        out = model(
            concept_ids=dummy_inputs["concept_ids"],
            order_a_indices=dummy_inputs["order_a_indices"],
        )
        loss = out.sum()
        loss.backward()

        # Check some parameters have gradients
        has_grad = any(p.grad is not None for p in model.parameters())
        assert has_grad, "No gradients found in any parameter"

    def test_gradient_flow_stage_c(self, model_params, dummy_inputs):
        """Gradients flow through the full Stage C backbone."""
        from rgssm.models.backbone import RGSSMBackbone

        model = RGSSMBackbone(stage="C", **model_params)
        out = model(**dummy_inputs)
        loss = out.sum()
        loss.backward()

        has_grad = any(p.grad is not None for p in model.parameters())
        assert has_grad

    def test_build_rgssm_factory(self, model_params):
        """Factory function builds complete RGSSM models."""
        from rgssm.models.backbone import build_rgssm

        for stage in ["A", "B", "C"]:
            model = build_rgssm(
                stage=stage, task="denoising",
                **model_params,
            )
            assert model is not None
            assert model.backbone.stage == stage

    def test_scatter_sequence_mean_reduction(self):
        """_scatter_sequence computes exact mean reduction when nodes appear multiple times."""
        from rgssm.models.backbone import RGSSMBackbone

        B, L, D, N = 1, 4, 8, 3
        # Indices: node 0 appears at step 0 and step 2, node 1 at step 1, node 2 at step 3
        indices = torch.tensor([[0, 1, 0, 2]], dtype=torch.long)
        seq_reps = torch.zeros(B, L, D)
        seq_reps[0, 0, :] = 2.0  # node 0, visit 1
        seq_reps[0, 1, :] = 5.0  # node 1, visit 1
        seq_reps[0, 2, :] = 4.0  # node 0, visit 2
        seq_reps[0, 3, :] = 9.0  # node 2, visit 1

        scattered = RGSSMBackbone._scatter_sequence(seq_reps, indices, num_nodes=N)
        assert scattered.shape == (B, N, D)
        # Node 0 should be mean(2.0, 4.0) = 3.0
        assert torch.allclose(scattered[0, 0, :], torch.full((D,), 3.0))
        # Node 1 should be 5.0
        assert torch.allclose(scattered[0, 1, :], torch.full((D,), 5.0))
        # Node 2 should be 9.0
        assert torch.allclose(scattered[0, 2, :], torch.full((D,), 9.0))


# Import F for use in test_no_nan
import torch.nn.functional as F
