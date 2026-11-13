"""
Neural network models and architecture components for RGSSM.

Includes:
  - Selective state-space scan primitives (pure PyTorch & compiled CUDA fallback)
  - Bidirectional Mamba scanning blocks and multi-layer stacks
  - Sparse reentrancy bias injection module
  - Cross-traversal pooling mechanisms (Attention, Mean, Max)
  - Task readout heads (Denoising, Graph/Node Classification)
  - RGSSMBackbone encoder (Stages A, B, C) and top-level model wrapper
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from rgssm.utils import get_logger

log = get_logger(__name__)


# ===========================================================================
# Selective State-Space Scan Primitives (Pure PyTorch)
# ===========================================================================

class SelectiveScanFn:
    """Pure-PyTorch implementation of the selective state-space scan.

    Implements the discrete-time state-space recurrence:
        h_t = exp(Δ_t · A) · h_{t-1} + Δ_t · B_t · x_t
        y_t = C_t · h_t + D · x_t
    """

    @staticmethod
    def forward(
        u: torch.Tensor,        # (B, L, D) — input sequence
        delta: torch.Tensor,    # (B, L, D) — input-dependent step sizes
        A: torch.Tensor,        # (D, N) — state transition matrix
        B: torch.Tensor,        # (B, L, N) — input projection
        C: torch.Tensor,        # (B, L, N) — output projection
        D: Optional[torch.Tensor] = None,  # (D,) — skip connection
        delta_bias: Optional[torch.Tensor] = None,  # (D,) — bias for delta
        delta_softplus: bool = True,
    ) -> torch.Tensor:
        """Run the selective scan sequentially along sequence dimension L."""
        B_size, L, D_dim = u.shape
        N_dim = A.shape[1]

        if delta_bias is not None:
            delta = delta + delta_bias.unsqueeze(0).unsqueeze(0)
        if delta_softplus:
            delta = F.softplus(delta)

        # Discretize A: exp(Δ · A) -> (B, L, D, N)
        delta_A = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))

        # Discretize B: (Δ · u) ⊗ B -> (B, L, D, N)
        delta_u = delta * u
        delta_B_u = delta_u.unsqueeze(-1) * B.unsqueeze(2)

        # Sequential scan over sequence length L
        h = torch.zeros(B_size, D_dim, N_dim, device=u.device, dtype=u.dtype)
        y_list = []

        for t in range(L):
            h = delta_A[:, t] * h + delta_B_u[:, t]
            y_t = torch.einsum("bdn,bn->bd", h, C[:, t])
            y_list.append(y_t)

        y = torch.stack(y_list, dim=1)

        if D is not None:
            y = y + u * D.unsqueeze(0).unsqueeze(0)

        return y

    def __call__(
        self,
        u: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        delta: torch.Tensor,
        D: Optional[torch.Tensor] = None,
        delta_bias: Optional[torch.Tensor] = None,
        delta_softplus: bool = True,
    ) -> torch.Tensor:
        return self.forward(
            u=u,
            delta=delta,
            A=A,
            B=B,
            C=C,
            D=D,
            delta_bias=delta_bias,
            delta_softplus=delta_softplus,
        )


class PureTorchMambaBlock(nn.Module):
    """Pure-PyTorch implementation of the Mamba block with reentrancy bias support."""

    def __init__(
        self,
        d_model: int = 768,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: Optional[int] = None,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        bias: bool = False,
        conv_bias: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank is None else dt_rank

        # In-projection: x -> (z, x_proj)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)

        # 1D Depthwise Convolution
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            bias=conv_bias,
            groups=self.d_inner,
            padding=d_conv - 1,
        )

        # SSM parameter projections
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # Initialize dt_proj bias
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        # S4D real initialization for A: -0.5, -1.5, -2.5, ...
        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(
        self,
        x: torch.Tensor,
        reentrancy_bias: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        rel_delta_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if reentrancy_bias is None and bias is not None:
            reentrancy_bias = bias
        B, L, _ = x.shape

        # In-projection -> (x_proj, z)
        xz = self.in_proj(x)
        x_proj, z = xz.chunk(2, dim=-1)

        # 1D Convolution with causal padding truncation
        x_conv = self.conv1d(x_proj.transpose(1, 2))[:, :, :L].transpose(1, 2)
        x_act = F.silu(x_conv)

        # SSM projections: (dt_rank + 2 * d_state)
        ssm_params = self.x_proj(x_act)
        dt_input, B_ssm, C_ssm = torch.split(
            ssm_params, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )

        dt = self.dt_proj(dt_input)

        # Reentrancy step-size bias injection
        if reentrancy_bias is not None:
            dt = dt + reentrancy_bias

        # Edge-SSM: Relational step-size modulation
        if rel_delta_bias is not None:
            dt = dt + rel_delta_bias

        # Run selective scan
        A = -torch.exp(self.A_log.float())
        y = SelectiveScanFn.forward(
            u=x_act,
            delta=dt,
            A=A,
            B=B_ssm,
            C=C_ssm,
            D=self.D,
            delta_softplus=True,
        )

        # Multiplicative gating with z branch + out-projection
        y = y * F.silu(z)
        out = self.out_proj(y)
        return out


class DirectionalScopeGate(nn.Module):
    """Directional Scope Controller for bidirectional Mamba scans.

    Dynamically gates and balances forward scan (top-down discourse scope)
    and backward scan (bottom-up modifier composition).
    Zero-initialized so that gate = sigma(0) = 0.5 and 2*gate = 1.0,
    guaranteeing mathematical identity equivalence at step 0.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.proj = nn.Linear(2 * d_model, d_model)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        out_fwd: torch.Tensor,
        out_bwd: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cat = torch.cat([out_fwd, out_bwd], dim=-1)
        gate = torch.sigmoid(self.proj(cat))  # [B, T, D] in (0, 1)
        fwd_gated = 2.0 * gate * out_fwd
        bwd_gated = 2.0 * (1.0 - gate) * out_bwd
        return fwd_gated, bwd_gated


class HouseholderPolarityReflection(nn.Module):
    """Algebraic Householder Polarity Reflection Operator.

    Applies an orthogonal involution:
        H_pol = I - 2 * (v_pol * v_pol^T) / ||v_pol||^2
    Satisfies:
        H_pol^2 = I  (involution: double negation returns exact identity)
        ||H_pol x|| = ||x||  (isometry: exact norm preservation)

    Controlled by a learnable scale parameter gamma initialized to 0.0,
    guaranteeing mathematical identity equivalence at step 0:
        x_out = x + gamma * (H_pol(x) - x)
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.v_pol = nn.Parameter(torch.randn(d_model) / math.sqrt(d_model))
        self.gamma = nn.Parameter(torch.zeros(1))

    def reflect_pure(self, x: torch.Tensor) -> torch.Tensor:
        """Apply pure orthogonal Householder involution H_pol x (gamma=1)."""
        v_norm = torch.norm(self.v_pol, p=2) + 1e-8
        u = self.v_pol / v_norm
        proj = torch.sum(x * u, dim=-1, keepdim=True)
        return x - 2.0 * proj * u

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Apply Householder reflection to vectors where mask is True.

        Args:
            x: Tensor of shape [..., d_model]
            mask: Optional boolean or float mask of shape [...] broadcastable to x.
        """
        reflected = self.reflect_pure(x)
        x_eff = x + self.gamma * (reflected - x)

        if mask is None:
            return x_eff

        if mask.dim() < x.dim():
            mask = mask.unsqueeze(-1)
        mask = mask.float()
        return (1.0 - mask) * x + mask * x_eff


class BidirectionalMambaBlock(nn.Module):
    """Bidirectional Mamba block combining forward and backward pure-PyTorch selective scans."""

    def __init__(
        self,
        d_model: int = 768,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        use_directional_gate: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.use_directional_gate = use_directional_gate
        self.fwd_block = PureTorchMambaBlock(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.bwd_block = PureTorchMambaBlock(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.dir_gate = DirectionalScopeGate(d_model) if use_directional_gate else None
        self.merge = nn.Linear(d_model * 2, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        reentrancy_bias: Optional[torch.Tensor] = None,
        rel_delta_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Forward scan
        out_fwd = self.fwd_block(x, reentrancy_bias=reentrancy_bias, rel_delta_bias=rel_delta_bias)

        # Backward scan (reverse sequence, scan, reverse back)
        x_rev = torch.flip(x, dims=[1])
        bias_rev = torch.flip(reentrancy_bias, dims=[1]) if reentrancy_bias is not None else None
        rel_rev = torch.flip(rel_delta_bias, dims=[1]) if rel_delta_bias is not None else None
        out_bwd_rev = self.bwd_block(x_rev, reentrancy_bias=bias_rev, rel_delta_bias=rel_rev)
        out_bwd = torch.flip(out_bwd_rev, dims=[1])

        # Directional Scope Gate
        if self.use_directional_gate and self.dir_gate is not None:
            out_fwd_gated, out_bwd_gated = self.dir_gate(out_fwd, out_bwd)
            merged = self.merge(torch.cat([out_fwd_gated, out_bwd_gated], dim=-1))
        else:
            merged = self.merge(torch.cat([out_fwd, out_bwd], dim=-1))

        out = self.norm(x + merged)
        return out


class StackedBidirectionalMamba(nn.Module):
    """Stack of N bidirectional Mamba layers."""

    def __init__(
        self,
        d_model: int = 768,
        n_layers: int = 6,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        use_directional_gate: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            BidirectionalMambaBlock(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                use_directional_gate=use_directional_gate,
                **kwargs,
            )
            for _ in range(n_layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        reentrancy_bias: Optional[torch.Tensor] = None,
        rel_delta_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, reentrancy_bias=reentrancy_bias, rel_delta_bias=rel_delta_bias)
            x = self.dropout(x)
        return self.norm(x)


# ===========================================================================
# Sub-Modules: Reentrancy Bias, Pooling, and Readout Heads
# ===========================================================================

class ReentrancyBiasModule(nn.Module):
    """Sparse reentrancy step-size bias projection module."""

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
        super().__init__()
        self.d_inner = d_inner
        self.use_hop_count = use_hop_count
        self.use_relation_labels = use_relation_labels

        input_dim = 1
        if use_relation_labels:
            self.relation_embed = nn.Embedding(num_relations, relation_embed_dim, padding_idx=0)
            input_dim += relation_embed_dim
        if use_hop_count:
            self.hop_embed = nn.Embedding(max_hops + 1, 16)
            input_dim += 16

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_inner),
        )

    def forward(
        self,
        num_alternates: torch.Tensor,
        relation_indices: Optional[torch.Tensor] = None,
        hop_counts: Optional[torch.Tensor] = None,
        reentrant_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        features = [num_alternates.float().unsqueeze(-1)]
        if self.use_relation_labels and relation_indices is not None:
            features.append(self.relation_embed(relation_indices))
        if self.use_hop_count and hop_counts is not None:
            features.append(self.hop_embed(hop_counts.clamp(min=0)))

        feat = torch.cat(features, dim=-1)
        bias = self.mlp(feat)

        if reentrant_mask is not None:
            bias = bias * reentrant_mask.unsqueeze(-1).float()
        return bias


class AttentionPooling(nn.Module):
    """Multi-head attention pooling over dual traversal representations."""

    def __init__(self, d_model: int, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.head_dim = d_model // n_heads

        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, rep_a: torch.Tensor, rep_b: torch.Tensor) -> torch.Tensor:
        B, N, D = rep_a.shape
        stacked = torch.stack([rep_a, rep_b], dim=2)  # (B, N, 2, D)

        query = self.query(stacked.mean(dim=2)).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        keys = self.key(stacked.view(B * N, 2, D)).view(B, N, 2, self.n_heads, self.head_dim).permute(0, 3, 1, 2, 4)
        values = self.value(stacked.view(B * N, 2, D)).view(B, N, 2, self.n_heads, self.head_dim).permute(0, 3, 1, 2, 4)

        scores = torch.matmul(query.unsqueeze(3), keys.transpose(-1, -2)) / math.sqrt(self.head_dim)
        weights = F.softmax(scores, dim=-1)

        pooled = torch.matmul(weights, values).squeeze(3).transpose(1, 2).contiguous().view(B, N, D)
        output = self.out_proj(pooled)
        return self.norm(output + stacked.mean(dim=2))


class MeanPooling(nn.Module):
    """Mean pooling over dual representations."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, rep_a: torch.Tensor, rep_b: torch.Tensor) -> torch.Tensor:
        return self.norm((rep_a + rep_b) / 2.0)


class MaxPooling(nn.Module):
    """Element-wise max pooling over dual representations."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, rep_a: torch.Tensor, rep_b: torch.Tensor) -> torch.Tensor:
        return self.norm(torch.max(rep_a, rep_b))


class CrossStreamGate(nn.Module):
    """Bilateral gated cross-fusion module between Order A and Order B node representations.

    At each layer l, node-space representations H_A and H_B are cross-fused:
        G = sigmoid(W_g [ H_A || H_B ] + b_g)
        tilde_H_A = LayerNorm(H_A + G * H_B)
        tilde_H_B = LayerNorm(H_B + (1 - G) * H_A)
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.gate_proj = nn.Linear(2 * d_model, d_model)
        self.norm_a = nn.LayerNorm(d_model)
        self.norm_b = nn.LayerNorm(d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.gate_proj.weight, gain=0.1)
        nn.init.zeros_(self.gate_proj.bias)

    def forward(
        self,
        h_a: torch.Tensor,
        h_b: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        fused = torch.cat([h_a, h_b], dim=-1)
        gate = torch.sigmoid(self.gate_proj(fused))
        tilde_h_a = self.norm_a(h_a + gate * h_b)
        tilde_h_b = self.norm_b(h_b + (1.0 - gate) * h_a)
        if padding_mask is not None:
            mask = padding_mask.unsqueeze(-1).float()
            tilde_h_a = tilde_h_a * mask
            tilde_h_b = tilde_h_b * mask
        return tilde_h_a, tilde_h_b


def build_pooling(method: str, d_model: int, n_heads: int = 4) -> nn.Module:
    """Factory function for cross-traversal pooling."""
    if method == "attention":
        return AttentionPooling(d_model, n_heads)
    elif method == "mean":
        return MeanPooling(d_model)
    elif method == "max":
        return MaxPooling(d_model)
    else:
        raise ValueError(f"Unknown pooling method: {method!r}")


class GraphClassificationHead(nn.Module):
    """Readout head for graph-level classification."""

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
        node_reps: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if padding_mask is not None:
            mask = padding_mask.unsqueeze(-1).float()
            pooled = (node_reps * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            pooled = node_reps.mean(dim=1)
        return self.classifier(self.pool(pooled))


class AttentionGraphReadout(nn.Module):
    """Learned attention readout for graph-level representation.

    Uses a learnable global query attending over all node representations,
    producing a single graph-level vector that weights nodes by importance.
    More expressive than mean pooling for classification tasks.
    """

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.global_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, num_heads=n_heads, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        node_reps: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = node_reps.shape[0]
        query = self.global_query.expand(B, -1, -1)  # (B, 1, D)
        # MultiheadAttention expects key_padding_mask True = ignore
        key_padding_mask = ~padding_mask if padding_mask is not None else None
        out, _ = self.attn(query, node_reps, node_reps, key_padding_mask=key_padding_mask)
        return self.norm(out.squeeze(1))  # (B, D)


class AttentionGraphClassificationHead(nn.Module):
    """Graph classification head with learned attention readout.

    Uses AttentionGraphReadout instead of mean pooling for graph-level
    representation before the classification MLP.
    """

    def __init__(self, d_model: int, num_classes: int, dropout: float = 0.1, n_heads: int = 4) -> None:
        super().__init__()
        self.readout = AttentionGraphReadout(d_model, n_heads=n_heads, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(
        self,
        node_reps: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        graph_rep = self.readout(node_reps, padding_mask=padding_mask)
        return self.classifier(graph_rep)


class RootAnchoredAttentionReadout(nn.Module):
    """Root-Anchored Hierarchical Attention Readout (RHR).

    Replaces context-free uniform pooling with two root-conditioned queries:
      1. Matrix Assertion Query (q_matrix): anchored at the AMR root predicate to retrieve
         the primary proposition and its core arguments.
      2. Scope & Modifier Query (q_scope): specialized for retrieving subordinate clauses,
         polar modifiers, concessions, and intensifiers.

    Synthesizes the matrix and scope representations via bilateral gating:
      g = sigmoid(W_g [ h_root || r_matrix || r_scope ] + b_g)
      z_fused = g * r_matrix + (1 - g) * r_scope
      z_graph = LayerNorm(W_out [ h_root || z_fused ])
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads

        # Projections to form matrix and scope queries from the contextualized root
        self.w_matrix = nn.Linear(d_model, d_model)
        self.w_scope = nn.Linear(d_model, d_model)
        self.global_query = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.norm_q_matrix = nn.LayerNorm(d_model)
        self.norm_q_scope = nn.LayerNorm(d_model)

        # Multi-head cross-attention over all graph nodes
        self.attn = nn.MultiheadAttention(d_model, num_heads=n_heads, batch_first=True, dropout=dropout)

        # Bilateral gating between matrix proposition and subordinate scope
        self.gate_proj = nn.Linear(3 * d_model, d_model)
        self.out_proj = nn.Linear(2 * d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.w_matrix.weight, gain=0.1)
        nn.init.zeros_(self.w_matrix.bias)
        nn.init.xavier_uniform_(self.w_scope.weight, gain=0.1)
        nn.init.zeros_(self.w_scope.bias)
        nn.init.xavier_uniform_(self.gate_proj.weight, gain=0.1)
        nn.init.constant_(self.gate_proj.bias, 0.5)
        nn.init.xavier_uniform_(self.out_proj.weight, gain=1.0)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        node_reps: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        root_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            node_reps: Contextualized node representations from backbone, shape (B, N, D).
            padding_mask: Bool tensor (B, N) indicating valid nodes (True = real, False = pad).
            root_indices: Optional integer tensor (B,) specifying the root node index per graph.
                          Defaults to index 0 (the canonical AMR root).

        Returns:
            graph_rep: Root-anchored graph representation, shape (B, D).
        """
        B, N, D = node_reps.shape

        if root_indices is not None:
            idx_exp = root_indices.view(B, 1, 1).expand(-1, 1, D)
            h_root = torch.gather(node_reps, 1, idx_exp).squeeze(1)
        else:
            h_root = node_reps[:, 0, :]  # (B, D)

        # Form matrix proposition and subordinate scope queries
        q_matrix = self.norm_q_matrix(self.w_matrix(h_root) + self.global_query.expand(B, -1))
        q_scope = self.norm_q_scope(self.w_scope(h_root))

        # Joint cross-attention: queries shape (B, 2, D)
        queries = torch.stack([q_matrix, q_scope], dim=1)

        key_padding_mask = ~padding_mask if padding_mask is not None else None
        attn_out, _ = self.attn(queries, node_reps, node_reps, key_padding_mask=key_padding_mask)

        r_matrix = attn_out[:, 0, :]  # (B, D)
        r_scope = attn_out[:, 1, :]   # (B, D)

        # Dynamic bilateral gating between matrix assertion and subordinate scope
        gate_input = torch.cat([h_root, r_matrix, r_scope], dim=-1)
        gate = torch.sigmoid(self.gate_proj(gate_input))

        fused = gate * r_matrix + (1.0 - gate) * r_scope
        fused = self.dropout(fused)

        # Synthesize with direct root assertion residual
        graph_rep = self.norm(self.out_proj(torch.cat([h_root, fused], dim=-1)))
        return graph_rep


class RootAnchoredClassificationHead(nn.Module):
    """Graph classification head with Root-Anchored Hierarchical Readout (RHR)."""

    def __init__(self, d_model: int, num_classes: int, dropout: float = 0.1, n_heads: int = 4) -> None:
        super().__init__()
        self.readout = RootAnchoredAttentionReadout(d_model, n_heads=n_heads, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(
        self,
        node_reps: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        root_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        graph_rep = self.readout(node_reps, padding_mask=padding_mask, root_indices=root_indices)
        return self.classifier(graph_rep)


class SiamesePairClassificationHead(nn.Module):
    """Siamese Graph Pair Classification Head with cross-graph interaction.

    Constructs interaction representation:
        u = [h1 || h2 || |h1 - h2| || h1 * h2] in R^(4 * d_model)
    followed by an MLP classifier.
    """

    def __init__(
        self,
        d_model: int,
        num_classes: int = 2,
        dropout: float = 0.1,
        graph_readout: str = "root_anchored",
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        if graph_readout in ("root_anchored", "hierarchical", "rhr"):
            self.readout = RootAnchoredAttentionReadout(d_model, n_heads=n_heads, dropout=dropout)
        elif graph_readout == "attention":
            self.readout = AttentionGraphReadout(d_model, dropout=dropout)
        else:
            self.readout = None

        self.classifier = nn.Sequential(
            nn.Linear(4 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def _pool(self, node_reps: torch.Tensor, padding_mask: Optional[torch.Tensor] = None, root_indices: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.readout is not None:
            return self.readout(node_reps, padding_mask=padding_mask, root_indices=root_indices)
        if padding_mask is not None:
            mask = padding_mask.unsqueeze(-1).float()
            return (node_reps * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return node_reps.mean(dim=1)

    def forward(
        self,
        node_reps_1: torch.Tensor,
        node_reps_2: torch.Tensor,
        padding_mask_1: Optional[torch.Tensor] = None,
        padding_mask_2: Optional[torch.Tensor] = None,
        root_indices_1: Optional[torch.Tensor] = None,
        root_indices_2: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h1 = self._pool(node_reps_1, padding_mask=padding_mask_1, root_indices=root_indices_1)
        h2 = self._pool(node_reps_2, padding_mask=padding_mask_2, root_indices=root_indices_2)
        u = torch.cat([h1, h2, torch.abs(h1 - h2), h1 * h2], dim=-1)
        return self.classifier(u)


class SiamesePairRegressionHead(nn.Module):
    """Siamese Graph Pair Regression Head for continuous similarity (STS-B)."""

    def __init__(
        self,
        d_model: int,
        dropout: float = 0.1,
        graph_readout: str = "root_anchored",
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        if graph_readout in ("root_anchored", "hierarchical", "rhr"):
            self.readout = RootAnchoredAttentionReadout(d_model, n_heads=n_heads, dropout=dropout)
        elif graph_readout == "attention":
            self.readout = AttentionGraphReadout(d_model, dropout=dropout)
        else:
            self.readout = None

        self.regressor = nn.Sequential(
            nn.Linear(4 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def _pool(self, node_reps: torch.Tensor, padding_mask: Optional[torch.Tensor] = None, root_indices: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.readout is not None:
            return self.readout(node_reps, padding_mask=padding_mask, root_indices=root_indices)
        if padding_mask is not None:
            mask = padding_mask.unsqueeze(-1).float()
            return (node_reps * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return node_reps.mean(dim=1)

    def forward(
        self,
        node_reps_1: torch.Tensor,
        node_reps_2: torch.Tensor,
        padding_mask_1: Optional[torch.Tensor] = None,
        padding_mask_2: Optional[torch.Tensor] = None,
        root_indices_1: Optional[torch.Tensor] = None,
        root_indices_2: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h1 = self._pool(node_reps_1, padding_mask=padding_mask_1, root_indices=root_indices_1)
        h2 = self._pool(node_reps_2, padding_mask=padding_mask_2, root_indices=root_indices_2)
        u = torch.cat([h1, h2, torch.abs(h1 - h2), h1 * h2], dim=-1)
        # Scaled sigmoid to span [0, 5]
        return 5.0 * torch.sigmoid(self.regressor(u).squeeze(-1))


class NodeClassificationHead(nn.Module):
    """Readout head for node-level classification."""

    def __init__(self, d_model: int, num_classes: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, node_reps: torch.Tensor) -> torch.Tensor:
        return self.head(node_reps)


class DenoisingHead(nn.Module):
    """Readout head for masked concept denoising pretraining."""

    def __init__(self, d_model: int, vocab_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, vocab_size),
        )

    def forward(self, node_reps: torch.Tensor) -> torch.Tensor:
        return self.head(node_reps)


# ===========================================================================
# Embeddings & Unified RGSSM Backbone
# ===========================================================================

class RelationalSequenceComposer(nn.Module):
    """Composes node concept features with edge relation labels, hierarchy tree depth,
    and traversal sequence step positions into the input state vector u_t.

    u_t = LayerNorm(W_in [ e_concept(v_t) || e_rel(r_t) || e_depth(d_t) ] + P_t)
    """

    def __init__(
        self,
        d_model: int = 768,
        num_relations: int = 128,
        max_depth: int = 64,
        max_seq_len: int = 512,
        d_rel: Optional[int] = None,
        d_depth: Optional[int] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_rel = d_rel if d_rel is not None else min(64, max(16, d_model // 4))
        self.d_depth = d_depth if d_depth is not None else min(32, max(8, d_model // 8))

        self.relation_embed = nn.Embedding(num_relations, self.d_rel, padding_idx=0)
        self.depth_embed = nn.Embedding(max_depth + 1, self.d_depth)
        self.step_pos_embed = nn.Embedding(max_seq_len, d_model)

        self.proj = nn.Linear(d_model + self.d_rel + self.d_depth, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        concept_seq: torch.Tensor,
        relation_ids: Optional[torch.Tensor] = None,
        depths: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, D = concept_seq.shape
        device = concept_seq.device

        if relation_ids is None:
            relation_ids = torch.zeros(B, L, dtype=torch.long, device=device)
        else:
            relation_ids = relation_ids.clamp(0, self.relation_embed.num_embeddings - 1)

        if depths is None:
            depths = torch.zeros(B, L, dtype=torch.long, device=device)
        else:
            depths = depths.clamp(0, self.depth_embed.num_embeddings - 1)

        if positions is None:
            positions = torch.arange(L, dtype=torch.long, device=device).unsqueeze(0).expand(B, -1)
        else:
            positions = positions.clamp(0, self.step_pos_embed.num_embeddings - 1)

        rel_emb = self.relation_embed(relation_ids)
        depth_emb = self.depth_embed(depths)
        pos_emb = self.step_pos_embed(positions)

        fused = torch.cat([concept_seq, rel_emb, depth_emb], dim=-1)
        out = self.proj(fused) + pos_emb
        return self.dropout(self.norm(out))


class NodeEmbedding(nn.Module):
    """Embeds concept token IDs, character n-grams, and PropBank sense suffixes.

    e_concept(C) = W_e [ E_concept(v) || (1 / |N|) sum_g E_ngram(hash(g)) ] + E_sense(s)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_nodes: int = 512,
        num_ngram_buckets: int = 20000,
        d_ngram: Optional[int] = None,
        max_senses: int = 128,
        use_morphemes: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.use_morphemes = use_morphemes
        self.num_ngram_buckets = num_ngram_buckets
        self.d_ngram = d_ngram if d_ngram is not None else min(64, max(16, d_model // 4))

        self.concept_embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_embed = nn.Embedding(max_nodes, d_model)

        if self.use_morphemes:
            self.ngram_embed = nn.Embedding(num_ngram_buckets, self.d_ngram, padding_idx=0)
            self.ngram_norm = nn.LayerNorm(self.d_ngram)
            self.sense_embed = nn.Embedding(max_senses, d_model, padding_idx=0)
            self.morpheme_proj = nn.Linear(d_model + self.d_ngram, d_model)
        else:
            self.ngram_embed = None
            self.ngram_norm = None
            self.sense_embed = None
            self.morpheme_proj = None

        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        concept_ids: torch.Tensor,
        concept_ngram_ids: Optional[torch.Tensor] = None,
        concept_ngram_lens: Optional[torch.Tensor] = None,
        concept_sense_ids: Optional[torch.Tensor] = None,
        add_pos: bool = True,
    ) -> torch.Tensor:
        B, N = concept_ids.shape
        emb = self.concept_embed(concept_ids)

        if self.use_morphemes and concept_ngram_ids is not None and self.ngram_embed is not None:
            # concept_ngram_ids: (B, N, K)
            ng_embs = self.ngram_embed(concept_ngram_ids)  # (B, N, K, d_ngram)
            ng_mask = (concept_ngram_ids != 0).unsqueeze(-1).float()
            ng_sum = (ng_embs * ng_mask).sum(dim=2)  # (B, N, d_ngram)
            if concept_ngram_lens is not None:
                denom = concept_ngram_lens.unsqueeze(-1).clamp(min=1).float()
            else:
                denom = ng_mask.sum(dim=2).clamp(min=1.0)
            ng_mean = ng_sum / denom
            if self.ngram_norm is not None:
                ng_mean = self.ngram_norm(ng_mean)

            fused = torch.cat([emb, ng_mean], dim=-1)
            emb = self.morpheme_proj(fused)

            if concept_sense_ids is not None and self.sense_embed is not None:
                sense_ids = concept_sense_ids.clamp(0, self.sense_embed.num_embeddings - 1)
                emb = emb + self.sense_embed(sense_ids)

        if add_pos:
            positions = torch.arange(N, device=concept_ids.device).unsqueeze(0).expand(B, -1)
            emb = emb + self.pos_embed(positions)

        return self.norm(emb)


class RGSSMBackbone(nn.Module):
    """Unified RGSSM Backbone supporting Stages A, B, and C."""

    def __init__(
        self,
        d_model: int = 768,
        n_layers: int = 6,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        vocab_size: int = 10000,
        max_nodes: int = 512,
        max_depth: int = 64,
        max_seq_len: int = 512,
        stage: str = "A",
        pooling_method: str = "attention",
        pooling_heads: int = 4,
        num_relations: int = 128,
        bias_hidden: int = 64,
        use_relational_composer: bool = True,
        use_morphemes: bool = True,
        num_ngram_buckets: int = 20000,
        d_ngram: Optional[int] = None,
        max_senses: int = 128,
        use_co_scanning: bool = True,
        use_relational_highway: bool = True,
        use_edge_ssm: bool = True,
        use_directional_gate: bool = True,
        use_polarity_reflection: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.stage = stage.upper()
        assert self.stage in ("A", "B", "C"), f"Stage must be 'A', 'B', or 'C', got {stage!r}"
        self.use_relational_composer = use_relational_composer
        self.use_morphemes = use_morphemes
        self.use_co_scanning = use_co_scanning
        self.use_relational_highway = use_relational_highway and self.use_relational_composer
        self.use_edge_ssm = use_edge_ssm and self.use_relational_composer
        self.use_directional_gate = use_directional_gate
        self.use_polarity_reflection = use_polarity_reflection
        self.polarity_reflector = HouseholderPolarityReflection(d_model) if use_polarity_reflection else None

        self.embedding = NodeEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            max_nodes=max_nodes,
            num_ngram_buckets=num_ngram_buckets,
            d_ngram=d_ngram,
            max_senses=max_senses,
            use_morphemes=use_morphemes,
        )
        if self.use_relational_composer:
            self.composer = RelationalSequenceComposer(
                d_model=d_model,
                num_relations=num_relations,
                max_depth=max_depth,
                max_seq_len=max_seq_len,
                dropout=dropout,
            )
        else:
            self.composer = None

        self.mamba_a = StackedBidirectionalMamba(
            d_model=d_model,
            n_layers=n_layers,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dropout=dropout,
            use_directional_gate=use_directional_gate,
        )

        if self.stage in ("B", "C"):
            self.mamba_b = StackedBidirectionalMamba(
                d_model=d_model,
                n_layers=n_layers,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                dropout=dropout,
                use_directional_gate=use_directional_gate,
            )
            self.pooling = build_pooling(pooling_method, d_model, pooling_heads)
            if self.use_co_scanning:
                self.cross_gates = nn.ModuleList([
                    CrossStreamGate(d_model=d_model)
                    for _ in range(n_layers)
                ])
            else:
                self.cross_gates = None
        else:
            self.cross_gates = None

        if self.stage == "C":
            d_inner = int(expand * d_model)
            self.bias_module = ReentrancyBiasModule(
                d_inner=d_inner,
                d_hidden=bias_hidden,
                num_relations=num_relations,
            )

        # RS-SSM: Relational Highway & Edge-SSM modules
        d_inner = int(expand * d_model)
        d_rel = self.composer.d_rel if self.composer is not None else min(64, max(16, d_model // 4))

        if self.use_relational_highway and n_layers > 1:
            self.rel_highway_a = nn.ModuleList([
                nn.Linear(d_rel, d_model) for _ in range(n_layers - 1)
            ])
            for lin in self.rel_highway_a:
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

            if self.stage in ("B", "C"):
                self.rel_highway_b = nn.ModuleList([
                    nn.Linear(d_rel, d_model) for _ in range(n_layers - 1)
                ])
                for lin in self.rel_highway_b:
                    nn.init.zeros_(lin.weight)
                    nn.init.zeros_(lin.bias)
            else:
                self.rel_highway_b = None
        else:
            self.rel_highway_a = None
            self.rel_highway_b = None

        if self.use_edge_ssm:
            self.rel_delta_proj_a = nn.Linear(d_rel, d_inner)
            nn.init.zeros_(self.rel_delta_proj_a.weight)
            nn.init.zeros_(self.rel_delta_proj_a.bias)

            if self.stage in ("B", "C"):
                self.rel_delta_proj_b = nn.Linear(d_rel, d_inner)
                nn.init.zeros_(self.rel_delta_proj_b.weight)
                nn.init.zeros_(self.rel_delta_proj_b.bias)
            else:
                self.rel_delta_proj_b = None
        else:
            self.rel_delta_proj_a = None
            self.rel_delta_proj_b = None

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _gather_sequence(self, node_emb: torch.Tensor, traversal_indices: torch.Tensor) -> torch.Tensor:
        B, N, D = node_emb.shape
        L = traversal_indices.shape[1]
        idx_exp = traversal_indices.unsqueeze(-1).expand(-1, -1, D)
        return torch.gather(node_emb, 1, idx_exp)

    @staticmethod
    def _scatter_sequence(
        seq_reps: torch.Tensor,
        traversal_indices: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        B, L, D = seq_reps.shape
        out = torch.zeros(B, num_nodes, D, device=seq_reps.device, dtype=seq_reps.dtype)
        idx_exp = traversal_indices.unsqueeze(-1).expand(-1, -1, D)
        out.scatter_add_(1, idx_exp, seq_reps)

        counts = torch.zeros(B, num_nodes, 1, device=seq_reps.device, dtype=seq_reps.dtype)
        ones = torch.ones(B, L, 1, device=seq_reps.device, dtype=seq_reps.dtype)
        counts.scatter_add_(1, traversal_indices.unsqueeze(-1), ones)
        return out / counts.clamp(min=1.0)

    def forward(
        self,
        concept_ids: torch.Tensor,
        order_a_indices: torch.Tensor,
        order_b_indices: Optional[torch.Tensor] = None,
        order_a_relation_ids: Optional[torch.Tensor] = None,
        order_b_relation_ids: Optional[torch.Tensor] = None,
        order_a_depths: Optional[torch.Tensor] = None,
        order_b_depths: Optional[torch.Tensor] = None,
        order_a_positions: Optional[torch.Tensor] = None,
        order_b_positions: Optional[torch.Tensor] = None,
        concept_sense_ids: Optional[torch.Tensor] = None,
        concept_ngram_ids: Optional[torch.Tensor] = None,
        concept_ngram_lens: Optional[torch.Tensor] = None,
        reentrant_mask: Optional[torch.Tensor] = None,
        bias_num_alternates: Optional[torch.Tensor] = None,
        bias_relation_indices: Optional[torch.Tensor] = None,
        bias_hop_counts: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        polarity_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if polarity_mask is None:
            polarity_mask = kwargs.get("polarity_mask")
        B, N = concept_ids.shape
        add_pos = not self.use_relational_composer
        node_emb = self.embedding(
            concept_ids=concept_ids,
            concept_ngram_ids=concept_ngram_ids,
            concept_ngram_lens=concept_ngram_lens,
            concept_sense_ids=concept_sense_ids,
            add_pos=add_pos,
        )

        # Precompute relation embeddings for Relational Highway & Edge-SSM
        rel_emb_a = None
        delta_bias_a = None
        if self.composer is not None and order_a_relation_ids is not None:
            rel_ids_a = order_a_relation_ids.clamp(0, self.composer.relation_embed.num_embeddings - 1)
            rel_emb_a = self.composer.relation_embed(rel_ids_a)
            if self.use_edge_ssm and self.rel_delta_proj_a is not None:
                delta_bias_a = self.rel_delta_proj_a(rel_emb_a)

        rel_emb_b = None
        delta_bias_b = None
        if self.composer is not None and order_b_relation_ids is not None:
            rel_ids_b = order_b_relation_ids.clamp(0, self.composer.relation_embed.num_embeddings - 1)
            rel_emb_b = self.composer.relation_embed(rel_ids_b)
            if self.use_edge_ssm and self.rel_delta_proj_b is not None:
                delta_bias_b = self.rel_delta_proj_b(rel_emb_b)

        run_co_scanning = (
            self.use_co_scanning
            and self.cross_gates is not None
            and self.stage in ("B", "C")
            and order_b_indices is not None
        )

        if run_co_scanning:
            # Order A initial sequence
            seq_a = self._gather_sequence(node_emb, order_a_indices)
            if self.composer is not None:
                seq_a = self.composer(
                    seq_a,
                    relation_ids=order_a_relation_ids,
                    depths=order_a_depths,
                    positions=order_a_positions,
                )

            # Order B initial sequence
            seq_b = self._gather_sequence(node_emb, order_b_indices)
            if self.composer is not None:
                seq_b = self.composer(
                    seq_b,
                    relation_ids=order_b_relation_ids,
                    depths=order_b_depths,
                    positions=order_b_positions,
                )

            reentrancy_bias = None
            if self.stage == "C" and bias_num_alternates is not None:
                node_bias = self.bias_module(
                    num_alternates=bias_num_alternates,
                    relation_indices=bias_relation_indices,
                    hop_counts=bias_hop_counts,
                    reentrant_mask=reentrant_mask,
                )
                reentrancy_bias = self._gather_sequence(node_bias, order_b_indices)

            n_layers = len(self.mamba_a.layers)
            tilde_node_a = None
            tilde_node_b = None

            for l in range(n_layers):
                # Run layer l of stream A with Edge-SSM delta modulation
                h_a = self.mamba_a.layers[l](seq_a, rel_delta_bias=delta_bias_a)
                h_a = self.mamba_a.dropout(h_a)

                # Run layer l of stream B with Edge-SSM delta modulation and reentrancy bias
                h_b = self.mamba_b.layers[l](
                    seq_b, reentrancy_bias=reentrancy_bias, rel_delta_bias=delta_bias_b
                )
                h_b = self.mamba_b.dropout(h_b)

                # Project sequence representations to canonical node space
                node_h_a = self._scatter_sequence(h_a, order_a_indices, N)
                node_h_b = self._scatter_sequence(h_b, order_b_indices, N)

                # Gated bilateral fusion in node space
                tilde_node_a, tilde_node_b = self.cross_gates[l](
                    node_h_a, node_h_b, padding_mask=padding_mask
                )

                # Regather to sequence representations for next layer with Relational Highway
                if l < n_layers - 1:
                    seq_a = self._gather_sequence(tilde_node_a, order_a_indices)
                    if self.use_relational_highway and self.rel_highway_a is not None and rel_emb_a is not None:
                        seq_a = seq_a + self.rel_highway_a[l](rel_emb_a)

                    seq_b = self._gather_sequence(tilde_node_b, order_b_indices)
                    if self.use_relational_highway and self.rel_highway_b is not None and rel_emb_b is not None:
                        seq_b = seq_b + self.rel_highway_b[l](rel_emb_b)

            # Apply final normalization and cross-traversal pooling
            node_reps_a = self.mamba_a.norm(tilde_node_a)
            node_reps_b = self.mamba_b.norm(tilde_node_b)
            node_reps = self.pooling(node_reps_a, node_reps_b)
            if self.use_polarity_reflection and self.polarity_reflector is not None and polarity_mask is not None:
                node_reps = self.polarity_reflector(node_reps, mask=polarity_mask)
            return node_reps

        # Fallback / Single-stream or Non-co-scanning path
        # Order A scan
        seq_a = self._gather_sequence(node_emb, order_a_indices)
        if self.composer is not None:
            seq_a = self.composer(
                seq_a,
                relation_ids=order_a_relation_ids,
                depths=order_a_depths,
                positions=order_a_positions,
            )
        reps_a = self.mamba_a(seq_a, rel_delta_bias=delta_bias_a)
        node_reps_a = self._scatter_sequence(reps_a, order_a_indices, N)

        if self.stage == "A" or order_b_indices is None:
            if self.use_polarity_reflection and self.polarity_reflector is not None and polarity_mask is not None:
                node_reps_a = self.polarity_reflector(node_reps_a, mask=polarity_mask)
            return node_reps_a

        # Order B scan
        seq_b = self._gather_sequence(node_emb, order_b_indices)
        if self.composer is not None:
            seq_b = self.composer(
                seq_b,
                relation_ids=order_b_relation_ids,
                depths=order_b_depths,
                positions=order_b_positions,
            )
        reentrancy_bias = None
        if self.stage == "C" and bias_num_alternates is not None:
            node_bias = self.bias_module(
                num_alternates=bias_num_alternates,
                relation_indices=bias_relation_indices,
                hop_counts=bias_hop_counts,
                reentrant_mask=reentrant_mask,
            )
            reentrancy_bias = self._gather_sequence(node_bias, order_b_indices)

        reps_b = self.mamba_b(
            seq_b, reentrancy_bias=reentrancy_bias, rel_delta_bias=delta_bias_b
        )
        node_reps_b = self._scatter_sequence(reps_b, order_b_indices, N)

        # Cross-traversal pooling
        node_reps = self.pooling(node_reps_a, node_reps_b)
        if self.use_polarity_reflection and self.polarity_reflector is not None and polarity_mask is not None:
            node_reps = self.polarity_reflector(node_reps, mask=polarity_mask)
        return node_reps


class RGSSM(nn.Module):
    """Complete RGSSM model combining backbone and task readout head."""

    def __init__(self, backbone: RGSSMBackbone, task_head: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.task_head = task_head

    def forward(self, **kwargs: Any) -> torch.Tensor:
        if "premise" in kwargs and "hypothesis" in kwargs:
            p = kwargs["premise"]
            h = kwargs["hypothesis"]
            reps_1 = self.backbone(**p)
            reps_2 = self.backbone(**h)
            return self.task_head(
                node_reps_1=reps_1,
                node_reps_2=reps_2,
                padding_mask_1=p.get("padding_mask"),
                padding_mask_2=h.get("padding_mask"),
                root_indices_1=p.get("root_indices"),
                root_indices_2=h.get("root_indices"),
            )

        padding_mask = kwargs.get("padding_mask")
        root_indices = kwargs.get("root_indices")
        node_reps = self.backbone(**kwargs)

        if hasattr(self.task_head, "forward"):
            try:
                return self.task_head(node_reps, padding_mask=padding_mask, root_indices=root_indices)
            except TypeError:
                try:
                    return self.task_head(node_reps, padding_mask=padding_mask)
                except TypeError:
                    return self.task_head(node_reps)
        return self.task_head(node_reps)


def build_rgssm(
    stage: str = "A",
    task: str = "denoising",
    vocab_size: int = 10000,
    d_model: int = 768,
    n_layers: int = 6,
    d_state: int = 16,
    d_conv: int = 4,
    expand: int = 2,
    dropout: float = 0.1,
    pooling_method: str = "attention",
    num_relations: int = 128,
    num_classes: int = 10,
    graph_readout: str = "mean",
    use_relational_composer: bool = True,
    use_morphemes: bool = True,
    num_ngram_buckets: int = 20000,
    d_ngram: Optional[int] = None,
    max_senses: int = 128,
    use_co_scanning: bool = True,
    use_relational_highway: bool = True,
    use_edge_ssm: bool = True,
    use_directional_gate: bool = True,
    use_polarity_reflection: bool = True,
    **kwargs: Any,
) -> RGSSM:
    """Factory function for building complete RGSSM models.

    Args:
        graph_readout: 'mean' for standard mean pooling, 'attention' for learned
                       attention readout, 'root_anchored' (or 'hierarchical') for
                       Root-Anchored Hierarchical Readout (only affects graph_classification task).
        use_relational_composer: Whether to compose relation, depth, and sequence position embeddings.
        use_morphemes: Whether to use subword morpheme tokenization for zero-OOV.
        use_co_scanning: Whether to use layer-by-layer cross-stream co-scanning.
        use_relational_highway: Whether to re-inject edge relations at every intermediate layer.
        use_edge_ssm: Whether to modulate Mamba discretization step-size Delta based on edge relations.
        use_directional_gate: Whether to dynamically gate forward/backward directional scans.
        use_polarity_reflection: Whether to reflect negated concept nodes via Householder involution.
    """
    backbone = RGSSMBackbone(
        d_model=d_model,
        n_layers=n_layers,
        d_state=d_state,
        d_conv=d_conv,
        expand=expand,
        dropout=dropout,
        vocab_size=vocab_size,
        stage=stage,
        pooling_method=pooling_method,
        num_relations=num_relations,
        use_relational_composer=use_relational_composer,
        use_morphemes=use_morphemes,
        num_ngram_buckets=num_ngram_buckets,
        d_ngram=d_ngram,
        max_senses=max_senses,
        use_co_scanning=use_co_scanning,
        use_relational_highway=use_relational_highway,
        use_edge_ssm=use_edge_ssm,
        use_directional_gate=use_directional_gate,
        use_polarity_reflection=use_polarity_reflection,
        **kwargs,
    )

    if task == "denoising":
        head = DenoisingHead(d_model, vocab_size, dropout=dropout)
    elif task == "graph_classification":
        if graph_readout in ("root_anchored", "hierarchical", "rhr"):
            head = RootAnchoredClassificationHead(d_model, num_classes, dropout=dropout)
        elif graph_readout == "attention":
            head = AttentionGraphClassificationHead(d_model, num_classes, dropout=dropout)
        else:
            head = GraphClassificationHead(d_model, num_classes, dropout=dropout)
    elif task in ("pair_classification", "sentence_pair_classification"):
        head = SiamesePairClassificationHead(
            d_model=d_model,
            num_classes=num_classes,
            dropout=dropout,
            graph_readout=graph_readout,
        )
    elif task in ("pair_regression", "sentence_pair_regression"):
        head = SiamesePairRegressionHead(
            d_model=d_model,
            dropout=dropout,
            graph_readout=graph_readout,
        )
    elif task == "node_classification":
        head = NodeClassificationHead(d_model, num_classes, dropout=dropout)
    else:
        raise ValueError(f"Unknown task: {task!r}")

    return RGSSM(backbone, head)
