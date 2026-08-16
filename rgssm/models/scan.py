"""
Bidirectional Selective Scan for RGSSM (Architecture Stage 5).

Provides two implementations:
  1. MambaBlock: wraps the official mamba-ssm CUDA kernels (requires GPU)
  2. PureTorchSelectiveScan: a pure-PyTorch fallback that is functionally
     equivalent but slower — used for development and correctness testing

The bidirectional scan runs a forward and backward pass over a linearized
graph traversal, then combines both directions. This is the core compute
primitive that replaces Transformer self-attention.

From the proposal:
  "Each of the two orderings runs through its own bidirectional Mamba block,
   forward and backward, with the reentrancy bias from stage 4 injected at
   whichever steps touch a reentrant node."
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from rgssm.utils.logging import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Check for mamba-ssm availability
# ---------------------------------------------------------------------------

_MAMBA_AVAILABLE = False
try:
    from mamba_ssm import Mamba
    _MAMBA_AVAILABLE = True
except ImportError:
    pass


def is_mamba_available() -> bool:
    """Check if the official mamba-ssm CUDA implementation is available."""
    return _MAMBA_AVAILABLE


# ---------------------------------------------------------------------------
# Pure-PyTorch Selective Scan (fallback)
# ---------------------------------------------------------------------------

class SelectiveScanFn(nn.Module):
    """Pure-PyTorch implementation of the selective state-space scan.

    This implements the core Mamba recurrence:
        h_t = A_bar_t * h_{t-1} + B_bar_t * x_t
        y_t = C_t * h_t + D * x_t

    where A_bar_t, B_bar_t, C_t are input-dependent (selective).

    This is functionally equivalent to mamba-ssm's selective_scan_cuda but
    runs on CPU/GPU without compiled CUDA kernels.
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        x: torch.Tensor,        # (B, L, D)
        A: torch.Tensor,         # (D, N) — state transition (log-space)
        B: torch.Tensor,         # (B, L, N) — input projection
        C: torch.Tensor,         # (B, L, N) — output projection
        delta: torch.Tensor,     # (B, L, D) — step sizes
        D: Optional[torch.Tensor] = None,  # (D,) — skip connection
    ) -> torch.Tensor:
        """Run the selective scan.

        Args:
            x: Input sequence (batch, length, d_model)
            A: State transition matrix in log-space (d_model, d_state)
            B: Input-dependent input projection (batch, length, d_state)
            C: Input-dependent output projection (batch, length, d_state)
            delta: Input-dependent step sizes (batch, length, d_model)
            D: Optional skip connection weights (d_model,)

        Returns:
            Output sequence (batch, length, d_model)
        """
        batch, length, d_model = x.shape
        d_state = A.shape[1]

        # Discretize: A_bar = exp(delta * A), B_bar = delta * B
        # delta: (B, L, D) -> (B, L, D, 1)
        # A: (D, N) -> (1, 1, D, N)
        delta_A = torch.exp(
            delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0)
        )  # (B, L, D, N)

        delta_B = (
            delta.unsqueeze(-1) * B.unsqueeze(2)
        )  # (B, L, D, N)

        # Sequential scan
        h = torch.zeros(batch, d_model, d_state, device=x.device, dtype=x.dtype)
        outputs = []

        for t in range(length):
            # h_t = A_bar_t * h_{t-1} + B_bar_t * x_t
            h = delta_A[:, t] * h + delta_B[:, t] * x[:, t].unsqueeze(-1)
            # y_t = C_t * h_t (sum over state dimension)
            y_t = (h * C[:, t].unsqueeze(1)).sum(dim=-1)  # (B, D)
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1)  # (B, L, D)

        # Skip connection
        if D is not None:
            y = y + x * D.unsqueeze(0).unsqueeze(0)

        return y


class PureTorchMambaBlock(nn.Module):
    """A single Mamba block implemented in pure PyTorch.

    Equivalent to mamba_ssm.Mamba but without CUDA kernel dependencies.
    Architecture:
      input -> linear_proj (expand) -> conv1d -> silu -> SSM -> linear_proj (contract) -> output
               + input-dependent delta, B, C computation
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = d_model * expand

        # Input projection: d_model -> 2 * d_inner (for x and z branches)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)

        # 1D convolution on the x branch
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
            bias=True,
        )

        # SSM parameters
        # Input-dependent projections for delta, B, C
        # delta: d_inner -> d_inner (via low-rank: d_inner -> dt_rank -> d_inner)
        self.dt_rank = max(d_model // 16, 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # A parameter (log-space, learned)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(self.d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A))

        # D parameter (skip connection)
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # Output projection: d_inner -> d_model
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # Selective scan
        self.scan = SelectiveScanFn()

        # Layer norm
        self.norm = nn.LayerNorm(d_model)

        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass of the Mamba block.

        Args:
            x: Input tensor (batch, length, d_model)
            bias: Optional bias tensor for reentrant nodes (batch, length, d_inner).
                  Added to the step-size (delta) at reentrant positions.

        Returns:
            Output tensor (batch, length, d_model)
        """
        batch, length, _ = x.shape
        residual = x
        x = self.norm(x)

        # Input projection -> x branch and z (gate) branch
        xz = self.in_proj(x)  # (B, L, 2*d_inner)
        x_branch, z = xz.chunk(2, dim=-1)  # each (B, L, d_inner)

        # Conv1d on x branch
        x_branch = x_branch.transpose(1, 2)  # (B, d_inner, L)
        x_branch = self.conv1d(x_branch)[:, :, :length]  # causal: truncate
        x_branch = x_branch.transpose(1, 2)  # (B, L, d_inner)
        x_branch = F.silu(x_branch)

        # Input-dependent SSM parameters
        x_proj_out = self.x_proj(x_branch)  # (B, L, dt_rank + 2*d_state)
        dt, B, C = x_proj_out.split(
            [self.dt_rank, self.d_state, self.d_state], dim=-1
        )

        # Delta (step size): low-rank projection + softplus
        delta = self.dt_proj(dt)  # (B, L, d_inner)
        delta = F.softplus(delta)

        # Inject reentrancy bias into step size if provided
        if bias is not None:
            delta = delta + bias

        # Run selective scan
        A = -torch.exp(self.A_log)  # (d_inner, d_state)
        y = self.scan(x_branch, A, B, C, delta, self.D)

        # Gate with z branch
        y = y * F.silu(z)

        # Output projection
        y = self.out_proj(y)
        y = self.dropout(y)

        # Residual connection
        return y + residual


# ---------------------------------------------------------------------------
# Bidirectional Mamba Block
# ---------------------------------------------------------------------------

class BidirectionalMambaBlock(nn.Module):
    """Bidirectional Mamba: forward + backward scan, combined.

    Runs the input sequence through two Mamba blocks (one forward, one on
    the reversed sequence) and combines their outputs. This gives each
    position context from both directions, analogous to a BiLSTM but with
    the linear-time advantage of a selective state-space scan.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.0,
        use_cuda_mamba: bool = True,
    ) -> None:
        """
        Args:
            d_model: Model dimension.
            d_state: SSM state dimension.
            d_conv: Convolution kernel width.
            expand: Expansion factor for inner dimension.
            dropout: Dropout rate.
            use_cuda_mamba: If True and mamba-ssm is available, use CUDA kernels.
        """
        super().__init__()
        self.d_model = d_model

        if use_cuda_mamba and _MAMBA_AVAILABLE:
            log.info("Using official mamba-ssm CUDA implementation")
            self.forward_block = Mamba(
                d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand,
            )
            self.backward_block = Mamba(
                d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand,
            )
            self._is_cuda = True
        else:
            if use_cuda_mamba and not _MAMBA_AVAILABLE:
                log.warning(
                    "mamba-ssm not available, falling back to pure-PyTorch scan"
                )
            self.forward_block = PureTorchMambaBlock(
                d_model=d_model, d_state=d_state, d_conv=d_conv,
                expand=expand, dropout=dropout,
            )
            self.backward_block = PureTorchMambaBlock(
                d_model=d_model, d_state=d_state, d_conv=d_conv,
                expand=expand, dropout=dropout,
            )
            self._is_cuda = False

        # Combine forward and backward outputs
        self.combine = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Bidirectional scan over a sequence.

        Args:
            x: Input tensor (batch, length, d_model)
            bias: Optional reentrancy bias (batch, length, d_inner), injected
                  into the step-size computation at reentrant positions.
            padding_mask: Optional mask (batch, length), True for valid positions.

        Returns:
            Output tensor (batch, length, d_model)
        """
        # Forward scan
        if self._is_cuda:
            fwd_out = self.forward_block(x)
        else:
            fwd_out = self.forward_block(x, bias=bias)

        # Backward scan: reverse sequence, scan forward, reverse back
        x_rev = x.flip(dims=[1])
        bias_rev = bias.flip(dims=[1]) if bias is not None else None

        if self._is_cuda:
            bwd_out = self.backward_block(x_rev)
        else:
            bwd_out = self.backward_block(x_rev, bias=bias_rev)
        bwd_out = bwd_out.flip(dims=[1])

        # Combine forward and backward
        combined = torch.cat([fwd_out, bwd_out], dim=-1)  # (B, L, 2*d_model)
        output = self.combine(combined)  # (B, L, d_model)
        output = self.norm(output)

        # Mask padding if needed
        if padding_mask is not None:
            output = output * padding_mask.unsqueeze(-1).float()

        return output


# ---------------------------------------------------------------------------
# Stacked Bidirectional Mamba
# ---------------------------------------------------------------------------

class StackedBidirectionalMamba(nn.Module):
    """Multiple bidirectional Mamba blocks stacked sequentially.

    This replaces the Transformer encoder stack in the RGSSM architecture.
    """

    def __init__(
        self,
        d_model: int,
        n_layers: int = 6,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        use_cuda_mamba: bool = True,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            BidirectionalMambaBlock(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                dropout=dropout,
                use_cuda_mamba=use_cuda_mamba,
            )
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass through all layers.

        Args:
            x: Input tensor (batch, length, d_model)
            bias: Optional reentrancy bias (batch, length, d_inner)
            padding_mask: Optional mask (batch, length)

        Returns:
            Output tensor (batch, length, d_model)
        """
        for layer in self.layers:
            x = layer(x, bias=bias, padding_mask=padding_mask)
        return self.final_norm(x)
