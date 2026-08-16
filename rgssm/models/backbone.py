"""
RGSSM Backbone — the full architecture tying together all stages.

Implements three ablation stages as specified in the evaluation plan:
  - Stage A: Single-order bidirectional scan, no second ordering, no bias
  - Stage B: Dual-order scan with cross-traversal pooling, no bias
  - Stage C: Dual-order scan + pooling + sparse reentrancy bias

From the proposal:
  "Stage A isolates the backbone swap alone... Stage B adds the second ordering
   and pooling step with the bias term still absent... Stage C adds the sparse
   reentrancy bias on top of stage B."
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from rgssm.models.bias import ReentrancyBiasModule
from rgssm.models.pooling import build_pooling
from rgssm.models.readout import DenoisingHead, GraphClassificationHead
from rgssm.models.scan import StackedBidirectionalMamba
from rgssm.utils.logging import get_logger

log = get_logger(__name__)


class NodeEmbedding(nn.Module):
    """Embeds graph nodes into dense vectors.

    In the full system, this would use AMRBART's pretrained embeddings.
    For now, it uses a simple concept vocabulary embedding + positional info.
    """

    def __init__(self, vocab_size: int, d_model: int, max_nodes: int = 512) -> None:
        super().__init__()
        self.concept_embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.position_embed = nn.Embedding(max_nodes, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(
        self,
        concept_ids: torch.Tensor,      # (B, N) — concept vocabulary indices
        positions: Optional[torch.Tensor] = None,  # (B, N) — position indices
    ) -> torch.Tensor:
        """
        Returns:
            Embedded nodes (B, N, d_model)
        """
        x = self.concept_embed(concept_ids)

        if positions is not None:
            x = x + self.position_embed(positions)

        return self.norm(x)


class RGSSMBackbone(nn.Module):
    """The RGSSM architecture backbone.

    Supports three stages via the `stage` parameter:
      - "A": Single scan branch (Order A only), no pooling, no bias
      - "B": Dual scan branches (Order A + B) with cross-traversal pooling
      - "C": Dual scan branches + pooling + sparse reentrancy bias

    Args:
        d_model: Model dimension.
        n_layers: Number of stacked bidirectional Mamba blocks.
        d_state: SSM state dimension.
        d_conv: Convolution kernel width.
        expand: Expansion factor.
        dropout: Dropout rate.
        stage: Architecture stage ("A", "B", or "C").
        pooling_method: Pooling method for Stage B/C ("attention", "mean", "max").
        pooling_heads: Number of attention heads for attention pooling.
        bias_d_hidden: Hidden dim for reentrancy bias MLP (Stage C).
        num_relations: Relation vocabulary size (Stage C).
        vocab_size: Concept vocabulary size for node embedding.
        max_nodes: Maximum number of nodes per graph.
        use_cuda_mamba: Whether to use CUDA mamba-ssm if available.
    """

    def __init__(
        self,
        d_model: int = 768,
        n_layers: int = 6,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        stage: str = "A",
        pooling_method: str = "attention",
        pooling_heads: int = 4,
        bias_d_hidden: int = 64,
        num_relations: int = 128,
        vocab_size: int = 10000,
        max_nodes: int = 512,
        use_cuda_mamba: bool = True,
    ) -> None:
        super().__init__()
        self.stage = stage.upper()
        self.d_model = d_model
        assert self.stage in ("A", "B", "C"), f"Unknown stage: {stage}"

        # Node embedding
        self.embedding = NodeEmbedding(vocab_size, d_model, max_nodes)

        # Primary scan branch (always present)
        self.scan_a = StackedBidirectionalMamba(
            d_model=d_model,
            n_layers=n_layers,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dropout=dropout,
            use_cuda_mamba=use_cuda_mamba,
        )

        # Secondary scan branch (Stage B and C only)
        if self.stage in ("B", "C"):
            self.scan_b = StackedBidirectionalMamba(
                d_model=d_model,
                n_layers=n_layers,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                dropout=dropout,
                use_cuda_mamba=use_cuda_mamba,
            )
            self.pooling = build_pooling(pooling_method, d_model, pooling_heads)
        else:
            self.scan_b = None
            self.pooling = None

        # Reentrancy bias module (Stage C only)
        if self.stage == "C":
            d_inner = d_model * expand
            self.bias_module = ReentrancyBiasModule(
                d_inner=d_inner,
                d_hidden=bias_d_hidden,
                num_relations=num_relations,
            )
        else:
            self.bias_module = None

        log.info(
            f"RGSSMBackbone(stage={self.stage}, d_model={d_model}, "
            f"n_layers={n_layers}, params={self.num_parameters():,})"
        )

    def num_parameters(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        concept_ids: torch.Tensor,                           # (B, N)
        order_a_indices: torch.Tensor,                        # (B, L_a)
        order_b_indices: Optional[torch.Tensor] = None,       # (B, L_b)
        padding_mask: Optional[torch.Tensor] = None,          # (B, N)
        reentrant_mask: Optional[torch.Tensor] = None,        # (B, N) bool
        bias_num_alternates: Optional[torch.Tensor] = None,   # (B, N) int
        bias_relation_indices: Optional[torch.Tensor] = None, # (B, N) int
        bias_hop_counts: Optional[torch.Tensor] = None,       # (B, N) int
        **kwargs: Any,
    ) -> torch.Tensor:
        """Forward pass through the RGSSM backbone.

        Args:
            concept_ids: Concept vocabulary indices for each node.
            order_a_indices: Node indices in Order A traversal sequence.
            order_b_indices: Node indices in Order B traversal sequence (Stage B/C).
            padding_mask: Boolean mask (True=valid) for variable-length graphs.
            reentrant_mask: Boolean mask (True=reentrant) for bias injection.
            bias_*: Reentrancy bias features (Stage C only).

        Returns:
            Node representations (B, N, d_model)
        """
        B, N = concept_ids.shape

        # Step 1: Embed nodes
        node_embeds = self.embedding(concept_ids)  # (B, N, D)

        # Step 2: Reorder embeddings according to traversal order
        # order_a_indices: (B, L_a) — indices into the node dimension
        seq_a = self._gather_sequence(node_embeds, order_a_indices)  # (B, L_a, D)

        # Step 3: Compute reentrancy bias if Stage C
        bias_a = None
        bias_b = None
        if self.stage == "C" and self.bias_module is not None:
            # Compute bias per node, then reorder to match traversal
            node_bias = self.bias_module(
                num_alternates=bias_num_alternates,
                relation_indices=bias_relation_indices,
                hop_counts=bias_hop_counts,
                reentrant_mask=reentrant_mask,
            )  # (B, N, d_inner)
            bias_a = self._gather_sequence(node_bias, order_a_indices)
            if order_b_indices is not None:
                bias_b = self._gather_sequence(node_bias, order_b_indices)

        # Step 4: Run scan(s)
        rep_a_seq = self.scan_a(seq_a, bias=bias_a)  # (B, L_a, D)

        # Scatter back to node order
        rep_a = self._scatter_sequence(rep_a_seq, order_a_indices, N)  # (B, N, D)

        if self.stage == "A" or self.scan_b is None:
            # Stage A: single scan, done
            return rep_a

        # Stage B/C: second scan on Order B
        assert order_b_indices is not None, "Stage B/C requires order_b_indices"
        seq_b = self._gather_sequence(node_embeds, order_b_indices)  # (B, L_b, D)
        rep_b_seq = self.scan_b(seq_b, bias=bias_b)  # (B, L_b, D)
        rep_b = self._scatter_sequence(rep_b_seq, order_b_indices, N)  # (B, N, D)

        # Step 5: Cross-traversal pooling
        pooled = self.pooling(rep_a, rep_b)  # (B, N, D)

        return pooled

    @staticmethod
    def _gather_sequence(
        node_embeds: torch.Tensor,  # (B, N, D)
        indices: torch.Tensor,       # (B, L)
    ) -> torch.Tensor:
        """Reorder node embeddings according to traversal indices.

        Gathers from the node dimension using traversal order indices.
        """
        D = node_embeds.shape[-1]
        # Expand indices to gather along the D dimension
        idx = indices.unsqueeze(-1).expand(-1, -1, D)  # (B, L, D)
        return torch.gather(node_embeds, 1, idx)  # (B, L, D)

    @staticmethod
    def _scatter_sequence(
        seq_reps: torch.Tensor,    # (B, L, D)
        indices: torch.Tensor,     # (B, L)
        num_nodes: int,
    ) -> torch.Tensor:
        """Scatter traversal-order representations back to node order.

        Uses scatter_add_ and counts to compute scatter_mean, handling cases where a node
        might appear in the traversal once or multiple times (e.g. generalized graph walks).
        """
        B, L, D = seq_reps.shape
        idx = indices.unsqueeze(-1).expand(-1, -1, D)  # (B, L, D)

        # Initialize output accumulator and count tensor
        output = torch.zeros(B, num_nodes, D, device=seq_reps.device, dtype=seq_reps.dtype)
        counts = torch.zeros(B, num_nodes, 1, device=seq_reps.device, dtype=seq_reps.dtype)

        # Scatter add representations and occurrences
        output.scatter_add_(1, idx, seq_reps)
        counts.scatter_add_(1, indices.unsqueeze(-1), torch.ones_like(indices.unsqueeze(-1), dtype=seq_reps.dtype))

        # Mean reduction (avoid division by zero for padded / unvisited positions)
        output = output / counts.clamp(min=1.0)

        return output


class RGSSM(nn.Module):
    """Complete RGSSM model: backbone + task-specific readout head.

    This is the top-level module that combines the RGSSMBackbone with
    a task head for end-to-end training.
    """

    def __init__(
        self,
        backbone: RGSSMBackbone,
        task_head: nn.Module,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.task_head = task_head

    def forward(self, **kwargs) -> torch.Tensor:
        """Forward pass: backbone -> readout.

        Pass backbone kwargs directly. The task head receives node representations.
        """
        # Separate task-head-specific kwargs
        padding_mask = kwargs.get("padding_mask")

        # Backbone forward
        node_reps = self.backbone(**kwargs)

        # Task head forward
        if hasattr(self.task_head, "forward"):
            # Try passing padding_mask if the head accepts it
            try:
                return self.task_head(node_reps, padding_mask=padding_mask)
            except TypeError:
                return self.task_head(node_reps)

        return self.task_head(node_reps)


def build_rgssm(
    stage: str = "A",
    task: str = "denoising",
    vocab_size: int = 10000,
    num_classes: int = 10,
    d_model: int = 768,
    n_layers: int = 6,
    d_state: int = 16,
    d_conv: int = 4,
    expand: int = 2,
    dropout: float = 0.1,
    use_cuda_mamba: bool = True,
    **kwargs,
) -> RGSSM:
    """Factory function to build a complete RGSSM model.

    Args:
        stage: "A", "B", or "C"
        task: "denoising", "graph_classification", or "node_classification"
        vocab_size: Concept vocabulary size
        num_classes: Number of output classes (for classification tasks)
        d_model, n_layers, etc.: Architecture hyperparameters

    Returns:
        Complete RGSSM model (backbone + readout head)
    """
    backbone = RGSSMBackbone(
        d_model=d_model,
        n_layers=n_layers,
        d_state=d_state,
        d_conv=d_conv,
        expand=expand,
        dropout=dropout,
        stage=stage,
        vocab_size=vocab_size,
        use_cuda_mamba=use_cuda_mamba,
        **kwargs,
    )

    if task == "denoising":
        head = DenoisingHead(d_model, vocab_size, dropout)
    elif task == "graph_classification":
        head = GraphClassificationHead(d_model, num_classes, dropout)
    else:
        raise ValueError(f"Unknown task: {task!r}")

    return RGSSM(backbone, head)
