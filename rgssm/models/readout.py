"""
Task-specific readout heads for RGSSM (Architecture Stage 7).

From the proposal:
  "The pooled node representations feed whatever task-specific head
   the downstream application needs, exactly as any other graph encoder's
   output would."

Provides readout heads for:
  - Graph classification (e.g., sentiment, entailment)
  - Node classification
  - Graph-level regression
  - Sequence generation (for AMR-to-text)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphClassificationHead(nn.Module):
    """Readout for graph-level classification tasks.

    Pools node representations into a graph-level vector, then classifies.
    """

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
        node_reps: torch.Tensor,  # (B, N, D)
        padding_mask: Optional[torch.Tensor] = None,  # (B, N) bool, True=valid
    ) -> torch.Tensor:
        """
        Returns:
            Logits (B, num_classes)
        """
        if padding_mask is not None:
            # Masked mean pooling
            mask = padding_mask.unsqueeze(-1).float()  # (B, N, 1)
            pooled = (node_reps * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            pooled = node_reps.mean(dim=1)  # (B, D)

        pooled = self.pool(pooled)
        return self.classifier(pooled)


class NodeClassificationHead(nn.Module):
    """Readout for node-level classification tasks."""

    def __init__(self, d_model: int, num_classes: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, node_reps: torch.Tensor) -> torch.Tensor:
        """
        Args:
            node_reps: (B, N, D)
        Returns:
            Logits (B, N, num_classes)
        """
        return self.head(node_reps)


class DenoisingHead(nn.Module):
    """Readout for denoising / masked node prediction.

    Used for self-supervised pretraining following AMRBART's approach:
    predict the original concept for masked/corrupted nodes.
    """

    def __init__(self, d_model: int, vocab_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, vocab_size),
        )

    def forward(self, node_reps: torch.Tensor) -> torch.Tensor:
        """
        Args:
            node_reps: (B, N, D)
        Returns:
            Logits (B, N, vocab_size)
        """
        return self.head(node_reps)
