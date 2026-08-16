"""
Training metric tracking for RGSSM.

Provides running-average accumulators for loss, accuracy, and other
metrics during training and evaluation.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Optional


class MetricTracker:
    """Tracks running averages of training/evaluation metrics.

    Usage::

        tracker = MetricTracker()
        for batch in dataloader:
            loss = train_step(...)
            tracker.update({"loss": loss, "accuracy": acc})
        print(tracker.compute())   # {"loss": avg_loss, "accuracy": avg_acc}
        tracker.reset()
    """

    def __init__(self) -> None:
        self._sums: Dict[str, float] = defaultdict(float)
        self._counts: Dict[str, int] = defaultdict(int)

    def update(self, metrics: Dict[str, float], n: int = 1) -> None:
        """Accumulate a set of metrics.

        Args:
            metrics: Dict of metric_name -> value.
            n: Number of samples this value was computed over
               (for weighted averaging).
        """
        for key, value in metrics.items():
            self._sums[key] += value * n
            self._counts[key] += n

    def compute(self) -> Dict[str, float]:
        """Compute running averages for all tracked metrics."""
        result = {}
        for key in self._sums:
            count = self._counts[key]
            result[key] = self._sums[key] / count if count > 0 else 0.0
        return result

    def get(self, key: str) -> float:
        """Get the running average for a single metric."""
        count = self._counts.get(key, 0)
        if count == 0:
            return 0.0
        return self._sums[key] / count

    def reset(self) -> None:
        """Clear all accumulated metrics."""
        self._sums.clear()
        self._counts.clear()

    def __repr__(self) -> str:
        metrics = self.compute()
        parts = [f"{k}={v:.4f}" for k, v in sorted(metrics.items())]
        return f"MetricTracker({', '.join(parts)})"
