"""
Logging setup for RGSSM.

Provides a consistent, colourised logger via the `rich` library,
and a thin wrapper for experiment-tracking backends (TensorBoard / W&B).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

from rich.logging import RichHandler


# ---------------------------------------------------------------------------
# Standard Python logger
# ---------------------------------------------------------------------------

_CONFIGURED = False


def get_logger(name: str = "rgssm", level: int = logging.INFO) -> logging.Logger:
    """Return a named logger with rich console formatting.

    Calling this multiple times with the same *name* returns the same logger.
    The root ``rgssm`` logger is configured once on first call.
    """
    global _CONFIGURED
    logger = logging.getLogger(name)

    if not _CONFIGURED and name == "rgssm":
        logger.setLevel(level)
        # Rich handler for colourised, readable console output
        handler = RichHandler(
            show_time=True,
            show_path=False,
            markup=True,
            rich_tracebacks=True,
        )
        handler.setLevel(level)
        fmt = logging.Formatter("%(message)s", datefmt="[%X]")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        _CONFIGURED = True

    return logger


# ---------------------------------------------------------------------------
# Experiment tracker (thin wrapper)
# ---------------------------------------------------------------------------

class ExperimentTracker:
    """Unified interface over TensorBoard and optional W&B.

    Usage::

        tracker = ExperimentTracker(backend="tensorboard", log_dir="./logs")
        tracker.log({"loss": 0.42, "lr": 1e-4}, step=100)
        tracker.close()
    """

    def __init__(self, backend: str = "tensorboard", log_dir: str = "./logs",
                 project: str = "rgssm", **kwargs: Any) -> None:
        self.backend = backend
        self._writer = None

        if backend == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            self._writer = SummaryWriter(log_dir=log_dir)
        elif backend == "wandb":
            try:
                import wandb
                wandb.init(project=project, dir=log_dir, **kwargs)
                self._writer = wandb
            except ImportError:
                raise ImportError(
                    "wandb is not installed. Install with: pip install wandb"
                )
        else:
            raise ValueError(f"Unknown tracking backend: {backend!r}")

    def log(self, metrics: dict[str, float], step: int) -> None:
        """Log a dictionary of scalar metrics at the given step."""
        if self.backend == "tensorboard":
            for key, value in metrics.items():
                self._writer.add_scalar(key, value, global_step=step)
        elif self.backend == "wandb":
            self._writer.log(metrics, step=step)

    def close(self) -> None:
        """Flush and close the underlying writer."""
        if self.backend == "tensorboard" and self._writer is not None:
            self._writer.close()
        elif self.backend == "wandb" and self._writer is not None:
            self._writer.finish()
