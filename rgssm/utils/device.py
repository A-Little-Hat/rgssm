"""
Device detection and management for RGSSM.

Handles CUDA availability, mamba-ssm compatibility checks,
and reproducibility seeding.
"""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch

from rgssm.utils.logging import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Device helpers
# ---------------------------------------------------------------------------

def get_device(prefer_cuda: bool = True) -> torch.device:
    """Select the best available device.

    Priority: CUDA > MPS (Apple Silicon) > CPU.
    """
    if prefer_cuda and torch.cuda.is_available():
        device = torch.device("cuda")
        log.info(
            f"[green]CUDA available[/green]: {torch.cuda.get_device_name(0)} "
            f"({torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB)"
        )
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        log.info("[yellow]Using MPS (Apple Silicon)[/yellow] — mamba-ssm CUDA kernels unavailable")
    else:
        device = torch.device("cpu")
        log.info("[yellow]Using CPU[/yellow] — mamba-ssm CUDA kernels unavailable")
    return device


def check_mamba_available() -> bool:
    """Check whether mamba-ssm is importable and its CUDA extension works."""
    try:
        import mamba_ssm  # noqa: F401
        log.info(f"[green]mamba-ssm available[/green]: version {mamba_ssm.__version__}")
        return True
    except ImportError:
        log.warning(
            "[red]mamba-ssm not installed[/red]. "
            "Install with: pip install causal-conv1d --no-build-isolation && "
            "pip install mamba-ssm --no-build-isolation"
        )
        return False
    except Exception as e:
        log.warning(f"[red]mamba-ssm import failed[/red]: {e}")
        return False


def check_penman_available() -> bool:
    """Check whether the penman library is importable."""
    try:
        import penman  # noqa: F401
        log.info(f"[green]penman available[/green]: version {penman.__version__}")
        return True
    except ImportError:
        log.warning("[red]penman not installed[/red]. Install with: pip install penman")
        return False


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def seed_everything(seed: int = 42) -> None:
    """Set random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic algorithms (may reduce performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    log.info(f"Random seed set to {seed}")


# ---------------------------------------------------------------------------
# Environment summary
# ---------------------------------------------------------------------------

def print_environment_summary() -> dict[str, Any]:
    """Print and return a summary of the current environment."""
    import sys

    summary: dict[str, Any] = {
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "gpu_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "mamba_available": check_mamba_available(),
        "penman_available": check_penman_available(),
    }

    log.info("─" * 50)
    log.info("[bold]RGSSM Environment Summary[/bold]")
    log.info("─" * 50)
    for key, value in summary.items():
        log.info(f"  {key}: {value}")
    log.info("─" * 50)

    return summary
