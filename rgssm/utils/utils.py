"""
Utility module for RGSSM.

Consolidates logging, device management, and configuration into a single module.
Provides:
  - Consistent, colourised logger via the `rich` library
  - Thin wrapper for experiment-tracking backends (TensorBoard / W&B)
  - Device detection, dependency checks, and reproducibility seeding
  - Typed configuration dataclasses and YAML config loading via OmegaConf
"""

from __future__ import annotations

import logging
import math
import os
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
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


# ---------------------------------------------------------------------------
# Device helpers
# ---------------------------------------------------------------------------

log = get_logger(__name__)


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


# ---------------------------------------------------------------------------
# Dataclass mirrors of the YAML schema (for IDE autocompletion & type safety)
# ---------------------------------------------------------------------------

@dataclass
class ProjectConfig:
    name: str = "rgssm"
    seed: int = 42


@dataclass
class DataConfig:
    amr_dir: Optional[str] = None
    num_workers: int = 4
    max_nodes: int = 512
    split_ratios: List[float] = field(default_factory=lambda: [0.8, 0.1, 0.1])


@dataclass
class ModelConfig:
    d_model: int = 768
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    n_layers: int = 6
    dropout: float = 0.1
    stage: str = "A"  # A, B, or C


@dataclass
class BiasConfig:
    d_hidden: int = 64
    use_hop_count: bool = True
    use_relation_labels: bool = True


@dataclass
class PoolingConfig:
    method: str = "attention"  # attention | mean | max
    n_heads: int = 4


@dataclass
class TrainingConfig:
    batch_size: int = 16
    lr: float = 5e-4
    weight_decay: float = 0.01
    scheduler: str = "cosine"
    warmup_steps: int = 1000
    max_steps: int = 100_000
    grad_clip: float = 1.0
    accumulation_steps: int = 1
    eval_every: int = 1000
    save_every: int = 5000
    patience: int = 10
    use_amp: bool = True
    amp_dtype: str = "fp16"  # fp16 or bf16


@dataclass
class LoggingConfig:
    backend: str = "tensorboard"
    log_dir: str = "./logs"
    log_every: int = 100


@dataclass
class PathsConfig:
    checkpoint_dir: str = "./checkpoints"
    output_dir: str = "./outputs"
    cache_dir: str = "./cache"


@dataclass
class RGSSMConfig:
    """Top-level configuration, mirrors configs/default.yaml."""
    project: ProjectConfig = field(default_factory=ProjectConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    bias: BiasConfig = field(default_factory=BiasConfig)
    pooling: PoolingConfig = field(default_factory=PoolingConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)


# ---------------------------------------------------------------------------
# Config loading utilities
# ---------------------------------------------------------------------------

_CONFIG_DIR = Path(__file__).resolve().parent.parent.parent / "configs"


def load_config(
    config_name: str = "default",
    overrides: Optional[List[str]] = None,
) -> DictConfig:
    """Load a YAML config from the configs/ directory with optional CLI-style overrides.

    Args:
        config_name: Name of the YAML file (without extension) in configs/.
        overrides: List of Hydra-style overrides, e.g. ["model.d_model=512"].

    Returns:
        A frozen OmegaConf DictConfig.
    """
    config_path = _CONFIG_DIR / f"{config_name}.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    cfg = OmegaConf.load(config_path)

    if overrides:
        override_cfg = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, override_cfg)

    return cfg


def config_to_dataclass(cfg: DictConfig) -> RGSSMConfig:
    """Convert an OmegaConf DictConfig to the typed RGSSMConfig dataclass."""
    schema = OmegaConf.structured(RGSSMConfig)
    merged = OmegaConf.merge(schema, cfg)
    return OmegaConf.to_object(merged)


def ensure_dirs(cfg: DictConfig | RGSSMConfig) -> None:
    """Create output directories specified in the config if they don't exist."""
    if isinstance(cfg, RGSSMConfig):
        dirs = [cfg.paths.checkpoint_dir, cfg.paths.output_dir, cfg.paths.cache_dir,
                cfg.logging.log_dir]
    else:
        dirs = [
            cfg.get("paths", {}).get("checkpoint_dir", "./checkpoints"),
            cfg.get("paths", {}).get("output_dir", "./outputs"),
            cfg.get("paths", {}).get("cache_dir", "./cache"),
            cfg.get("logging", {}).get("log_dir", "./logs"),
        ]

    for d in dirs:
        if d is not None:
            os.makedirs(d, exist_ok=True)
