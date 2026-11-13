"""
Utilities for RGSSM: configuration, logging, hardware detection, and reproducibility.

Provides:
  - Structured console logger via rich
  - Experiment tracker wrapper (TensorBoard / W&B)
  - Hardware device selection and environment diagnostics
  - Typed configuration dataclasses and YAML loading via OmegaConf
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
# Logging Utilities
# ---------------------------------------------------------------------------

_CONFIGURED = False


def get_logger(name: str = "rgssm", level: int = logging.INFO) -> logging.Logger:
    """Return a named logger with rich console formatting."""
    global _CONFIGURED
    logger = logging.getLogger(name)

    if not _CONFIGURED:
        handler = RichHandler(
            show_time=True,
            show_path=False,
            markup=True,
            rich_tracebacks=True,
        )
        handler.setLevel(level)
        fmt = logging.Formatter("%(message)s", datefmt="[%X]")
        handler.setFormatter(fmt)

        root = logging.getLogger()
        root.setLevel(level)
        if not any(isinstance(h, RichHandler) for h in root.handlers):
            root.addHandler(handler)

        # Mute noisy third-party loggers
        logging.getLogger("penman").setLevel(logging.WARNING)

        _CONFIGURED = True

    logger.setLevel(level)
    return logger


class ExperimentTracker:
    """Unified interface over TensorBoard and optional W&B."""

    def __init__(
        self,
        backend: str = "tensorboard",
        log_dir: str = "./logs",
        project: str = "rgssm",
        **kwargs: Any,
    ) -> None:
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
                raise ImportError("wandb is not installed. Install with: pip install wandb")
        else:
            raise ValueError(f"Unknown tracking backend: {backend!r}")

    def log(self, metrics: Dict[str, float], step: int) -> None:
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
# Device & Hardware Diagnostics
# ---------------------------------------------------------------------------

log = get_logger(__name__)


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Select the best available device (CUDA > MPS > CPU)."""
    if prefer_cuda and torch.cuda.is_available():
        device = torch.device("cuda")
        log.info(
            f"[green]CUDA available[/green]: {torch.cuda.get_device_name(0)} "
            f"({torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB)"
        )
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        log.info("[yellow]Using MPS (Apple Silicon)[/yellow]")
    else:
        device = torch.device("cpu")
        log.info("[yellow]Using CPU[/yellow]")
    return device


def check_penman_available() -> bool:
    """Check whether the penman library is importable."""
    try:
        import penman  # noqa: F401
        log.info(f"[green]penman available[/green]: version {penman.__version__}")
        return True
    except ImportError:
        log.warning("[red]penman not installed[/red]. Install with: pip install penman")
        return False


def seed_everything(seed: int = 42) -> None:
    """Set random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    log.info(f"Random seed set to {seed}")


def print_environment_summary() -> Dict[str, Any]:
    """Print and return a summary of the current environment."""
    summary: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "ssm_engine": "Pure-PyTorch Selective Scan (Zero CUDA C++ Dependency)",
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
# Configuration Dataclasses & Utilities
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
    use_co_scanning: bool = True  # Layer-by-layer cross-stream co-scanning (Phase 4)
    use_relational_composer: bool = True  # Composite relational encodings (Phase 1)
    use_morphemes: bool = True  # Subword morpheme tokenization (Phase 2)
    use_relational_highway: bool = True  # Multi-layer relational edge re-injection (Phase 8 RS-SSM)
    use_edge_ssm: bool = True  # Edge-modulated Mamba discretization step size (Phase 8 RS-SSM)
    use_directional_gate: bool = True  # Directional scope controller (Phase 9)
    use_polarity_reflection: bool = True  # Algebraic Householder polarity reflection (Phase 9)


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
    label_smoothing: float = 0.0  # Label smoothing for cross-entropy loss
    use_ema: bool = False  # Exponential Moving Average of model weights
    ema_decay: float = 0.999  # EMA decay rate
    use_rdrop: bool = False  # R-Drop consistency regularization
    rdrop_alpha: float = 2.0  # Weight for symmetric KL divergence penalty
    dropedge: float = 0.0  # Stochastic edge/relation dropout rate
    use_curriculum: bool = False  # Two-phase curriculum training (Phase 5)
    curriculum_warmup_steps: int = 1000  # Steps before focusing on sentence discourse graphs
    curriculum_min_nodes: int = 3  # Minimum node count for discourse curriculum filter
    primary_metric: str = "accuracy"  # accuracy | mcc | f1 | pearson | spearman


@dataclass
class TaskConfig:
    task: str = "denoising"  # denoising | graph_classification | node_classification
    num_classes: int = 2
    graph_readout: str = "mean"  # mean | attention | root_anchored - graph-level pooling for classification


@dataclass
class PretrainConfig:
    backbone_checkpoint: Optional[str] = None  # Path to pretrained backbone checkpoint
    freeze_backbone_steps: int = 0  # Steps to freeze backbone during fine-tuning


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
    task: TaskConfig = field(default_factory=TaskConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)


_CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def load_config(
    config_name: str = "default",
    overrides: Optional[List[str]] = None,
) -> DictConfig:
    """Load a YAML config from the configs/ directory with optional CLI-style overrides."""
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
        dirs = [
            cfg.paths.checkpoint_dir,
            cfg.paths.output_dir,
            cfg.paths.cache_dir,
            cfg.logging.log_dir,
        ]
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
