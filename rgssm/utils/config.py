"""
Configuration management for RGSSM.

Wraps Hydra/OmegaConf to provide typed access to the YAML config,
with support for CLI overrides and programmatic construction.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

from omegaconf import DictConfig, OmegaConf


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
