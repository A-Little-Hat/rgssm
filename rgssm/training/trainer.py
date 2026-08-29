"""
Training loop for RGSSM.

Provides the full training pipeline:
  - Optimizer construction (AdamW with weight decay)
  - LR scheduler (cosine with linear warmup)
  - Train/eval loop with gradient accumulation and clipping
  - Cross-entropy loss for denoising (masked concept prediction)
  - Checkpoint save/load
  - Early stopping
  - TensorBoard logging via ExperimentTracker
"""

from __future__ import annotations

import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from rgssm.data.pipeline import (
    ConceptVocab,
    RelationVocab,
    apply_denoising_corruption,
    collate_amr_batch,
    AMRDataset,
)
from rgssm.models.backbone import RGSSM, build_rgssm
from rgssm.utils.utils import ExperimentTracker, get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Metric tracking
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Optimizer & scheduler
# ---------------------------------------------------------------------------

def build_optimizer(model: nn.Module, lr: float = 5e-4,
                    weight_decay: float = 0.01) -> AdamW:
    """Build an AdamW optimizer with weight-decay exclusion for norms and biases."""
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "norm" in name or "bias" in name or name.endswith(".D"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return AdamW(groups, lr=lr)


def build_scheduler(
    optimizer: AdamW,
    warmup_steps: int = 1000,
    max_steps: int = 100_000,
) -> LambdaLR:
    """Cosine decay with linear warmup.

    - Steps [0, warmup_steps): linear ramp from 0 to 1
    - Steps [warmup_steps, max_steps]: cosine decay from 1 to 0
    """
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Single train/eval step
# ---------------------------------------------------------------------------

def train_step(
    model: RGSSM,
    batch: Dict[str, torch.Tensor],
    optimizer: AdamW,
    scheduler: Optional[LambdaLR] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
    grad_clip: float = 1.0,
    accumulation_steps: int = 1,
    step_idx: int = 0,
) -> Dict[str, float]:
    """Run a single training step with optional AMP mixed-precision.

    Args:
        model: The RGSSM model.
        batch: Collated batch dict from collate_amr_batch.
        optimizer: The optimizer.
        scheduler: Optional LR scheduler.
        scaler: Optional GradScaler for AMP FP16.
        use_amp: Whether to enable AMP autocast.
        amp_dtype: Data type for AMP (torch.float16 or torch.bfloat16).
        grad_clip: Max gradient norm.
        accumulation_steps: Gradient accumulation steps.
        step_idx: Current global step index (for accumulation logic).

    Returns:
        Dict with 'loss', 'accuracy', 'lr'.
    """
    model.train()

    # Move batch to model device
    device = next(model.parameters()).device
    device_type = "cuda" if device.type == "cuda" else "cpu"
    amp_enabled = use_amp and (device.type == "cuda" or (device.type == "cpu" and amp_dtype == torch.bfloat16))
    batch = {k: v.to(device) for k, v in batch.items()}

    # Extract targets and corruption mask
    target_ids = batch.pop("target_ids")
    corruption_mask = batch.pop("corruption_mask", None)

    # Forward pass under autocast
    with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=amp_enabled):
        logits = model(**batch)  # (B, N, vocab_size)

        # Compute cross-entropy loss only on corrupted positions
        if corruption_mask is not None and corruption_mask.any():
            masked_logits = logits[corruption_mask]  # (num_masked, vocab_size)
            masked_targets = target_ids[corruption_mask]  # (num_masked,)
            loss = F.cross_entropy(masked_logits, masked_targets)

            # Accuracy on masked positions
            preds = masked_logits.argmax(dim=-1)
            correct = (preds == masked_targets).float().sum()
            accuracy = (correct / masked_targets.numel()).item()
        else:
            padding_mask = batch.get("padding_mask")
            if padding_mask is not None:
                valid_logits = logits[padding_mask]
                valid_targets = target_ids[padding_mask]
            else:
                valid_logits = logits.reshape(-1, logits.size(-1))
                valid_targets = target_ids.reshape(-1)
            loss = F.cross_entropy(valid_logits, valid_targets)
            preds = valid_logits.argmax(dim=-1)
            accuracy = (preds == valid_targets).float().mean().item()

        # Scale loss for gradient accumulation
        scaled_loss = loss / accumulation_steps

    # Backward pass
    if scaler is not None and amp_enabled and device.type == "cuda":
        scaler.scale(scaled_loss).backward()
    else:
        scaled_loss.backward()

    metrics = {
        "loss": loss.item(),
        "accuracy": accuracy,
    }

    # Update weights every accumulation_steps
    if (step_idx + 1) % accumulation_steps == 0:
        if scaler is not None and amp_enabled and device.type == "cuda":
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            scale_after = scaler.get_scale()
            # Only step scheduler if step was not skipped by GradScaler
            if scheduler is not None and scale_after >= scale_before:
                scheduler.step()
        else:
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        optimizer.zero_grad()

    metrics["lr"] = optimizer.param_groups[0]["lr"]
    return metrics


@torch.no_grad()
def eval_step(
    model: RGSSM,
    batch: Dict[str, torch.Tensor],
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> Dict[str, float]:
    """Run a single evaluation step with optional AMP.

    Args:
        model: The RGSSM model.
        batch: Collated batch dict (with corruption already applied).
        use_amp: Whether to enable AMP autocast.
        amp_dtype: Data type for AMP.

    Returns:
        Dict with 'loss', 'accuracy'.
    """
    model.eval()

    device = next(model.parameters()).device
    device_type = "cuda" if device.type == "cuda" else "cpu"
    amp_enabled = use_amp and (device.type == "cuda" or (device.type == "cpu" and amp_dtype == torch.bfloat16))
    batch = {k: v.to(device) for k, v in batch.items()}

    target_ids = batch.pop("target_ids")
    corruption_mask = batch.pop("corruption_mask", None)

    with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=amp_enabled):
        logits = model(**batch)

        if corruption_mask is not None and corruption_mask.any():
            masked_logits = logits[corruption_mask]
            masked_targets = target_ids[corruption_mask]
            loss = F.cross_entropy(masked_logits, masked_targets)
            preds = masked_logits.argmax(dim=-1)
            accuracy = (preds == masked_targets).float().mean().item()
        else:
            padding_mask = batch.get("padding_mask")
            if padding_mask is not None:
                valid_logits = logits[padding_mask]
                valid_targets = target_ids[padding_mask]
            else:
                valid_logits = logits.reshape(-1, logits.size(-1))
                valid_targets = target_ids.reshape(-1)
            loss = F.cross_entropy(valid_logits, valid_targets)
            preds = valid_logits.argmax(dim=-1)
            accuracy = (preds == valid_targets).float().mean().item()

    return {"loss": loss.item(), "accuracy": accuracy}


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class RGSSMTrainer:
    """Full training pipeline for RGSSM with mixed-precision support.

    Ties together model, data, optimizer, scheduler, AMP scaler, logging, and checkpointing.

    Usage::

        trainer = RGSSMTrainer(model, train_dataset, val_dataset,
                               concept_vocab, relation_vocab, cfg)
        trainer.train()
    """

    def __init__(
        self,
        model: RGSSM,
        train_dataset: AMRDataset,
        val_dataset: Optional[AMRDataset],
        concept_vocab: ConceptVocab,
        relation_vocab: RelationVocab,
        lr: float = 5e-4,
        weight_decay: float = 0.01,
        warmup_steps: int = 1000,
        max_steps: int = 100_000,
        batch_size: int = 16,
        grad_clip: float = 1.0,
        accumulation_steps: int = 1,
        use_amp: bool = True,
        amp_dtype: str = "fp16",
        eval_every: int = 1000,
        save_every: int = 5000,
        patience: int = 10,
        checkpoint_dir: str = "./checkpoints",
        log_dir: str = "./logs",
        log_every: int = 100,
        max_nodes: int = 512,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.concept_vocab = concept_vocab
        self.relation_vocab = relation_vocab

        # Training hyperparameters
        self.max_steps = max_steps
        self.batch_size = batch_size
        self.grad_clip = grad_clip
        self.accumulation_steps = accumulation_steps
        self.eval_every = eval_every
        self.save_every = save_every
        self.patience = patience
        self.max_nodes = max_nodes
        self.log_every = log_every

        # Device
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.model = model.to(device)

        # AMP Mixed Precision setup
        self.use_amp = use_amp
        self.amp_dtype_str = amp_dtype.lower()
        if self.amp_dtype_str in ("bf16", "bfloat16"):
            self.amp_dtype = torch.bfloat16
        else:
            self.amp_dtype = torch.float16

        # GradScaler is used for CUDA FP16
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.use_amp and (self.device.type == "cuda") and (self.amp_dtype == torch.float16)
        )

        # Optimizer & scheduler
        self.optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)
        self.scheduler = build_scheduler(
            self.optimizer, warmup_steps=warmup_steps, max_steps=max_steps,
        )

        # Directories
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Logging
        self.tracker = ExperimentTracker(backend="tensorboard", log_dir=log_dir)

        # State
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.patience_counter = 0

    def _make_collate_fn(self):
        """Return a collate function bound to our vocabularies."""
        concept_vocab = self.concept_vocab
        relation_vocab = self.relation_vocab
        max_nodes = self.max_nodes

        def collate_fn(samples):
            return collate_amr_batch(
                samples, concept_vocab, relation_vocab, max_nodes=max_nodes,
            )
        return collate_fn

    def _apply_corruption(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Apply denoising corruption to a collated batch."""
        corrupted_ids, corruption_mask = apply_denoising_corruption(
            batch["concept_ids"],
            batch["padding_mask"],
            mask_idx=self.concept_vocab.mask_idx,
            vocab_size=len(self.concept_vocab),
        )
        batch["concept_ids"] = corrupted_ids
        batch["corruption_mask"] = corruption_mask
        return batch

    def train(self) -> Dict[str, Any]:
        """Run the full training loop.

        Returns:
            Dict with final training metrics.
        """
        amp_info = f"enabled ({self.amp_dtype_str})" if self.use_amp else "disabled"
        log.info(f"Starting training: {self.max_steps} steps, batch_size={self.batch_size}, AMP={amp_info}")
        log.info(f"Device: {self.device}, Model params: {sum(p.numel() for p in self.model.parameters()):,}")

        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self._make_collate_fn(),
            drop_last=False,
        )

        train_metrics = MetricTracker()
        self.optimizer.zero_grad()

        while self.global_step < self.max_steps:
            for batch in train_loader:
                if self.global_step >= self.max_steps:
                    break

                # Apply denoising corruption
                batch = self._apply_corruption(batch)

                # Train step with AMP & Scaler
                step_metrics = train_step(
                    model=self.model,
                    batch=batch,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    scaler=self.scaler,
                    use_amp=self.use_amp,
                    amp_dtype=self.amp_dtype,
                    grad_clip=self.grad_clip,
                    accumulation_steps=self.accumulation_steps,
                    step_idx=self.global_step,
                )
                train_metrics.update(step_metrics)
                self.global_step += 1

                # Logging
                if self.global_step % self.log_every == 0:
                    avg = train_metrics.compute()
                    self.tracker.log(avg, step=self.global_step)
                    log.info(
                        f"Step {self.global_step}: "
                        f"loss={avg['loss']:.4f} acc={avg['accuracy']:.4f} "
                        f"lr={avg['lr']:.2e}"
                    )
                    train_metrics.reset()

                # Evaluation
                if self.val_dataset is not None and self.global_step % self.eval_every == 0:
                    val_metrics = self.evaluate()
                    self.tracker.log(
                        {f"val/{k}": v for k, v in val_metrics.items()},
                        step=self.global_step,
                    )
                    log.info(
                        f"  Val: loss={val_metrics['loss']:.4f} "
                        f"acc={val_metrics['accuracy']:.4f}"
                    )

                    # Early stopping
                    if val_metrics["loss"] < self.best_val_loss:
                        self.best_val_loss = val_metrics["loss"]
                        self.patience_counter = 0
                        self.save_checkpoint("best.pt")
                    else:
                        self.patience_counter += 1
                        if self.patience_counter >= self.patience:
                            log.info(f"Early stopping at step {self.global_step}")
                            break

                # Checkpoint
                if self.global_step % self.save_every == 0:
                    self.save_checkpoint(f"step_{self.global_step}.pt")

            # Check early stopping break from inner loop
            if self.patience_counter >= self.patience:
                break

        # Final checkpoint
        self.save_checkpoint("final.pt")
        self.tracker.close()

        final_metrics = train_metrics.compute()
        log.info(f"Training complete at step {self.global_step}")
        return final_metrics

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """Run evaluation on the validation set."""
        if self.val_dataset is None:
            return {"loss": 0.0, "accuracy": 0.0}

        val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self._make_collate_fn(),
        )

        eval_tracker = MetricTracker()
        for batch in val_loader:
            batch = self._apply_corruption(batch)
            step_metrics = eval_step(
                model=self.model,
                batch=batch,
                use_amp=self.use_amp,
                amp_dtype=self.amp_dtype,
            )
            eval_tracker.update(step_metrics)

        return eval_tracker.compute()

    def save_checkpoint(self, filename: str) -> Path:
        """Save model, optimizer, scheduler, scaler, and training state."""
        path = self.checkpoint_dir / filename
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict() if self.scaler is not None else None,
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
        }
        torch.save(checkpoint, path)
        log.info(f"Checkpoint saved: {path}")
        return path

    def load_checkpoint(self, path: str) -> None:
        """Load model, optimizer, scheduler, scaler, and training state from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if "scaler_state_dict" in checkpoint and checkpoint["scaler_state_dict"] and self.scaler is not None:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        log.info(f"Checkpoint loaded: {path} (step {self.global_step})")
