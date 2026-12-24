"""
Training loop, metrics, AMP mixed-precision, and optimization utilities for RGSSM.
"""

from __future__ import annotations

import math
import os
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from rgssm.data import (
    AMRDataset,
    ConceptVocab,
    RelationVocab,
    apply_denoising_corruption,
    collate_amr_batch,
)
from rgssm.models import RGSSM, build_rgssm
from rgssm.utils import ExperimentTracker, get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Metric Tracking
# ---------------------------------------------------------------------------

class MetricTracker:
    """Tracks running averages of training/evaluation metrics."""

    def __init__(self) -> None:
        self._sums: Dict[str, float] = defaultdict(float)
        self._counts: Dict[str, int] = defaultdict(int)

    def update(self, metrics: Dict[str, float], n: int = 1) -> None:
        for key, value in metrics.items():
            self._sums[key] += value * n
            self._counts[key] += n

    def compute(self) -> Dict[str, float]:
        result = {}
        for key in self._sums:
            count = self._counts[key]
            result[key] = self._sums[key] / count if count > 0 else 0.0
        return result

    def get(self, key: str) -> float:
        count = self._counts.get(key, 0)
        return self._sums[key] / count if count > 0 else 0.0

    def reset(self) -> None:
        self._sums.clear()
        self._counts.clear()

    def __repr__(self) -> str:
        metrics = self.compute()
        parts = [f"{k}={v:.4f}" for k, v in sorted(metrics.items())]
        return f"MetricTracker({', '.join(parts)})"


# ---------------------------------------------------------------------------
# Optimizer & Scheduler
# ---------------------------------------------------------------------------

class EMAModel:
    """Maintains an Exponential Moving Average of model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = {
            name: param.clone().detach()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def update(self, model: nn.Module) -> None:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad and name in self.shadow:
                    self.shadow[name].copy_(
                        self.decay * self.shadow[name] + (1.0 - self.decay) * param
                    )

    def apply_shadow(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        original = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad and name in self.shadow:
                    original[name] = param.clone().detach()
                    param.copy_(self.shadow[name])
        return original

    def restore(self, model: nn.Module, original: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in original:
                    param.copy_(original[name])

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return self.shadow

    def load_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        self.shadow = {k: v.clone().detach() for k, v in state_dict.items()}


def build_optimizer(
    model: nn.Module,
    lr: float = 5e-4,
    weight_decay: float = 0.01,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
) -> AdamW:
    """Build AdamW optimizer with standard weight-decay exclusions."""
    decay_params = []
    no_decay_params = []
    no_decay_names = ("bias", "norm", "LayerNorm", "Embedding", "pos_embed", "A_log", "D")

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in no_decay_names) or param.ndim <= 1:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return AdamW(param_groups, lr=lr, betas=betas, eps=eps)


def build_scheduler(
    optimizer: AdamW,
    scheduler_type: str = "cosine",
    warmup_steps: int = 1000,
    max_steps: int = 100_000,
    min_lr_ratio: float = 0.0,
) -> LambdaLR:
    """Build learning rate scheduler with linear warmup."""
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        if scheduler_type == "constant":
            return 1.0
        elif scheduler_type == "cosine":
            progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
            return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
        elif scheduler_type == "linear":
            progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
            return max(min_lr_ratio, 1.0 - progress)
        else:
            raise ValueError(f"Unknown scheduler type: {scheduler_type!r}")

    return LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Single-Step Functions & R-Drop Regularization
# ---------------------------------------------------------------------------

def compute_rdrop_loss(
    logits_1: torch.Tensor,
    logits_2: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 2.0,
    label_smoothing: float = 0.0,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute symmetric Kullback-Leibler R-Drop consistency regularization loss.

    L_total = 0.5 * (L_CE,1 + L_CE,2) + (alpha / 2) * (D_KL(P_1 || P_2) + D_KL(P_2 || P_1))

    Args:
        logits_1: (B, C) or (B, N, C) logits from forward pass 1.
        logits_2: (B, C) or (B, N, C) logits from forward pass 2.
        targets: Target labels or token IDs.
        alpha: Weight for the symmetric KL consistency penalty (default: 2.0).
        label_smoothing: Cross-entropy label smoothing epsilon.
        mask: Optional boolean mask for sequence/node level targets.

    Returns:
        total_loss, ce_loss, kl_loss
    """
    if mask is not None:
        l1 = logits_1[mask]
        l2 = logits_2[mask]
        t = targets[mask]
    else:
        l1 = logits_1
        l2 = logits_2
        t = targets

    ce_1 = F.cross_entropy(l1, t, label_smoothing=label_smoothing)
    ce_2 = F.cross_entropy(l2, t, label_smoothing=label_smoothing)
    ce_loss = 0.5 * (ce_1 + ce_2)

    p1 = F.log_softmax(l1, dim=-1)
    p2 = F.log_softmax(l2, dim=-1)
    q1 = F.softmax(l1, dim=-1)
    q2 = F.softmax(l2, dim=-1)

    kl_1 = F.kl_div(p1, q2, reduction="batchmean")
    kl_2 = F.kl_div(p2, q1, reduction="batchmean")
    kl_loss = 0.5 * (kl_1 + kl_2)

    total_loss = ce_loss + alpha * kl_loss
    return total_loss, ce_loss, kl_loss


def _send_to_device(obj: Any, device: torch.device) -> Any:
    """Recursively move tensors or nested tensor structures to device."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    elif isinstance(obj, dict):
        return {k: _send_to_device(v, device) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_send_to_device(x, device) for x in obj]
    return obj


def train_step(
    model: nn.Module,
    batch: Dict[str, Any],
    optimizer: AdamW,
    grad_clip: float = 1.0,
    scaler: Optional[torch.amp.GradScaler] = None,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
    step_idx: Optional[int] = None,
    label_smoothing: float = 0.0,
    use_rdrop: bool = False,
    rdrop_alpha: float = 2.0,
    **kwargs: Any,
) -> Dict[str, float]:
    """Execute a single forward-backward-optimizer step with AMP and R-Drop support."""
    model.train()
    device = next(model.parameters()).device
    batch_dev = _send_to_device(batch, device)

    device_type = "cuda" if device.type == "cuda" else "cpu"
    # CPU autocast only supports bfloat16 in PyTorch
    effective_amp = use_amp and (device_type == "cuda" or amp_dtype == torch.bfloat16)
    amp_context = (
        torch.amp.autocast(device_type=device_type, dtype=amp_dtype)
        if effective_amp
        else nullcontext()
    )

    with amp_context:
        if use_rdrop:
            logits_1 = model(**batch_dev)
            logits_2 = model(**batch_dev)
            if "labels" in batch_dev:
                labels = batch_dev["labels"]
                loss, ce_loss, kl_loss = compute_rdrop_loss(
                    logits_1, logits_2, labels, alpha=rdrop_alpha, label_smoothing=label_smoothing
                )
            else:
                targets = batch_dev["target_ids"]
                mask = batch_dev.get("corruption_mask")
                if mask is None or mask.sum() == 0:
                    mask = batch_dev.get("padding_mask", torch.ones_like(targets, dtype=torch.bool))
                loss, ce_loss, kl_loss = compute_rdrop_loss(
                    logits_1, logits_2, targets, alpha=rdrop_alpha, label_smoothing=label_smoothing, mask=mask
                )
            logits = 0.5 * (logits_1 + logits_2)
        else:
            logits = model(**batch_dev)
            if "labels" in batch_dev:
                # Graph classification or regression mode
                labels = batch_dev["labels"]
                if labels.is_floating_point():
                    loss = F.mse_loss(logits.view(-1), labels.float().view(-1))
                else:
                    loss = F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
            else:
                # Denoising mode
                targets = batch_dev["target_ids"]
                mask = batch_dev.get("corruption_mask")
                if mask is None or mask.sum() == 0:
                    mask = batch_dev.get("padding_mask", torch.ones_like(targets, dtype=torch.bool))
                loss = F.cross_entropy(logits[mask], targets[mask], label_smoothing=label_smoothing)

    with torch.no_grad():
        if "labels" in batch_dev:
            labels = batch_dev["labels"]
            if labels.is_floating_point():
                err = torch.abs(logits.view(-1) - labels.float().view(-1)).mean()
                acc = (1.0 - (err / 5.0).clamp(0, 1)).item()
            else:
                preds = logits.argmax(dim=-1)
                correct = (preds == labels).float().sum()
                total = float(len(labels))
                acc = (correct / max(total, 1.0)).item()
        else:
            preds = logits.argmax(dim=-1)
            correct = (preds[mask] == targets[mask]).float().sum()
            total = mask.sum().float()
            acc = (correct / total.clamp(min=1.0)).item()

    optimizer.zero_grad()
    if scaler is not None and use_amp and device_type == "cuda":
        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

    metrics = {"loss": loss.item(), "accuracy": acc}
    if use_rdrop:
        metrics["ce_loss"] = ce_loss.item()
        metrics["kl_loss"] = kl_loss.item()
    return metrics


@torch.no_grad()
def eval_step(
    model: nn.Module,
    batch: Dict[str, Any],
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Execute a single validation forward evaluation step."""
    model.eval()
    device = next(model.parameters()).device
    batch_dev = _send_to_device(batch, device)

    device_type = "cuda" if device.type == "cuda" else "cpu"
    effective_amp = use_amp and (device_type == "cuda" or amp_dtype == torch.bfloat16)
    amp_context = (
        torch.amp.autocast(device_type=device_type, dtype=amp_dtype)
        if effective_amp
        else nullcontext()
    )

    with amp_context:
        logits = model(**batch_dev)

        if "labels" in batch_dev:
            labels = batch_dev["labels"]
            if labels.is_floating_point():
                loss = F.mse_loss(logits.view(-1), labels.float().view(-1))
            else:
                loss = F.cross_entropy(logits, labels)
        else:
            targets = batch_dev["target_ids"]
            mask = batch_dev.get("corruption_mask")
            if mask is None or mask.sum() == 0:
                mask = batch_dev.get("padding_mask", torch.ones_like(targets, dtype=torch.bool))
            loss = F.cross_entropy(logits[mask], targets[mask])

    if "labels" in batch_dev:
        labels = batch_dev["labels"]
        if labels.is_floating_point():
            preds = logits.view(-1)
            err = torch.abs(preds - labels.float()).mean()
            acc = (1.0 - (err / 5.0).clamp(0, 1)).item()
            res = {"loss": loss.item(), "accuracy": acc, "preds": preds.detach().cpu().tolist(), "labels": labels.detach().cpu().tolist()}
            return res
        else:
            preds = logits.argmax(dim=-1)
            correct = (preds == labels).float().sum()
            total = float(len(labels))
            acc = (correct / max(total, 1.0)).item()
            res = {"loss": loss.item(), "accuracy": acc, "preds": preds.detach().cpu().tolist(), "labels": labels.detach().cpu().tolist()}
            return res
    else:
        preds = logits.argmax(dim=-1)
        correct = (preds[mask] == targets[mask]).float().sum()
        total = mask.sum().float()
        acc = (correct / total.clamp(min=1.0)).item()
        return {"loss": loss.item(), "accuracy": acc}


# ---------------------------------------------------------------------------
# Training Orchestrator
# ---------------------------------------------------------------------------

class RGSSMTrainer:
    """Full-featured trainer for RGSSM pretraining."""

    def __init__(
        self,
        model: nn.Module,
        train_dataset: AMRDataset,
        val_dataset: Optional[AMRDataset] = None,
        concept_vocab: Optional[ConceptVocab] = None,
        relation_vocab: Optional[RelationVocab] = None,
        batch_size: int = 16,
        lr: float = 5e-4,
        weight_decay: float = 0.01,
        scheduler_type: str = "cosine",
        warmup_steps: int = 1000,
        max_steps: int = 100_000,
        grad_clip: float = 1.0,
        accumulation_steps: int = 1,
        eval_every: int = 1000,
        save_every: int = 5000,
        patience: int = 10,
        checkpoint_dir: str = "./checkpoints",
        tracker: Optional[ExperimentTracker] = None,
        device: Optional[torch.device] = None,
        num_workers: int = 0,
        use_amp: bool = True,
        amp_dtype: str = "fp16",
        log_dir: Optional[str] = None,
        task: str = "denoising",
        label_smoothing: float = 0.0,
        use_ema: bool = False,
        ema_decay: float = 0.999,
        freeze_backbone_steps: int = 0,
        log_every: int = 50,
        use_rdrop: bool = False,
        rdrop_alpha: float = 2.0,
        dropedge: float = 0.0,
        use_curriculum: bool = False,
        curriculum_warmup_steps: int = 1000,
        curriculum_min_nodes: int = 3,
        primary_metric: str = "accuracy",
        **kwargs: Any,
    ) -> None:
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.concept_vocab = concept_vocab
        self.relation_vocab = relation_vocab

        # Bind vocabularies to datasets if not already pre-bound
        if self.concept_vocab is not None and self.relation_vocab is not None:
            if hasattr(self.train_dataset, "bind_vocab") and getattr(self.train_dataset, "concept_vocab", None) is None:
                self.train_dataset.bind_vocab(self.concept_vocab, self.relation_vocab)
            if self.val_dataset is not None and hasattr(self.val_dataset, "bind_vocab") and getattr(self.val_dataset, "concept_vocab", None) is None:
                self.val_dataset.bind_vocab(self.concept_vocab, self.relation_vocab)
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.scheduler_type = scheduler_type
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.grad_clip = grad_clip
        self.accumulation_steps = accumulation_steps
        self.eval_every = eval_every
        self.save_every = save_every
        self.patience = patience
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = log_dir
        self.tracker = tracker
        self.num_workers = num_workers
        self.task = task
        self.label_smoothing = label_smoothing
        self.use_ema = use_ema
        self.freeze_backbone_steps = freeze_backbone_steps
        self.log_every = max(1, log_every)
        self.use_rdrop = use_rdrop
        self.rdrop_alpha = rdrop_alpha
        self.dropedge = dropedge
        self.use_curriculum = use_curriculum
        self.curriculum_warmup_steps = curriculum_warmup_steps
        self.curriculum_min_nodes = curriculum_min_nodes
        self._curriculum_dataset: Optional[Any] = None
        self._curriculum_active = False

        self.device = device or (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model.to(self.device)

        self.use_amp = use_amp and (self.device.type == "cuda")
        self.amp_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
        self.scaler = torch.amp.GradScaler("cuda") if (self.use_amp and amp_dtype == "fp16") else None

        # Freeze backbone parameters initially if requested
        if self.freeze_backbone_steps > 0 and hasattr(self.model, "backbone"):
            for p in self.model.backbone.parameters():
                p.requires_grad = False
            log.info(f"Frozen backbone for initial {self.freeze_backbone_steps} steps")

        self.optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)
        self.scheduler = build_scheduler(
            self.optimizer,
            scheduler_type=scheduler_type,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
        )

        self.ema = EMAModel(self.model, decay=ema_decay) if use_ema else None

        self.global_step = 0
        self.primary_metric = primary_metric.lower()
        self.best_val_loss = float("inf")
        self.best_val_acc = 0.0
        self.best_val_score = float("-inf")
        self.patience_counter = 0

    def _make_loader(self, dataset: Any, shuffle: bool = True, dropedge_rate: float = 0.0) -> DataLoader:
        is_pair = hasattr(dataset, "pairs") or "pair" in self.task

        def collate_fn(samples):
            if is_pair:
                from rgssm.pair_data import collate_amr_pair_batch
                return collate_amr_pair_batch(
                    samples,
                    self.concept_vocab,
                    self.relation_vocab,
                    dropedge_rate=dropedge_rate,
                    is_regression=("regression" in self.task),
                )
            return collate_amr_batch(
                samples,
                self.concept_vocab,
                self.relation_vocab,
                dropedge_rate=dropedge_rate,
            )

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
            pin_memory=(self.device.type == "cuda"),
        )

    def train(self) -> Dict[str, Any]:
        """Execute the full pretraining or fine-tuning run with real-time console status logging."""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        steps_per_epoch = max(1, len(self.train_dataset) // self.batch_size)
        total_epochs = self.max_steps / steps_per_epoch

        log.info("=" * 68)
        log.info(f"  Training Run:     {self.task.upper()}")
        log.info(f"  Total Steps:      {self.max_steps:,d} (~{total_epochs:.1f} epochs)")
        log.info(f"  Batch Size:       {self.batch_size} ({steps_per_epoch:,d} batches/epoch)")
        log.info(f"  Dataset Samples:  {len(self.train_dataset):,d} train" + (f", {len(self.val_dataset):,d} val" if self.val_dataset else ""))
        log.info(f"  Model Parameters: {trainable_params:,d} trainable ({total_params:,d} total)")
        log.info(f"  Compute Device:   {self.device} (AMP: {self.use_amp} {self.amp_dtype})")
        log.info(f"  Peak LR:          {self.lr:.2e} (warmup: {self.warmup_steps} steps, {self.scheduler_type})")
        log.info(f"  Console Logging:  every {self.log_every} steps | Eval: every {self.eval_every} steps")
        log.info("=" * 68)

        active_dataset = self.train_dataset
        train_loader = self._make_loader(active_dataset, shuffle=True, dropedge_rate=self.dropedge)
        train_iter = iter(train_loader)
        tracker = MetricTracker()
        window_tracker = MetricTracker()

        t_start = time.time()
        last_log_time = t_start
        last_log_step = self.global_step

        while self.global_step < self.max_steps:
            # Curriculum transition: filter to sentence discourse graphs after warmup
            if (
                self.use_curriculum
                and not self._curriculum_active
                and self.global_step >= self.curriculum_warmup_steps
                and hasattr(self.train_dataset, "filter_by_node_count")
            ):
                self._curriculum_dataset = self.train_dataset.filter_by_node_count(self.curriculum_min_nodes)
                self._curriculum_active = True
                active_dataset = self._curriculum_dataset
                train_loader = self._make_loader(active_dataset, shuffle=True, dropedge_rate=self.dropedge)
                train_iter = iter(train_loader)
                log.info(
                    f"[Curriculum] Step {self.global_step}: Switched training curriculum to discourse graphs "
                    f"(>= {self.curriculum_min_nodes} nodes, {len(self._curriculum_dataset):,d} / {len(self.train_dataset):,d} graphs)"
                )

            try:
                batch = next(train_iter)
            except StopIteration:
                train_loader = self._make_loader(active_dataset, shuffle=True, dropedge_rate=self.dropedge)
                train_iter = iter(train_loader)
                batch = next(train_iter)

            # Apply denoising corruption only for pretraining
            if self.task == "denoising":
                corrupted, corruption_mask = apply_denoising_corruption(
                    batch["concept_ids"],
                    batch["padding_mask"],
                    mask_idx=self.concept_vocab.mask_idx if self.concept_vocab else 2,
                    vocab_size=len(self.concept_vocab) if self.concept_vocab else 100,
                )
                batch["concept_ids"] = corrupted
                batch["corruption_mask"] = corruption_mask
                
                # prevent morpheme leak: hide original spelling/sense where concept was replaced
                changed = corrupted != batch["target_ids"]
                for _k in ("concept_ngram_ids", "concept_ngram_lens", "concept_sense_ids"):
                    if _k in batch:
                        batch[_k][changed] = 0

            # Unfreeze backbone if threshold reached
            if (
                self.freeze_backbone_steps > 0
                and self.global_step == self.freeze_backbone_steps
                and hasattr(self.model, "backbone")
            ):
                for p in self.model.backbone.parameters():
                    p.requires_grad = True
                self.optimizer = build_optimizer(self.model, lr=self.lr * 0.5, weight_decay=self.weight_decay)
                log.info(f"[!] Unfrozen backbone at step {self.global_step} (rebuilt optimizer with lr={self.lr * 0.5:.2e})")

            metrics = train_step(
                self.model,
                batch,
                self.optimizer,
                grad_clip=self.grad_clip,
                scaler=self.scaler,
                use_amp=self.use_amp,
                amp_dtype=self.amp_dtype,
                label_smoothing=self.label_smoothing,
                use_rdrop=self.use_rdrop,
                rdrop_alpha=self.rdrop_alpha,
            )

            if self.ema is not None:
                self.ema.update(self.model)

            scale_before = self.scaler.get_scale() if self.scaler else 1.0
            if not (self.scaler and self.scaler.get_scale() < scale_before):
                self.scheduler.step()

            self.global_step += 1
            tracker.update(metrics)
            window_tracker.update(metrics)

            # Periodic console training status print
            if self.global_step == 1 or self.global_step % self.log_every == 0:
                now = time.time()
                elapsed_interval = max(now - last_log_time, 1e-4)
                steps_interval = max(self.global_step - last_log_step, 1)
                speed = steps_interval / elapsed_interval
                current_lr = self.scheduler.get_last_lr()[0]
                pct = (self.global_step / self.max_steps) * 100.0
                epoch_num = self.global_step / steps_per_epoch

                loss_val = window_tracker.get("loss")
                acc_val = window_tracker.get("accuracy")
                window_tracker.reset()

                if "classification" in self.task:
                    log.info(
                        f"[Step {self.global_step:>5d}/{self.max_steps} ({pct:>5.1f}%) | Ep {epoch_num:.2f}] "
                        f"Loss: {loss_val:.4f} | "
                        f"Acc: {acc_val * 100:>5.1f}% | "
                        f"LR: {current_lr:.2e} | "
                        f"{speed:>4.1f} steps/s"
                    )
                else:
                    log.info(
                        f"[Step {self.global_step:>5d}/{self.max_steps} ({pct:>5.1f}%) | Ep {epoch_num:.2f}] "
                        f"Loss: {loss_val:.4f} | "
                        f"Acc: {acc_val * 100:>5.1f}% | "
                        f"LR: {current_lr:.2e} | "
                        f"{speed:>4.1f} steps/s"
                    )

                last_log_time = now
                last_log_step = self.global_step
                sys.stdout.flush()
                sys.stderr.flush()

            if self.tracker and self.global_step % self.log_every == 0:
                current_lr = self.scheduler.get_last_lr()[0]
                self.tracker.log(
                    {"train/loss": metrics["loss"], "train/accuracy": metrics["accuracy"], "train/lr": current_lr},
                    step=self.global_step,
                )

            # Evaluation interval
            if self.val_dataset is not None and self.global_step % self.eval_every == 0:
                log.info(f"--- Evaluating at step {self.global_step}/{self.max_steps} on {len(self.val_dataset):,d} val graphs ---")
                val_metrics = self.evaluate()
                val_loss = val_metrics.get("loss", float("inf"))
                val_acc = val_metrics.get("accuracy", 0.0)
                val_mcc = val_metrics.get("mcc", 0.0)
                val_f1 = val_metrics.get("f1", 0.0)

                if self.primary_metric == "mcc":
                    log.info(
                        f"  -> Validation Results | Val MCC: {val_mcc:.4f} (Best: {max(self.best_val_score, val_mcc):.4f}) | "
                        f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc * 100:>5.2f}%"
                    )
                elif self.primary_metric in ("f1", "accuracy_f1"):
                    log.info(
                        f"  -> Validation Results | Val F1: {val_f1 * 100:>5.2f}% (Best: {max(self.best_val_score, val_f1) * 100:>5.2f}%) | "
                        f"Val Acc: {val_acc * 100:>5.2f}% | Val Loss: {val_loss:.4f}"
                    )
                elif self.primary_metric in ("pearson", "spearman", "pearson_spearman"):
                    val_pearson = val_metrics.get("pearson", 0.0)
                    val_spearman = val_metrics.get("spearman", 0.0)
                    log.info(
                        f"  -> Validation Results | Val Pearson: {val_pearson:.4f} (Best: {max(self.best_val_score, val_pearson):.4f}) | "
                        f"Val Spearman: {val_spearman:.4f} | Val Loss: {val_loss:.4f}"
                    )
                elif "classification" in self.task:
                    log.info(
                        f"  -> Validation Results | Val Loss: {val_loss:.4f} | "
                        f"Val Accuracy: {val_acc * 100:>5.2f}% (Best: {max(self.best_val_acc, val_acc) * 100:>5.2f}%)"
                    )
                else:
                    log.info(
                        f"  -> Validation Results | Val Loss: {val_loss:.4f} | "
                        f"Val Accuracy: {val_acc * 100:>5.2f}% (Best: {min(self.best_val_loss, val_loss):.4f})"
                    )

                if self.tracker:
                    log_dict = {"val/loss": val_loss, "val/accuracy": val_acc}
                    if "mcc" in val_metrics:
                        log_dict["val/mcc"] = val_metrics["mcc"]
                    if "f1" in val_metrics:
                        log_dict["val/f1"] = val_metrics["f1"]
                    if "pearson" in val_metrics:
                        log_dict["val/pearson"] = val_metrics["pearson"]
                        log_dict["val/spearman"] = val_metrics["spearman"]
                    self.tracker.log(log_dict, step=self.global_step)

                # Checkpoint selection logic
                is_best = False
                if self.primary_metric == "mcc":
                    if val_mcc > self.best_val_score:
                        self.best_val_score = val_mcc
                        self.best_val_acc = val_acc
                        self.best_val_loss = val_loss
                        is_best = True
                    elif val_mcc == self.best_val_score and val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        is_best = True
                elif self.primary_metric in ("f1", "accuracy_f1"):
                    if val_f1 > self.best_val_score:
                        self.best_val_score = val_f1
                        self.best_val_acc = val_acc
                        self.best_val_loss = val_loss
                        is_best = True
                    elif val_f1 == self.best_val_score and val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        is_best = True
                elif self.primary_metric in ("pearson", "spearman", "pearson_spearman"):
                    score = val_metrics.get(self.primary_metric, val_metrics.get("pearson", 0.0))
                    if score > self.best_val_score:
                        self.best_val_score = score
                        self.best_val_loss = val_loss
                        is_best = True
                    elif score == self.best_val_score and val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        is_best = True
                elif "classification" in self.task:
                    if val_acc > self.best_val_acc:
                        self.best_val_acc = val_acc
                        self.best_val_loss = val_loss
                        is_best = True
                    elif val_acc == self.best_val_acc and val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        is_best = True
                else:
                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        is_best = True

                if is_best:
                    self.patience_counter = 0
                    self.save_checkpoint("best.pt")
                    if self.primary_metric == "mcc":
                        log.info(f"  [*] Saved new best checkpoint 'best.pt' (Val MCC: {val_mcc:.4f}, Val Acc: {val_acc * 100:.2f}%)")
                    elif self.primary_metric in ("f1", "accuracy_f1"):
                        log.info(f"  [*] Saved new best checkpoint 'best.pt' (Val F1: {val_f1 * 100:.2f}%, Val Acc: {val_acc * 100:.2f}%)")
                    elif self.primary_metric in ("pearson", "spearman", "pearson_spearman"):
                        log.info(f"  [*] Saved new best checkpoint 'best.pt' (Val Pearson: {val_metrics.get('pearson', 0.0):.4f}, Loss: {val_loss:.4f})")
                    else:
                        log.info(f"  [*] Saved new best checkpoint 'best.pt' (Val Acc: {val_acc * 100:.2f}%)")
                else:
                    self.patience_counter += 1
                    log.info(f"  Early stopping counter: {self.patience_counter}/{self.patience}")
                    if self.patience_counter >= self.patience:
                        log.info(f"[!] Early stopping triggered at step {self.global_step} (patience={self.patience} reached)")
                        break
                tracker.reset()

            if self.global_step % self.save_every == 0:
                self.save_checkpoint(f"step_{self.global_step}.pt")

        self.save_checkpoint("final.pt")
        return {
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "best_val_acc": self.best_val_acc,
            "best_val_score": self.best_val_score,
            "loss": tracker.get("loss"),
            "accuracy": tracker.get("accuracy"),
        }

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """Evaluate model on the validation dataset."""
        if self.val_dataset is None:
            return {}
        
        orig_params = None
        if self.ema is not None:
            orig_params = self.ema.apply_shadow(self.model)

        val_loader = self._make_loader(self.val_dataset, shuffle=False)
        tracker = MetricTracker()
        all_preds: List[int] = []
        all_labels: List[int] = []
        try:
            for batch in val_loader:
                if self.task == "denoising":
                    corrupted, corruption_mask = apply_denoising_corruption(
                        batch["concept_ids"],
                        batch["padding_mask"],
                        mask_idx=self.concept_vocab.mask_idx if self.concept_vocab else 2,
                        vocab_size=len(self.concept_vocab) if self.concept_vocab else 100,
                    )
                    batch["concept_ids"] = corrupted
                    batch["corruption_mask"] = corruption_mask
                    
                    # prevent morpheme leak: hide original spelling/sense where concept was replaced
                    changed = corrupted != batch["target_ids"]
                    for _k in ("concept_ngram_ids", "concept_ngram_lens", "concept_sense_ids"):
                        if _k in batch:
                            batch[_k][changed] = 0

                metrics = eval_step(
                    self.model,
                    batch,
                    use_amp=self.use_amp,
                    amp_dtype=self.amp_dtype,
                )
                if "preds" in metrics and "labels" in metrics:
                    all_preds.extend(metrics["preds"])
                    all_labels.extend(metrics["labels"])
                scalar_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
                n_items = len(batch["labels"]) if "labels" in batch else len(batch.get("concept_ids", []))
                tracker.update(scalar_metrics, n=n_items)
        finally:
            if orig_params is not None and self.ema is not None:
                self.ema.restore(self.model, orig_params)

        results = tracker.compute()
        if all_preds and all_labels:
            from rgssm.evaluation import compute_mcc, compute_f1_accuracy
            if isinstance(all_labels[0], float) or "regression" in self.task:
                import numpy as np
                from scipy.stats import pearsonr, spearmanr
                p_arr = np.array(all_preds, dtype=np.float64)
                y_arr = np.array(all_labels, dtype=np.float64)
                if len(p_arr) > 2 and np.std(p_arr) > 1e-8 and np.std(y_arr) > 1e-8:
                    pr = float(pearsonr(p_arr, y_arr)[0])
                    sr = float(spearmanr(p_arr, y_arr)[0])
                else:
                    pr = 0.0
                    sr = 0.0
                results["pearson"] = pr
                results["spearman"] = sr
                results["pearson_spearman"] = (pr + sr) / 2.0
            else:
                results["mcc"] = compute_mcc(all_preds, all_labels)
                f1_dict = compute_f1_accuracy(all_preds, all_labels)
                results["f1"] = f1_dict.get("f1", 0.0)
        return results

    def save_checkpoint(self, filename: str) -> Path:
        """Save a checkpoint dictionary."""
        path = self.checkpoint_dir / filename
        # If EMA is active, save EMA weights as the primary model weights for inference
        orig_params = None
        if self.ema is not None:
            orig_params = self.ema.apply_shadow(self.model)

        checkpoint = {
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "best_val_acc": getattr(self, "best_val_acc", 0.0),
        }
        if self.ema is not None:
            checkpoint["ema_state_dict"] = self.ema.state_dict()
            if orig_params is not None:
                self.ema.restore(self.model, orig_params)

        if self.scaler:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()
        torch.save(checkpoint, path)
        log.info(f"Saved checkpoint: {path}")
        return path

    def load_checkpoint(self, path: str | Path) -> None:
        """Load a checkpoint dictionary."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.global_step = checkpoint.get("global_step", 0)
        self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        if self.scaler and "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        log.info(f"Loaded checkpoint: {path} (step {self.global_step})")
