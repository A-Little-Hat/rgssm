"""
Comprehensive evaluation and ablation study pipeline (Architecture Phase 8).

Runs all ablation stages (Stage A, Stage B, Stage C) and baseline models
against the multi-axis bucketed benchmarks, checking hypothesis predictions
(e.g., Stage C benefits concentrated in high-reentrancy buckets).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from rgssm.data.collate import (
    ConceptVocab,
    RelationVocab,
    apply_denoising_corruption,
    collate_amr_batch,
)
from rgssm.data.dataset import AMRDataset
from rgssm.evaluation.benchmark import BucketedBenchmark
from rgssm.training.metrics import MetricTracker
from rgssm.training.trainer import eval_step
from rgssm.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class EvaluationResult:
    """Outcome of evaluating one model on one benchmark bucket."""
    model_name: str
    bucket_name: str
    num_samples: int
    loss: float
    accuracy: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "bucket_name": self.bucket_name,
            "num_samples": self.num_samples,
            "loss": round(self.loss, 4),
            "accuracy": round(self.accuracy, 4),
        }


@dataclass
class AblationStudyReport:
    """Aggregated outcome of multi-model multi-bucket evaluation."""
    results: List[EvaluationResult] = field(default_factory=list)

    def get_result(self, model_name: str, bucket_name: str) -> Optional[EvaluationResult]:
        for r in self.results:
            if r.model_name == model_name and r.bucket_name == bucket_name:
                return r
        return None

    def to_markdown_table(self, metric: str = "accuracy") -> str:
        """Format results as a markdown comparison table."""
        models = sorted(list({r.model_name for r in self.results}))
        buckets = sorted(list({r.bucket_name for r in self.results}))

        lines = []
        header = "| Bucket | " + " | ".join(models) + " |"
        sep = "| --- | " + " | ".join(["---"] * len(models)) + " |"
        lines.append(header)
        lines.append(sep)

        for bucket in buckets:
            row = [bucket]
            for model in models:
                res = self.get_result(model, bucket)
                if res is not None:
                    val = getattr(res, metric, 0.0)
                    row.append(f"{val:.4f}")
                else:
                    row.append("N/A")
            lines.append("| " + " | ".join(row) + " |")

        return "\n".join(lines)

    def analyze_reentrancy_gain(self) -> Dict[str, Any]:
        """Compute relative gain of Stage C over Stage B across reentrancy tiers."""
        gain_zero = self._calc_diff("Stage_C", "Stage_B", "reentrancy_0")
        gain_single = self._calc_diff("Stage_C", "Stage_B", "reentrancy_1")
        gain_multi = self._calc_diff("Stage_C", "Stage_B", "reentrancy_3plus")

        return {
            "stage_c_delta_reentrancy_0": gain_zero,
            "stage_c_delta_reentrancy_1": gain_single,
            "stage_c_delta_reentrancy_3plus": gain_multi,
            "hypothesis_supported": (gain_multi or 0.0) >= (gain_zero or 0.0),
        }

    def _calc_diff(self, model_a: str, model_b: str, bucket: str) -> Optional[float]:
        ra = self.get_result(model_a, bucket)
        rb = self.get_result(model_b, bucket)
        if ra and rb:
            return round(ra.accuracy - rb.accuracy, 4)
        return None


@torch.no_grad()
def evaluate_model_on_dataset(
    model: nn.Module,
    dataset: AMRDataset,
    concept_vocab: ConceptVocab,
    relation_vocab: RelationVocab,
    batch_size: int = 16,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Evaluate a model on a dataset, computing loss and accuracy."""
    if len(dataset) == 0:
        return {"loss": 0.0, "accuracy": 0.0}

    if device is None:
        device = next(model.parameters()).device
    model.eval()

    def collate_fn(samples):
        return collate_amr_batch(samples, concept_vocab, relation_vocab)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    tracker = MetricTracker()
    for batch in loader:
        corrupted, corruption_mask = apply_denoising_corruption(
            batch["concept_ids"],
            batch["padding_mask"],
            mask_idx=concept_vocab.mask_idx,
            vocab_size=len(concept_vocab),
        )
        batch["concept_ids"] = corrupted
        batch["corruption_mask"] = corruption_mask

        metrics = eval_step(model, batch)
        tracker.update(metrics, n=len(batch["concept_ids"]))

    return tracker.compute()


def evaluate_model_on_benchmark(
    model: nn.Module,
    benchmark: BucketedBenchmark,
    concept_vocab: ConceptVocab,
    relation_vocab: RelationVocab,
    model_name: str = "model",
    batch_size: int = 16,
) -> List[EvaluationResult]:
    """Evaluate a single model across all buckets of a benchmark."""
    results = []

    # Evaluate across reentrancy buckets
    for r_type, bucket in benchmark.by_reentrancy.items():
        if bucket.num_graphs > 0:
            dataset = bucket.to_dataset()
            metrics = evaluate_model_on_dataset(
                model=model,
                dataset=dataset,
                concept_vocab=concept_vocab,
                relation_vocab=relation_vocab,
                batch_size=batch_size,
            )
            results.append(
                EvaluationResult(
                    model_name=model_name,
                    bucket_name=bucket.name,
                    num_samples=bucket.num_graphs,
                    loss=metrics["loss"],
                    accuracy=metrics["accuracy"],
                )
            )

    # Evaluate across dependency length buckets
    for d_type, bucket in benchmark.by_dependency.items():
        if bucket.num_graphs > 0:
            dataset = bucket.to_dataset()
            metrics = evaluate_model_on_dataset(
                model=model,
                dataset=dataset,
                concept_vocab=concept_vocab,
                relation_vocab=relation_vocab,
                batch_size=batch_size,
            )
            results.append(
                EvaluationResult(
                    model_name=model_name,
                    bucket_name=bucket.name,
                    num_samples=bucket.num_graphs,
                    loss=metrics["loss"],
                    accuracy=metrics["accuracy"],
                )
            )

    return results


def run_full_ablation_study(
    models: Dict[str, nn.Module],
    benchmark: BucketedBenchmark,
    concept_vocab: ConceptVocab,
    relation_vocab: RelationVocab,
    batch_size: int = 16,
) -> AblationStudyReport:
    """Run evaluation for all given models across all benchmark buckets."""
    all_results = []
    for model_name, model in models.items():
        log.info(f"Evaluating {model_name} on benchmark...")
        model_results = evaluate_model_on_benchmark(
            model=model,
            benchmark=benchmark,
            concept_vocab=concept_vocab,
            relation_vocab=relation_vocab,
            model_name=model_name,
            batch_size=batch_size,
        )
        all_results.extend(model_results)

    return AblationStudyReport(results=all_results)
