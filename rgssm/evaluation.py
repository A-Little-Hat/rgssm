"""
Evaluation suite for RGSSM: bucketed benchmarks, ablation studies, and efficiency profiling.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import penman
import torch
import torch.nn as nn
from penman import Graph as PenmanGraph
from torch.utils.data import DataLoader

from rgssm.data import (
    AMRDataset,
    AMRGraph,
    ConceptVocab,
    RelationVocab,
    apply_denoising_corruption,
    collate_amr_batch,
)
from rgssm.utils import get_logger

log = get_logger(__name__)


# ===========================================================================
# AMR Bucketed Benchmark Construction (Stage 6)
# ===========================================================================

class ReentrancyBucket(str, Enum):
    ZERO = "reentrancy_0"
    SINGLE = "reentrancy_1"
    DOUBLE = "reentrancy_2"
    MULTI = "reentrancy_3plus"


class DependencyBucket(str, Enum):
    SHORT = "dep_short"
    MEDIUM = "dep_medium"
    LONG = "dep_long"


def compute_max_dependency_length(graph: AMRGraph) -> int:
    """Compute maximum shortest path length (diameter) in the graph."""
    if graph.num_nodes <= 1 or graph.nx_graph is None:
        return 0
    undirected = graph.nx_graph.to_undirected()
    try:
        lengths = []
        for component in nx.connected_components(undirected):
            subgraph = undirected.subgraph(component)
            lengths.append(nx.diameter(subgraph) if len(subgraph) > 1 else 0)
        return max(lengths) if lengths else 0
    except Exception:
        dists = [graph.distance_from_root(var) or 0 for var in graph.nodes]
        return max(dists) if dists else 0


def classify_reentrancy(graph: AMRGraph) -> ReentrancyBucket:
    num_reentrant = graph.num_reentrant
    if num_reentrant == 0:
        return ReentrancyBucket.ZERO
    elif num_reentrant == 1:
        return ReentrancyBucket.SINGLE
    elif num_reentrant == 2:
        return ReentrancyBucket.DOUBLE
    else:
        return ReentrancyBucket.MULTI


def classify_dependency(graph: AMRGraph) -> DependencyBucket:
    max_dep = compute_max_dependency_length(graph)
    if max_dep <= 5:
        return DependencyBucket.SHORT
    elif max_dep <= 15:
        return DependencyBucket.MEDIUM
    else:
        return DependencyBucket.LONG


@dataclass
class BenchmarkBucket:
    """Collection of graphs categorized into a specific benchmark bucket."""
    name: str
    graphs: List[AMRGraph] = field(default_factory=list)
    reentrancy_bucket: Optional[ReentrancyBucket] = None
    dependency_bucket: Optional[DependencyBucket] = None

    @property
    def num_graphs(self) -> int:
        return len(self.graphs)

    def to_dataset(self) -> AMRDataset:
        return AMRDataset(self.graphs)

    def summary(self) -> Dict[str, Any]:
        if not self.graphs:
            return {"name": self.name, "count": 0, "avg_nodes": 0.0, "avg_reentrant": 0.0}
        total_nodes = sum(g.num_nodes for g in self.graphs)
        total_reentrant = sum(g.num_reentrant for g in self.graphs)
        return {
            "name": self.name,
            "count": len(self.graphs),
            "avg_nodes": round(total_nodes / len(self.graphs), 2),
            "avg_reentrant": round(total_reentrant / len(self.graphs), 2),
        }


@dataclass
class BucketedBenchmark:
    """Multi-axis AMR evaluation splits container."""
    all_graphs: List[AMRGraph]
    by_reentrancy: Dict[ReentrancyBucket, BenchmarkBucket] = field(default_factory=dict)
    by_dependency: Dict[DependencyBucket, BenchmarkBucket] = field(default_factory=dict)

    def get_bucket(self, name: str) -> Optional[BenchmarkBucket]:
        for b in self.by_reentrancy.values():
            if b.name == name or b.reentrancy_bucket == name:
                return b
        for b in self.by_dependency.values():
            if b.name == name or b.dependency_bucket == name:
                return b
        return None

    @classmethod
    def from_graphs(cls, graphs: List[AMRGraph]) -> BucketedBenchmark:
        return build_bucketed_benchmark(graphs)

    def summary(self) -> Dict[str, Any]:
        return {
            "total_graphs": len(self.all_graphs),
            "reentrancy_buckets": {k.value: b.summary() for k, b in self.by_reentrancy.items()},
            "dependency_buckets": {k.value: b.summary() for k, b in self.by_dependency.items()},
        }


def build_bucketed_benchmark(graphs: List[AMRGraph]) -> BucketedBenchmark:
    """Partition graphs into multi-axis evaluation buckets."""
    reentrancy_buckets = {rb: BenchmarkBucket(name=rb.value, reentrancy_bucket=rb) for rb in ReentrancyBucket}
    dependency_buckets = {db: BenchmarkBucket(name=db.value, dependency_bucket=db) for db in DependencyBucket}

    for g in graphs:
        reentrancy_buckets[classify_reentrancy(g)].graphs.append(g)
        dependency_buckets[classify_dependency(g)].graphs.append(g)

    return BucketedBenchmark(
        all_graphs=graphs,
        by_reentrancy=reentrancy_buckets,
        by_dependency=dependency_buckets,
    )


# ===========================================================================
# Multi-Model Ablation Study Pipeline (Stage 8)
# ===========================================================================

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
        models = sorted(list({r.model_name for r in self.results}))
        buckets = sorted(list({r.bucket_name for r in self.results}))

        lines = [
            "| Bucket | " + " | ".join(models) + " |",
            "| --- | " + " | ".join(["---"] * len(models)) + " |",
        ]
        for bucket in buckets:
            row = [bucket]
            for model in models:
                res = self.get_result(model, bucket)
                row.append(f"{getattr(res, metric, 0.0):.4f}" if res is not None else "N/A")
            lines.append("| " + " | ".join(row) + " |")

        return "\n".join(lines)

    def analyze_reentrancy_gain(self) -> Dict[str, Any]:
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
        return round(ra.accuracy - rb.accuracy, 4) if (ra and rb) else None


@torch.no_grad()
def evaluate_model_on_dataset(
    model: nn.Module,
    dataset: AMRDataset,
    concept_vocab: ConceptVocab,
    relation_vocab: RelationVocab,
    batch_size: int = 16,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Evaluate a model on a dataset."""
    from rgssm.training import MetricTracker, eval_step

    if len(dataset) == 0:
        return {"loss": 0.0, "accuracy": 0.0}

    if device is None:
        device = next(model.parameters()).device
    model.eval()

    if hasattr(dataset, "bind_vocab") and getattr(dataset, "concept_vocab", None) is None:
        dataset.bind_vocab(concept_vocab, relation_vocab)

    def collate_fn(samples):
        return collate_amr_batch(samples, concept_vocab, relation_vocab)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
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
    """Evaluate a single model across all benchmark buckets."""
    results = []
    for bucket in list(benchmark.by_reentrancy.values()) + list(benchmark.by_dependency.values()):
        if bucket.num_graphs > 0:
            metrics = evaluate_model_on_dataset(
                model=model,
                dataset=bucket.to_dataset(),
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
    """Run full ablation evaluation for multiple models across all buckets."""
    all_results = []
    for model_name, model in models.items():
        log.info(f"Evaluating {model_name} on benchmark...")
        all_results.extend(
            evaluate_model_on_benchmark(
                model=model,
                benchmark=benchmark,
                concept_vocab=concept_vocab,
                relation_vocab=relation_vocab,
                model_name=model_name,
                batch_size=batch_size,
            )
        )
    return AblationStudyReport(results=all_results)


# ===========================================================================
# Efficiency Profiling & Scaling Sweep (Stage 7)
# ===========================================================================

@dataclass
class ProfileResult:
    """Measurement outcome for a single model at a given input size."""
    model_name: str
    num_nodes: int
    mean_time_ms: float
    std_time_ms: float
    peak_memory_mb: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "num_nodes": self.num_nodes,
            "mean_time_ms": round(self.mean_time_ms, 3),
            "std_time_ms": round(self.std_time_ms, 3),
            "peak_memory_mb": round(self.peak_memory_mb, 2),
        }


def generate_synthetic_amr_graph(
    num_nodes: int,
    reentrancy_ratio: float = 0.2,
    root_concept: str = "root-01",
) -> AMRGraph:
    """Generate a synthetic AMRGraph with specified size and reentrancy."""
    assert num_nodes >= 1, "num_nodes must be >= 1"
    triples = [("v0", ":instance", root_concept)]

    for i in range(1, num_nodes):
        var = f"v{i}"
        parent_var = f"v{max(0, int(i * 0.5))}"
        triples.append((var, ":instance", f"concept-{i:03d}"))
        triples.append((parent_var, f":ARG{i % 4}", var))

    num_reentrant = int(num_nodes * reentrancy_ratio)
    for k in range(num_reentrant):
        target_idx = (k * 2 + 1) % num_nodes
        if target_idx == 0:
            target_idx = 1
        alt_parent_idx = (target_idx + 3) % num_nodes
        if alt_parent_idx != target_idx:
            triples.append((f"v{alt_parent_idx}", f":ARG{k % 3}", f"v{target_idx}"))

    pg = PenmanGraph(triples=triples, top="v0")
    return AMRGraph.from_penman_graph(pg)


def concatenate_amr_graphs(graphs: List[AMRGraph], doc_root_concept: str = "document") -> AMRGraph:
    """Concatenate multiple AMR graphs into a document graph."""
    triples = [("doc_root", ":instance", doc_root_concept)]
    for g_idx, g in enumerate(graphs):
        var_map = {var: f"g{g_idx}_{var}" for var in g.nodes}
        for var, node in g.nodes.items():
            triples.append((var_map[var], ":instance", node.concept))
        triples.append(("doc_root", f":snt{g_idx + 1}", var_map[g.root]))
        for var, node in g.nodes.items():
            for child_var, role in node.children:
                if child_var in var_map:
                    triples.append((var_map[var], role, var_map[child_var]))

    pg = PenmanGraph(triples=triples, top="doc_root")
    return AMRGraph.from_penman_graph(pg)


@torch.no_grad()
def profile_forward_pass(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    warmup_runs: int = 5,
    num_runs: int = 20,
    model_name: str = "model",
) -> ProfileResult:
    """Profile forward pass wall-clock latency and peak GPU memory."""
    model.eval()
    device = next(model.parameters()).device
    batch_dev = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}

    for _ in range(warmup_runs):
        _ = model(**batch_dev)

    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    times_ms = []
    for _ in range(num_runs):
        gc.disable()
        if is_cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            _ = model(**batch_dev)
            end_event.record()
            torch.cuda.synchronize(device)
            elapsed = start_event.elapsed_time(end_event)
        else:
            t0 = time.perf_counter()
            _ = model(**batch_dev)
            t1 = time.perf_counter()
            elapsed = (t1 - t0) * 1000.0
        gc.enable()
        times_ms.append(elapsed)

    mean_time = sum(times_ms) / len(times_ms)
    variance = sum((t - mean_time) ** 2 for t in times_ms) / max(len(times_ms) - 1, 1)
    std_time = variance ** 0.5

    peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if is_cuda else 0.0
    n_nodes = batch["concept_ids"].shape[1]

    return ProfileResult(
        model_name=model_name,
        num_nodes=n_nodes,
        mean_time_ms=mean_time,
        std_time_ms=std_time,
        peak_memory_mb=peak_memory_mb,
    )


def profile_model_scaling(
    model: nn.Module,
    graph_sizes: List[int],
    concept_vocab: ConceptVocab,
    relation_vocab: RelationVocab,
    model_name: str = "model",
    warmup_runs: int = 3,
    num_runs: int = 10,
) -> List[ProfileResult]:
    results = []
    for size in graph_sizes:
        synthetic_graph = generate_synthetic_amr_graph(num_nodes=size)
        dataset = AMRDataset([synthetic_graph])
        batch = collate_amr_batch([dataset[0]], concept_vocab, relation_vocab, max_nodes=size + 10)
        results.append(
            profile_forward_pass(
                model=model,
                batch=batch,
                warmup_runs=warmup_runs,
                num_runs=num_runs,
                model_name=model_name,
            )
        )
    return results


def compare_scaling_profiles(
    models: Dict[str, nn.Module],
    graph_sizes: List[int],
    concept_vocab: ConceptVocab,
    relation_vocab: RelationVocab,
) -> Dict[str, List[ProfileResult]]:
    all_results = {}
    for name, model in models.items():
        log.info(f"Profiling scaling for {name} across sizes {graph_sizes}...")
        all_results[name] = profile_model_scaling(
            model=model,
            graph_sizes=graph_sizes,
            concept_vocab=concept_vocab,
            relation_vocab=relation_vocab,
            model_name=name,
        )
    return all_results


# ===========================================================================
# GLUE Benchmark Task Evaluation Metrics
# ===========================================================================

def compute_mcc(preds: List[int], labels: List[int]) -> float:
    """Compute Matthews Correlation Coefficient (MCC) for binary classification (CoLA)."""
    try:
        from sklearn.metrics import matthews_corrcoef
        return float(matthews_corrcoef(labels, preds))
    except Exception:
        # Pure numpy fallback
        import numpy as np
        p = np.array(preds, dtype=np.int32)
        y = np.array(labels, dtype=np.int32)
        tp = np.sum((p == 1) & (y == 1))
        tn = np.sum((p == 0) & (y == 0))
        fp = np.sum((p == 1) & (y == 0))
        fn = np.sum((p == 0) & (y == 1))
        denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        if denom == 0:
            return 0.0
        return float((tp * tn - fp * fn) / denom)


def compute_f1_accuracy(preds: List[int], labels: List[int]) -> Dict[str, float]:
    """Compute Accuracy and F1-score for binary sentence-pair classification (MRPC)."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, average="binary", zero_division=0)),
        "precision": float(precision_score(labels, preds, average="binary", zero_division=0)),
        "recall": float(recall_score(labels, preds, average="binary", zero_division=0)),
    }


def compute_pearson_spearman(preds: List[float], labels: List[float]) -> Dict[str, float]:
    """Compute Pearson r and Spearman rho for continuous semantic similarity (STS-B)."""
    from scipy.stats import pearsonr, spearmanr
    p_corr, _ = pearsonr(preds, labels)
    s_corr, _ = spearmanr(preds, labels)
    return {
        "pearson": float(p_corr),
        "spearman": float(s_corr),
    }

