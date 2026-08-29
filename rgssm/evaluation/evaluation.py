"""
Evaluation package for RGSSM: benchmarks, profiling, and ablation study harness.

Consolidates benchmark bucketing, model evaluation, and efficiency profiling.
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
from penman.models.noop import NoOpModel
from torch.utils.data import DataLoader

from rgssm.data.pipeline import (
    ConceptVocab,
    RelationVocab,
    apply_denoising_corruption,
    collate_amr_batch,
)
from rgssm.data.pipeline import AMRDataset
from rgssm.data.graph import AMRGraph
from rgssm.utils.utils import get_logger

log = get_logger(__name__)


# ===========================================================================
# AMR Bucketed Benchmark Construction (Architecture Phase 6)
# ===========================================================================

class ReentrancyBucket(str, Enum):
    ZERO = "reentrancy_0"       # 0 reentrant nodes (pure trees)
    SINGLE = "reentrancy_1"     # exactly 1 reentrant node
    DOUBLE = "reentrancy_2"     # exactly 2 reentrant nodes
    MULTI = "reentrancy_3plus"  # 3 or more reentrant nodes


class DependencyBucket(str, Enum):
    SHORT = "dep_short"    # max diameter <= 5 hops
    MEDIUM = "dep_medium"  # max diameter 6-15 hops
    LONG = "dep_long"      # max diameter >= 16 hops


def compute_max_dependency_length(graph: AMRGraph) -> int:
    """Compute maximum shortest path length (graph diameter / max hop distance) in the graph."""
    if graph.num_nodes <= 1:
        return 0
    if graph.nx_graph is None:
        return 0

    undirected = graph.nx_graph.to_undirected()
    try:
        # If disconnected, take max over connected components
        lengths = []
        for component in nx.connected_components(undirected):
            subgraph = undirected.subgraph(component)
            if len(subgraph) > 1:
                lengths.append(nx.diameter(subgraph))
            else:
                lengths.append(0)
        return max(lengths) if lengths else 0
    except Exception:
        # Fallback: max distance from root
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
    """A collection of graphs categorized into a specific benchmark bucket."""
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
    """Container for multi-axis AMR evaluation splits."""
    all_graphs: List[AMRGraph]
    by_reentrancy: Dict[ReentrancyBucket, BenchmarkBucket] = field(default_factory=dict)
    by_dependency: Dict[DependencyBucket, BenchmarkBucket] = field(default_factory=dict)

    def get_bucket(self, name: str) -> Optional[BenchmarkBucket]:
        """Get a bucket by its string name."""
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
    """Construct a bucketed benchmark from a list of AMR graphs."""
    reentrancy_buckets: Dict[ReentrancyBucket, BenchmarkBucket] = {
        rb: BenchmarkBucket(name=rb.value, reentrancy_bucket=rb)
        for rb in ReentrancyBucket
    }
    dependency_buckets: Dict[DependencyBucket, BenchmarkBucket] = {
        db: BenchmarkBucket(name=db.value, dependency_bucket=db)
        for db in DependencyBucket
    }

    for g in graphs:
        r_bucket = classify_reentrancy(g)
        d_bucket = classify_dependency(g)

        reentrancy_buckets[r_bucket].graphs.append(g)
        dependency_buckets[d_bucket].graphs.append(g)

    bench = BucketedBenchmark(
        all_graphs=graphs,
        by_reentrancy=reentrancy_buckets,
        by_dependency=dependency_buckets,
    )

    log.info(
        f"Built BucketedBenchmark with {len(graphs)} graphs across "
        f"{len(reentrancy_buckets)} reentrancy buckets and {len(dependency_buckets)} dependency buckets."
    )
    return bench


# ===========================================================================
# Comprehensive evaluation and ablation study pipeline (Phase 8)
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
    from rgssm.training.trainer import eval_step, MetricTracker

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


# ===========================================================================
# Efficiency profiling and scaling curves (Architecture Phase 7)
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
    """Generate a synthetic AMRGraph with a specified node count and reentrancy degree.

    Creates a connected rooted graph with tree edges plus random cross-branch
    reentrant edges.
    """
    assert num_nodes >= 1, "num_nodes must be >= 1"

    triples = []
    # Root node
    triples.append(("v0", ":instance", root_concept))

    # Build a spanning tree
    for i in range(1, num_nodes):
        var = f"v{i}"
        parent_idx = max(0, int(i * 0.5))  # binary-ish tree
        parent_var = f"v{parent_idx}"
        triples.append((var, ":instance", f"concept-{i:03d}"))
        triples.append((parent_var, f":ARG{i % 4}", var))

    # Add reentrancy edges (multiple parents for a subset of nodes)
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
    """Concatenate multiple AMR graphs into a single multi-sentence document graph.

    Serves as the interim proxy for document-level scale evaluation in Phase 7.
    """
    triples = [("doc_root", ":instance", doc_root_concept)]
    var_offset = 0

    for g_idx, g in enumerate(graphs):
        var_map = {}
        for var, node in g.nodes.items():
            new_var = f"g{g_idx}_{var}"
            var_map[var] = new_var
            triples.append((new_var, ":instance", node.concept))

        # Root of this sentence attached to doc_root
        sub_root = var_map[g.root]
        triples.append(("doc_root", f":snt{g_idx + 1}", sub_root))

        # Re-add internal edges
        for var, node in g.nodes.items():
            src_var = var_map[var]
            for child_var, role in node.children:
                if child_var in var_map:
                    triples.append((src_var, role, var_map[child_var]))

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
    """Profile forward pass latency and peak memory."""
    model.eval()
    device = next(model.parameters()).device
    batch_on_device = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}

    # Warmup
    for _ in range(warmup_runs):
        _ = model(**batch_on_device)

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
            _ = model(**batch_on_device)
            end_event.record()
            torch.cuda.synchronize(device)
            elapsed = start_event.elapsed_time(end_event)
        else:
            t0 = time.perf_counter()
            _ = model(**batch_on_device)
            t1 = time.perf_counter()
            elapsed = (t1 - t0) * 1000.0  # ms

        gc.enable()
        times_ms.append(elapsed)

    mean_time = sum(times_ms) / len(times_ms)
    variance = sum((t - mean_time) ** 2 for t in times_ms) / max(len(times_ms) - 1, 1)
    std_time = variance ** 0.5

    peak_memory_mb = 0.0
    if is_cuda:
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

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
    """Profile a model across an increasing series of graph sizes."""
    results = []
    for size in graph_sizes:
        synthetic_graph = generate_synthetic_amr_graph(num_nodes=size)
        dataset = AMRDataset([synthetic_graph])
        batch = collate_amr_batch([dataset[0]], concept_vocab, relation_vocab, max_nodes=size + 10)

        res = profile_forward_pass(
            model=model,
            batch=batch,
            warmup_runs=warmup_runs,
            num_runs=num_runs,
            model_name=model_name,
        )
        results.append(res)

    return results


def compare_scaling_profiles(
    models: Dict[str, nn.Module],
    graph_sizes: List[int],
    concept_vocab: ConceptVocab,
    relation_vocab: RelationVocab,
) -> Dict[str, List[ProfileResult]]:
    """Compare multiple model architectures across graph sizes."""
    all_results = {}
    for name, model in models.items():
        log.info(f"Profiling scaling for {name} across sizes {graph_sizes}...")
        results = profile_model_scaling(
            model=model,
            graph_sizes=graph_sizes,
            concept_vocab=concept_vocab,
            relation_vocab=relation_vocab,
            model_name=name,
        )
        all_results[name] = results
    return all_results
