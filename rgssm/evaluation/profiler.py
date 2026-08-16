"""
Efficiency profiling and scaling curves (Architecture Phase 7).

Instruments RGSSM models and baselines (GNN, Graph Transformer) with:
  1. Wall-clock forward pass timing (CUDA events or high-res timer)
  2. Peak memory profiling
  3. Synthetic graph scaling generator (single sentence -> concatenated document scale)
  4. Multi-model scaling comparison report generator
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import penman
import torch
import torch.nn as nn
from penman import Graph as PenmanGraph
from penman.models.noop import NoOpModel

from rgssm.data.collate import ConceptVocab, RelationVocab, collate_amr_batch
from rgssm.data.dataset import AMRDataset
from rgssm.data.graph import AMRGraph
from rgssm.utils.logging import get_logger

log = get_logger(__name__)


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
