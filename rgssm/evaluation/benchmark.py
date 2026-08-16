"""
AMR Bucketed Benchmark Construction (Architecture Phase 6).

Buckets AMR graphs along two orthogonal axes:
  1. Reentrancy count: 0 (tree-like), 1, 2, 3+ (heavy reentrancy)
  2. Maximum dependency length: Short (<=5), Medium (6-15), Long (16+)

Allows isolating the contribution of Stage C (sparse reentrancy bias) and
evaluating long-range dependency capabilities across graph scales.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from rgssm.data.dataset import AMRDataset
from rgssm.data.graph import AMRGraph
from rgssm.utils.logging import get_logger

log = get_logger(__name__)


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
