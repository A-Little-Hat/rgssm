"""
Data structures, graph construction, traversal routing, datasets, and collation for RGSSM.

Includes:
  - Explicit AMRGraph data structure with multi-parent reentrancy tracking and connectivity repair
  - Dual depth-first traversals: Order A (PENMAN tree DFS) and Order B (reentrancy-complementary DFS)
  - Corpus-level reentrancy distribution statistics
  - AMR parsing, built-in sample graphs, Concept/Relation vocabularies, and PyTorch dataset
  - Unified mini-batch collation and 15% masked concept denoising corruption
"""

from __future__ import annotations

import functools
import json
import random
import re
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import networkx as nx
import penman
import torch
from penman import Graph as PenmanGraph
from penman.tree import Tree
from torch.utils.data import Dataset

from rgssm.utils import get_logger

log = get_logger(__name__)


# ===========================================================================
# AMR Graph Data Structures (Stage 2)
# ===========================================================================

@dataclass
class AMRNode:
    """A single node in an AMR graph."""
    variable: str
    concept: str
    parents: List[Tuple[str, str]] = field(default_factory=list)
    children: List[Tuple[str, str]] = field(default_factory=list)
    tree_children: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def is_reentrant(self) -> bool:
        """True if this node has multiple incoming parent edges."""
        return len(self.parents) > 1

    @property
    def reentrancy_degree(self) -> int:
        """Number of parent edges entering this node."""
        return len(self.parents)

    def add_parent(self, parent_var: str, role: str) -> None:
        self.parents.append((parent_var, role))

    def add_child(self, child_var: str, role: str) -> None:
        self.children.append((child_var, role))

    def add_tree_child(self, child_var: str, role: str) -> None:
        self.tree_children.append((child_var, role))


@dataclass
class AMRGraph:
    """Explicit representation of an AMR graph preserving all reentrancy."""
    root: str
    nodes: Dict[str, AMRNode] = field(default_factory=dict)
    sentence: Optional[str] = None
    label: Optional[int] = None
    penman_graph: Optional[PenmanGraph] = None
    penman_tree: Optional[Tree] = None
    nx_graph: Optional[nx.DiGraph] = None

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return sum(len(n.children) for n in self.nodes.values())

    @property
    def reentrant_nodes(self) -> List[str]:
        return [var for var, n in self.nodes.items() if n.is_reentrant]

    @property
    def num_reentrant(self) -> int:
        return len(self.reentrant_nodes)

    @property
    def reentrancy_ratio(self) -> float:
        """Fraction of nodes that are reentrant (0.0 for pure trees)."""
        if self.num_nodes == 0:
            return 0.0
        return self.num_reentrant / self.num_nodes

    @property
    def has_reentrancy(self) -> bool:
        return self.num_reentrant > 0

    def get_node(self, variable: str) -> AMRNode:
        return self.nodes[variable]

    def has_node(self, variable: str) -> bool:
        return variable in self.nodes

    def get_parents(self, variable: str) -> List[Tuple[str, str]]:
        """Get all (parent_var, role) tuples entering the specified node."""
        if variable in self.nodes:
            return self.nodes[variable].parents
        return []

    def get_children(self, variable: str) -> List[Tuple[str, str]]:
        """Get all (child_var, role) tuples leaving the specified node."""
        if variable in self.nodes:
            return self.nodes[variable].children
        return []

    def distance_from_root(self, variable: str) -> Optional[int]:
        """Shortest path distance from root in the directed graph."""
        if variable == self.root:
            return 0
        if self.nx_graph is None:
            self._build_networkx_graph()
        try:
            return nx.shortest_path_length(self.nx_graph, self.root, variable)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def _build_networkx_graph(self) -> None:
        g = nx.DiGraph()
        for var, node in self.nodes.items():
            g.add_node(var, concept=node.concept)
        for var, node in self.nodes.items():
            for child_var, role in node.children:
                g.add_edge(var, child_var, role=role)
        self.nx_graph = g

    @classmethod
    def from_penman_graph(cls, pg: PenmanGraph, sentence: Optional[str] = None, include_attributes: bool = True) -> AMRGraph:
        """Construct an AMRGraph from a parsed penman.Graph."""
        nodes: Dict[str, AMRNode] = {}
        for var, role, concept in pg.triples:
            if role == ":instance":
                nodes[var] = AMRNode(variable=var, concept=concept)

        attr_counter = 0
        for src, role, tgt in pg.triples:
            if role == ":instance":
                continue
            if role.endswith("-of"):
                base_role = ":" + role[1:-3]
                actual_src, actual_tgt = tgt, src
            else:
                base_role = role
                actual_src, actual_tgt = src, tgt

            if actual_src in nodes and actual_tgt in nodes:
                nodes[actual_src].add_child(actual_tgt, base_role)
                nodes[actual_tgt].add_parent(actual_src, base_role)
            elif include_attributes and actual_src in nodes and actual_tgt not in nodes:
                attr_var = f"_attr_{attr_counter}"
                attr_counter += 1
                nodes[attr_var] = AMRNode(variable=attr_var, concept=str(tgt).strip('"'))
                nodes[actual_src].add_child(attr_var, base_role)
                nodes[attr_var].add_parent(actual_src, base_role)

        root = pg.top
        if root is None or root not in nodes:
            root = next(iter(nodes)) if nodes else ""

        graph = cls(root=root, nodes=nodes, sentence=sentence, penman_graph=pg)
        graph._build_tree_children_from_penman(pg)
        graph._validate_and_ensure_connectivity()
        graph._build_networkx_graph()
        return graph

    def _validate_and_ensure_connectivity(self) -> None:
        """Guarantees weak connectivity from root for all nodes."""
        if not self.nodes or not self.root:
            return
        reachable: Set[str] = set()

        def _dfs(var: str) -> None:
            if var in reachable or var not in self.nodes:
                return
            reachable.add(var)
            for child, _ in self.nodes[var].tree_children:
                _dfs(child)
            for child, _ in self.nodes[var].children:
                _dfs(child)

        _dfs(self.root)
        unreachable = set(self.nodes.keys()) - reachable
        for unreach_var in sorted(list(unreachable)):
            self.nodes[self.root].add_tree_child(unreach_var, ":rel")
            self.nodes[self.root].add_child(unreach_var, ":rel")
            self.nodes[unreach_var].add_parent(self.root, ":rel")

    def _build_tree_children_from_penman(self, pg: PenmanGraph) -> None:
        try:
            tree = penman.parse(penman.encode(pg))
            self.penman_tree = tree

            def _walk_tree(branch) -> None:
                if isinstance(branch, tuple) and len(branch) == 2:
                    var, children = branch
                    for edge in children:
                        if isinstance(edge, tuple) and len(edge) == 2:
                            role, target = edge
                            if isinstance(target, tuple) and len(target) == 2:
                                child_var = target[0]
                                if var in self.nodes and child_var in self.nodes:
                                    self.nodes[var].add_tree_child(child_var, role)
                                _walk_tree(target)
                            elif isinstance(target, str) and target in self.nodes:
                                pass

            if hasattr(tree, "node") and tree.node:
                _walk_tree(tree.node)
        except Exception:
            for var, node in self.nodes.items():
                if not node.tree_children:
                    seen = set()
                    for child_var, role in node.children:
                        if child_var not in seen:
                            node.add_tree_child(child_var, role)
                            seen.add(child_var)

        for var, node in self.nodes.items():
            existing_tree = {c for c, _ in node.tree_children}
            for child_var, role in node.children:
                if child_var not in existing_tree and child_var.startswith("_attr_"):
                    node.add_tree_child(child_var, role)
                    existing_tree.add(child_var)

    @classmethod
    def from_penman_string(cls, amr_string: str, sentence: Optional[str] = None, include_attributes: bool = True) -> AMRGraph:
        """Parse a PENMAN string into an AMRGraph."""
        pg = penman.decode(amr_string)
        return cls.from_penman_graph(pg, sentence=sentence, include_attributes=include_attributes)


# ===========================================================================
# Multi-Traversal Generation & Reentrancy Analysis (Stage 3 & 4)
# ===========================================================================

@dataclass
class TraversalStep:
    variable: str
    concept: str
    parent_var: Optional[str]
    edge_label: Optional[str]
    depth: int
    is_reentrant: bool
    visit_index: int


@dataclass
class TraversalOrder:
    name: str
    steps: List[TraversalStep]
    entry_edges: Dict[str, Tuple[str, str]]

    @property
    def sequence(self) -> List[str]:
        return [step.variable for step in self.steps]

    @property
    def num_steps(self) -> int:
        return len(self.steps)

    def get_entry_edge(self, variable: str) -> Optional[Tuple[str, str]]:
        return self.entry_edges.get(variable)


@dataclass
class DualTraversal:
    graph: AMRGraph
    order_a: TraversalOrder
    order_b: TraversalOrder

    @property
    def reentrant_nodes_covered(self) -> FrozenSet[str]:
        covered = set()
        for var in self.graph.reentrant_nodes:
            edge_a = self.order_a.get_entry_edge(var)
            edge_b = self.order_b.get_entry_edge(var)
            if edge_a != edge_b:
                covered.add(var)
        return frozenset(covered)

    @property
    def coverage_ratio(self) -> float:
        if self.graph.num_reentrant == 0:
            return 1.0
        return len(self.reentrant_nodes_covered) / self.graph.num_reentrant


def generate_order_a(graph: AMRGraph) -> TraversalOrder:
    """Generate Order A: Standard PENMAN tree DFS traversal."""
    steps: List[TraversalStep] = []
    entry_edges: Dict[str, Tuple[str, str]] = {}
    visited: Set[str] = set()

    def _dfs(variable: str, parent_var: Optional[str], edge_label: Optional[str], depth: int) -> None:
        if variable not in graph.nodes or variable in visited:
            return
        visited.add(variable)
        node = graph.get_node(variable)
        steps.append(
            TraversalStep(
                variable=variable,
                concept=node.concept,
                parent_var=parent_var,
                edge_label=edge_label,
                depth=depth,
                is_reentrant=node.is_reentrant,
                visit_index=len(steps),
            )
        )
        if parent_var is not None:
            entry_edges[variable] = (parent_var, edge_label)
        for child_var, role in node.tree_children:
            _dfs(child_var, variable, role, depth + 1)

    _dfs(graph.root, None, None, 0)

    for var in graph.nodes:
        if var not in visited:
            node = graph.get_node(var)
            visited.add(var)
            steps.append(
                TraversalStep(
                    variable=var,
                    concept=node.concept,
                    parent_var=None,
                    edge_label=None,
                    depth=graph.distance_from_root(var) or 0,
                    is_reentrant=node.is_reentrant,
                    visit_index=len(steps),
                )
            )

    return TraversalOrder(name="A", steps=steps, entry_edges=entry_edges)


def generate_order_b(graph: AMRGraph, order_a: TraversalOrder) -> TraversalOrder:
    """Generate Order B: Reentrancy-complementary DFS traversal."""
    alt_entry: Dict[str, Tuple[str, str]] = {}
    for var in graph.reentrant_nodes:
        a_entry = order_a.get_entry_edge(var)
        node = graph.get_node(var)
        for parent_var, role in node.parents:
            if a_entry is None or (parent_var, role) != a_entry:
                alt_entry[var] = (parent_var, role)
                break

    steps: List[TraversalStep] = []
    entry_edges: Dict[str, Tuple[str, str]] = {}
    visited: Set[str] = set()

    preferred_parent_for: Dict[str, str] = {var: pvar for var, (pvar, _) in alt_entry.items()}

    def _dfs_b(variable: str, parent_var: Optional[str], edge_label: Optional[str], depth: int) -> None:
        if variable not in graph.nodes or variable in visited:
            return
        if variable in preferred_parent_for:
            preferred = preferred_parent_for[variable]
            if parent_var is not None and parent_var != preferred:
                return
        visited.add(variable)
        node = graph.get_node(variable)
        steps.append(
            TraversalStep(
                variable=variable,
                concept=node.concept,
                parent_var=parent_var,
                edge_label=edge_label,
                depth=depth,
                is_reentrant=node.is_reentrant,
                visit_index=len(steps),
            )
        )
        if parent_var is not None:
            entry_edges[variable] = (parent_var, edge_label)

        children = list(node.tree_children)
        children.reverse()
        for child_var, role in children:
            _dfs_b(child_var, variable, role, depth + 1)

    _dfs_b(graph.root, None, None, 0)

    for var in graph.nodes:
        if var not in visited:
            node = graph.get_node(var)
            pinfo = alt_entry.get(var)
            pvar = pinfo[0] if pinfo else None
            elabel = pinfo[1] if pinfo else None
            visited.add(var)
            steps.append(
                TraversalStep(
                    variable=var,
                    concept=node.concept,
                    parent_var=pvar,
                    edge_label=elabel,
                    depth=graph.distance_from_root(var) or 0,
                    is_reentrant=node.is_reentrant,
                    visit_index=len(steps),
                )
            )
            if pvar is not None:
                entry_edges[var] = (pvar, elabel)

    return TraversalOrder(name="B", steps=steps, entry_edges=entry_edges)


def generate_dual_traversal(graph: AMRGraph) -> DualTraversal:
    """Generate both Order A and Order B traversals for an AMRGraph."""
    order_a = generate_order_a(graph)
    order_b = generate_order_b(graph, order_a)
    return DualTraversal(graph=graph, order_a=order_a, order_b=order_b)


@dataclass
class ReentrancyInfo:
    """Reentrancy metadata for constructing alternate-path bias features."""
    graph: AMRGraph
    alternate_paths: Dict[str, List[Tuple[str, str, int]]] = field(default_factory=dict)

    @classmethod
    def from_graph(cls, graph: AMRGraph) -> ReentrancyInfo:
        info = cls(graph=graph)
        for var in graph.reentrant_nodes:
            node = graph.get_node(var)
            paths = []
            for parent_var, role in node.parents:
                hops = graph.distance_from_root(parent_var)
                paths.append((parent_var, role, hops if hops is not None else -1))
            info.alternate_paths[var] = paths
        return info

    @property
    def num_reentrant(self) -> int:
        return len(self.alternate_paths)

    def get_alternate_path_features(
        self,
        variable: str,
        primary_parent: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        if variable not in self.alternate_paths:
            return None
        paths = self.alternate_paths[variable]
        alt_paths = [(p, r, h) for p, r, h in paths if p != primary_parent] if primary_parent else paths
        alt_paths = alt_paths or paths
        return {
            "relation_labels": [r for _, r, _ in alt_paths],
            "hop_counts": [h for _, _, h in alt_paths],
            "num_alternates": len(alt_paths),
        }


@dataclass
class CorpusReentrancyStats:
    """Aggregated reentrancy statistics across a corpus."""
    total_graphs: int = 0
    total_nodes: int = 0
    total_edges: int = 0
    nodes_with_1_parent: int = 0
    nodes_with_2_parents: int = 0
    nodes_with_3plus_parents: int = 0
    graphs_with_reentrancy: int = 0
    degree_distribution: Dict[int, int] = field(default_factory=Counter)
    per_graph_reentrant_counts: List[int] = field(default_factory=list)

    def add_graph(self, graph: AMRGraph) -> None:
        self.total_graphs += 1
        self.total_nodes += graph.num_nodes
        self.total_edges += graph.num_edges

        for node in graph.nodes.values():
            deg = node.reentrancy_degree
            self.degree_distribution[deg] += 1
            if deg == 1:
                self.nodes_with_1_parent += 1
            elif deg == 2:
                self.nodes_with_2_parents += 1
            elif deg >= 3:
                self.nodes_with_3plus_parents += 1

        reentrant_count = sum(1 for n in graph.nodes.values() if n.is_reentrant)
        self.per_graph_reentrant_counts.append(reentrant_count)
        if reentrant_count > 0:
            self.graphs_with_reentrancy += 1

    def summary(self) -> Dict[str, Any]:
        total_with_parents = self.nodes_with_1_parent + self.nodes_with_2_parents + self.nodes_with_3plus_parents
        return {
            "total_graphs": self.total_graphs,
            "total_nodes": self.total_nodes,
            "total_edges": self.total_edges,
            "graphs_with_reentrancy": self.graphs_with_reentrancy,
            "pct_graphs_with_reentrancy": (
                round(100 * self.graphs_with_reentrancy / self.total_graphs, 2)
                if self.total_graphs > 0 else 0
            ),
            "nodes_1_parent": self.nodes_with_1_parent,
            "nodes_2_parents": self.nodes_with_2_parents,
            "nodes_3plus_parents": self.nodes_with_3plus_parents,
            "pct_nodes_1_parent": (
                round(100 * self.nodes_with_1_parent / total_with_parents, 2)
                if total_with_parents > 0 else 0
            ),
            "pct_nodes_2_parents": (
                round(100 * self.nodes_with_2_parents / total_with_parents, 2)
                if total_with_parents > 0 else 0
            ),
            "pct_nodes_3plus_parents": (
                round(100 * self.nodes_with_3plus_parents / total_with_parents, 2)
                if total_with_parents > 0 else 0
            ),
            "degree_distribution": dict(sorted(self.degree_distribution.items())),
            "avg_reentrant_per_graph": (
                round(sum(self.per_graph_reentrant_counts) / len(self.per_graph_reentrant_counts), 2)
                if self.per_graph_reentrant_counts else 0
            ),
            "two_orders_sufficient": self.nodes_with_3plus_parents == 0,
        }


def compute_corpus_stats(graphs: List[AMRGraph]) -> CorpusReentrancyStats:
    stats = CorpusReentrancyStats()
    for g in graphs:
        stats.add_graph(g)
    return stats


# ===========================================================================
# Parsing, Datasets, Vocabularies, and Collation
# ===========================================================================

def parse_amr_string(amr_string: str, sentence: Optional[str] = None, include_attributes: bool = True) -> AMRGraph:
    return AMRGraph.from_penman_string(amr_string, sentence=sentence, include_attributes=include_attributes)


def load_amr_corpus(filepath: str, include_attributes: bool = True) -> List[AMRGraph]:
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"AMR corpus path not found: {filepath}")

    if path.is_dir():
        file_list = []
        for ext in ("*.txt", "*.amr", "*.penman"):
            file_list.extend(path.rglob(ext))
        file_list = sorted(list(set(file_list)))
        if not file_list:
            raise FileNotFoundError(f"No AMR files found in: {filepath}")
    else:
        file_list = [path]

    import logging as py_logging
    import warnings

    penman_logger = py_logging.getLogger("penman")
    prev_level = penman_logger.level
    penman_logger.setLevel(py_logging.ERROR)

    graphs = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for f in file_list:
                log.info(f"Reading AMR file: {f.name}...")
                try:
                    text = f.read_text(encoding="utf-8", errors="replace")
                    penman_graphs = penman.loads(text)
                    total_in_file = len(penman_graphs)
                    log.info(f"  Parsed {total_in_file:,d} PENMAN entries. Constructing AMRGraph objects...")
                    for idx, pg in enumerate(penman_graphs):
                        sentence = next((val for key, val in pg.metadata.items() if key == "snt"), None)
                        label_str = pg.metadata.get("label")
                        if label_str is not None:
                            try:
                                label = int(label_str)
                            except ValueError:
                                try:
                                    label = float(label_str)
                                except ValueError:
                                    label = None
                        else:
                            label = None
                        try:
                            g = AMRGraph.from_penman_graph(pg, sentence=sentence, include_attributes=include_attributes)
                            g.label = label
                            graphs.append(g)
                        except Exception as e:
                            log.warning(f"Failed to parse graph in {f.name}: {e}")

                        if (idx + 1) % 20000 == 0:
                            log.info(f"  Processed {idx + 1:,d} / {total_in_file:,d} graphs...")
                except Exception as e:
                    log.warning(f"Error reading file {f}: {e}")
    finally:
        penman_logger.setLevel(prev_level)

    log.info(f"Successfully loaded {len(graphs):,d} total AMR graphs from {filepath}")
    return graphs


SAMPLE_AMR_GRAPHS = {
    "simple_no_reentrant": {
        "sentence": "The boy wants a ball.",
        "amr": "(w / want-01 :ARG0 (b / boy) :ARG1 (b2 / ball))",
    },
    "single_reentrant": {
        "sentence": "The boy wants to go.",
        "amr": "(w / want-01 :ARG0 (b / boy) :ARG1 (g / go-02 :ARG0 b))",
    },
    "double_reentrant": {
        "sentence": "The boy who the girl saw wants to go.",
        "amr": "(w / want-01 :ARG0 (b / boy :ARG1-of (s / see-01 :ARG0 (g / girl))) :ARG1 (g2 / go-02 :ARG0 b))",
    },
    "multi_reentrant": {
        "sentence": "The boy told the girl to help him.",
        "amr": "(t / tell-01 :ARG0 (b / boy) :ARG1 (h / help-01 :ARG0 (g / girl) :ARG1 b) :ARG2 g)",
    },
    "complex_reentrant": {
        "sentence": "The boy wants the girl to believe that he saw her.",
        "amr": "(w / want-01 :ARG0 (b / boy) :ARG1 (b2 / believe-01 :ARG0 (g / girl) :ARG1 (s / see-01 :ARG0 b :ARG1 g)))",
    },
}


def load_sample_graphs() -> List[AMRGraph]:
    return [parse_amr_string(data["amr"], sentence=data["sentence"]) for data in SAMPLE_AMR_GRAPHS.values()]


@dataclass
class AMRSample:
    graph: AMRGraph
    dual_traversal: DualTraversal
    reentrancy_info: ReentrancyInfo
    label: Optional[int] = None
    node_to_idx: Dict[str, int] = None  # type: ignore[assignment]
    order_a_indices: Optional[torch.Tensor] = None
    order_b_indices: Optional[torch.Tensor] = None
    order_a_relation_labels: Optional[List[Optional[str]]] = None
    order_b_relation_labels: Optional[List[Optional[str]]] = None
    order_a_depths: Optional[torch.Tensor] = None
    order_b_depths: Optional[torch.Tensor] = None
    order_a_pos: Optional[torch.Tensor] = None
    order_b_pos: Optional[torch.Tensor] = None
    reentrant_mask: Optional[torch.Tensor] = None

    # Pre-cached vocabulary and relational tensors for fast in-memory collation
    cached_concept_ids: Optional[torch.Tensor] = None
    cached_sense_ids: Optional[torch.Tensor] = None
    cached_ngram_ids: Optional[torch.Tensor] = None
    cached_ngram_lens: Optional[torch.Tensor] = None
    cached_max_k: int = 1
    cached_order_a_rel_ids: Optional[torch.Tensor] = None
    cached_order_b_rel_ids: Optional[torch.Tensor] = None
    cached_bias_num_alt: Optional[torch.Tensor] = None
    cached_bias_rel_idx: Optional[torch.Tensor] = None
    cached_bias_hop: Optional[torch.Tensor] = None
    cached_has_alt_mask: Optional[torch.Tensor] = None
    cached_adj_matrix: Optional[torch.Tensor] = None
    cached_edge_pairs: Optional[List[Tuple[int, int]]] = None

    def __post_init__(self) -> None:
        if self.node_to_idx is None:
            self.node_to_idx = {var: i for i, var in enumerate(self.graph.nodes)}
        self.order_a_indices = torch.tensor(
            [self.node_to_idx[v] for v in self.dual_traversal.order_a.sequence],
            dtype=torch.long,
        )
        self.order_b_indices = torch.tensor(
            [self.node_to_idx[v] for v in self.dual_traversal.order_b.sequence],
            dtype=torch.long,
        )
        self.order_a_relation_labels = [s.edge_label for s in self.dual_traversal.order_a.steps]
        self.order_b_relation_labels = [s.edge_label for s in self.dual_traversal.order_b.steps]
        self.order_a_depths = torch.tensor(
            [s.depth for s in self.dual_traversal.order_a.steps],
            dtype=torch.long,
        )
        self.order_b_depths = torch.tensor(
            [s.depth for s in self.dual_traversal.order_b.steps],
            dtype=torch.long,
        )
        self.order_a_pos = torch.arange(self.order_a_indices.shape[0], dtype=torch.long)
        self.order_b_pos = torch.arange(self.order_b_indices.shape[0], dtype=torch.long)
        self.reentrant_mask = torch.tensor(
            [self.graph.nodes[var].is_reentrant for var in self.graph.nodes],
            dtype=torch.bool,
        )
        # Polarity mask: True for negation attribute nodes ("-") or nodes governed by :polarity
        is_negated_list = [
            (
                self.graph.nodes[var].concept == "-"
                or any(r == ":polarity" for _, r in self.graph.nodes[var].children)
                or any(r == ":polarity" for _, r in self.graph.nodes[var].parents)
            )
            for var in self.graph.nodes
        ]
        self.polarity_mask = torch.tensor(is_negated_list, dtype=torch.bool) if is_negated_list else torch.zeros(0, dtype=torch.bool)
        self.cached_polarity_mask: Optional[torch.Tensor] = None

    def bind_vocab(self, concept_vocab: ConceptVocab, relation_vocab: RelationVocab) -> AMRSample:
        """Pre-compute and cache all vocabulary and relational tensors for fast zero-overhead collation."""
        n = self.graph.num_nodes
        node_vars = list(self.graph.nodes.keys())
        var_to_idx = self.node_to_idx

        # 1. Concept IDs and morpheme decomposition
        c_ids = []
        s_ids = []
        ng_lens = []
        ng_list = []
        for var in node_vars:
            c_str = self.graph.nodes[var].concept
            c_ids.append(concept_vocab.encode(c_str))
            s_id, ng_ids = extract_morpheme_info(c_str)
            s_ids.append(s_id)
            ng_lens.append(len(ng_ids))
            ng_list.append(ng_ids)

        self.cached_concept_ids = torch.tensor(c_ids, dtype=torch.long)
        self.cached_sense_ids = torch.tensor(s_ids, dtype=torch.long)
        self.cached_ngram_lens = torch.tensor(ng_lens, dtype=torch.long)

        max_k = max((len(ng) for ng in ng_list), default=1)
        max_k = max(max_k, 1)
        ngram_tensor = torch.zeros(n, max_k, dtype=torch.long)
        for j, ng in enumerate(ng_list):
            if len(ng) > 0:
                ngram_tensor[j, :len(ng)] = torch.tensor(ng, dtype=torch.long)
        self.cached_ngram_ids = ngram_tensor
        self.cached_max_k = max_k

        # 2. Relational step sequence IDs for dual traversals
        if self.order_a_relation_labels is not None:
            r_a_ids = [
                relation_vocab.encode(lbl) if lbl is not None else relation_vocab.encode(":root")
                for lbl in self.order_a_relation_labels
            ]
            self.cached_order_a_rel_ids = torch.tensor(r_a_ids, dtype=torch.long)
        else:
            self.cached_order_a_rel_ids = torch.zeros(
                self.order_a_indices.shape[0] if self.order_a_indices is not None else 0,
                dtype=torch.long,
            )

        if self.order_b_relation_labels is not None:
            r_b_ids = [
                relation_vocab.encode(lbl) if lbl is not None else relation_vocab.encode(":root")
                for lbl in self.order_b_relation_labels
            ]
            self.cached_order_b_rel_ids = torch.tensor(r_b_ids, dtype=torch.long)
        else:
            self.cached_order_b_rel_ids = torch.zeros(
                self.order_b_indices.shape[0] if self.order_b_indices is not None else 0,
                dtype=torch.long,
            )

        # 3. Reentrancy bias features
        bias_num_alt = torch.zeros(n, dtype=torch.long)
        bias_rel_idx = torch.zeros(n, dtype=torch.long)
        bias_hop = torch.zeros(n, dtype=torch.long)
        has_alt = [False] * n

        ri = self.reentrancy_info
        if ri is not None and hasattr(ri, "alternate_paths"):
            for j, var in enumerate(node_vars):
                if var in ri.alternate_paths:
                    paths = ri.alternate_paths[var]
                    bias_num_alt[j] = len(paths)
                    if paths:
                        has_alt[j] = True
                        _, role, hops = paths[0]
                        bias_rel_idx[j] = relation_vocab.encode(role)
                        bias_hop[j] = max(hops, 0)

        self.cached_bias_num_alt = bias_num_alt
        self.cached_bias_rel_idx = bias_rel_idx
        self.cached_bias_hop = bias_hop
        self.cached_has_alt_mask = torch.tensor(has_alt, dtype=torch.bool)

        # 4. Adjacency matrix and edge pairs
        adj_matrix = torch.zeros(n, n, dtype=torch.bool)
        edge_pairs: List[Tuple[int, int]] = []
        for j, var in enumerate(node_vars):
            node = self.graph.nodes[var]
            for child_var, _role in node.children:
                if child_var in var_to_idx:
                    ci = var_to_idx[child_var]
                    edge_pairs.append((j, ci))
                    adj_matrix[j, ci] = True
                    adj_matrix[ci, j] = True

        self.cached_adj_matrix = adj_matrix
        self.cached_edge_pairs = edge_pairs
        self.cached_polarity_mask = self.polarity_mask
        return self


class AMRDataset(Dataset):
    """PyTorch Dataset wrapping AMR graphs with dual traversals."""

    def __init__(self, graphs: List[AMRGraph]) -> None:
        self.graphs = graphs
        self.samples: List[AMRSample] = []
        for graph in self.graphs:
            dt = generate_dual_traversal(graph)
            ri = ReentrancyInfo.from_graph(graph)
            self.samples.append(AMRSample(graph=graph, dual_traversal=dt, reentrancy_info=ri, label=graph.label))
        self.concept_vocab: Optional[ConceptVocab] = None
        self.relation_vocab: Optional[RelationVocab] = None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> AMRSample:
        return self.samples[idx]

    def bind_vocab(self, concept_vocab: ConceptVocab, relation_vocab: RelationVocab) -> AMRDataset:
        """Bind vocabularies and pre-compute cached collation tensors for all samples."""
        self.concept_vocab = concept_vocab
        self.relation_vocab = relation_vocab
        for sample in self.samples:
            sample.bind_vocab(concept_vocab, relation_vocab)
        return self

    @classmethod
    def from_corpus_file(cls, filepath: str) -> AMRDataset:
        return cls(load_amr_corpus(filepath))

    @classmethod
    def from_samples(cls, use_builtin: bool = True) -> AMRDataset:
        return cls(load_sample_graphs() if use_builtin else [])

    def filter_by_node_count(self, min_nodes: int = 3) -> AMRDataset:
        """Return a new AMRDataset containing only graphs with at least min_nodes nodes."""
        filtered = AMRDataset.__new__(AMRDataset)
        matched_samples = [s for s in self.samples if s.graph.num_nodes >= min_nodes]
        if not matched_samples:
            matched_samples = list(self.samples)
        filtered.samples = matched_samples
        filtered.graphs = [s.graph for s in matched_samples]
        filtered.concept_vocab = getattr(self, "concept_vocab", None)
        filtered.relation_vocab = getattr(self, "relation_vocab", None)
        return filtered


PAD_IDX = 0
UNK_IDX = 1
MASK_IDX = 2
SPECIAL_TOKENS = ["<pad>", "<unk>", "<mask>"]


class ConceptVocab:
    """Maps concept strings to integer IDs."""

    def __init__(self) -> None:
        self._token2idx: Dict[str, int] = {}
        self._idx2token: List[str] = []
        for tok in SPECIAL_TOKENS:
            self._idx2token.append(tok)
            self._token2idx[tok] = len(self._idx2token) - 1

    @classmethod
    def from_graphs(cls, graphs: Sequence[AMRGraph], min_freq: int = 1) -> ConceptVocab:
        counter: Counter = Counter()
        for graph in graphs:
            for node in graph.nodes.values():
                counter[node.concept] += 1
        vocab = cls()
        for concept, count in sorted(counter.items()):
            if count >= min_freq and concept not in vocab._token2idx:
                vocab._token2idx[concept] = len(vocab._idx2token)
                vocab._idx2token.append(concept)
        return vocab

    def encode(self, concept: str) -> int:
        return self._token2idx.get(concept, UNK_IDX)

    def decode(self, idx: int) -> str:
        return self._idx2token[idx] if 0 <= idx < len(self._idx2token) else "<unk>"

    def __len__(self) -> int:
        return len(self._idx2token)

    def __contains__(self, concept: str) -> bool:
        return concept in self._token2idx

    @property
    def pad_idx(self) -> int:
        return PAD_IDX

    @property
    def unk_idx(self) -> int:
        return UNK_IDX

    @property
    def mask_idx(self) -> int:
        return MASK_IDX

    def save(self, path: str) -> None:
        """Save vocabulary to a JSON file."""
        data = {"tokens": self._idx2token}
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> ConceptVocab:
        """Load vocabulary from a JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        vocab = cls.__new__(cls)
        vocab._idx2token = data["tokens"]
        vocab._token2idx = {tok: i for i, tok in enumerate(vocab._idx2token)}
        return vocab


@functools.lru_cache(maxsize=65536)
def extract_morpheme_info(
    concept_str: str,
    num_ngram_buckets: int = 20000,
    max_ngrams: int = 48,
) -> Tuple[int, Tuple[int, ...]]:
    """Extract PropBank sense suffix and character n-gram bucket hashes for a concept.

    Decomposes AMR concepts (e.g. 'dispiriting-01' -> lemma 'dispiriting', sense 1;
    'captivating' -> character 3..6-grams) for zero-OOV representation.

    Returns:
        sense_id: Integer sense suffix (0 if none, or 1..127 for PropBank frame index).
        ngram_hashes: Tuple of integer bucket IDs in range [1, num_ngram_buckets - 1].
    """
    match = re.search(r"-(\d{2,3})$", concept_str)
    if match:
        sense_id = min(int(match.group(1)), 127)
        lemma = concept_str[:match.start()]
    else:
        sense_id = 0
        lemma = concept_str

    marked = f"^{lemma}$"
    L = len(marked)
    ngram_ids = []
    # Extract 3-to-6 character n-grams
    for n in range(3, min(7, L + 1)):
        for i in range(L - n + 1):
            g = marked[i : i + n]
            # CRC32 deterministic hash mapped to [1, num_ngram_buckets - 1] (0 is reserved for pad)
            h = 1 + (zlib.crc32(g.encode("utf-8")) % (num_ngram_buckets - 1))
            ngram_ids.append(h)

    if not ngram_ids:
        h = 1 + (zlib.crc32(marked.encode("utf-8")) % (num_ngram_buckets - 1))
        ngram_ids.append(h)

    return sense_id, tuple(ngram_ids[:max_ngrams])


class MorphemeConceptVocab(ConceptVocab):
    """Extended ConceptVocab that decomposes AMR concepts into base lemmas,
    PropBank sense suffixes, and character n-gram hash buckets for zero-OOV generalization.
    """

    def __init__(self, num_ngram_buckets: int = 20000, max_ngrams: int = 48) -> None:
        super().__init__()
        self.num_ngram_buckets = num_ngram_buckets
        self.max_ngrams = max_ngrams

    def extract_morphemes(self, concept: str) -> Tuple[int, Tuple[int, ...]]:
        return extract_morpheme_info(
            concept_str=concept,
            num_ngram_buckets=self.num_ngram_buckets,
            max_ngrams=self.max_ngrams,
        )


ConceptVocab.extract_morphemes = staticmethod(extract_morpheme_info)


class RelationVocab:
    """Maps relation labels to integer IDs."""

    def __init__(self) -> None:
        self._token2idx: Dict[str, int] = {"<pad>": 0, "<unk>": 1, ":root": 2}
        self._idx2token: List[str] = ["<pad>", "<unk>", ":root"]

    @classmethod
    def from_graphs(cls, graphs: Sequence[AMRGraph]) -> RelationVocab:
        vocab = cls()
        relations: set = set()
        for graph in graphs:
            for node in graph.nodes.values():
                for _, role in node.parents:
                    relations.add(role)
                for _, role in node.children:
                    relations.add(role)
        for rel in sorted(relations):
            if rel not in vocab._token2idx:
                vocab._token2idx[rel] = len(vocab._idx2token)
                vocab._idx2token.append(rel)
        return vocab

    def encode(self, relation: str) -> int:
        return self._token2idx.get(relation, 1)

    def decode(self, idx: int) -> str:
        return self._idx2token[idx] if 0 <= idx < len(self._idx2token) else "<unk>"

    def __len__(self) -> int:
        return len(self._idx2token)

    def save(self, path: str) -> None:
        """Save vocabulary to a JSON file."""
        data = {"tokens": self._idx2token}
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> RelationVocab:
        """Load vocabulary from a JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        vocab = cls.__new__(cls)
        vocab._idx2token = data["tokens"]
        vocab._token2idx = {tok: i for i, tok in enumerate(vocab._idx2token)}
        return vocab


def _collate_amr_batch_fast(
    samples: List[AMRSample],
    relation_vocab: RelationVocab,
    max_nodes: int = 512,
    dropedge_rate: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Fast-path collation using pre-computed in-memory tensors with vectorized slice copies."""
    batch_size = len(samples)
    n_max = min(max(s.graph.num_nodes for s in samples), max_nodes)
    l_a_max = max(s.order_a_indices.shape[0] for s in samples)
    l_b_max = max(s.order_b_indices.shape[0] for s in samples)

    max_k = max((getattr(s, "cached_max_k", 1) for s in samples), default=1)

    concept_ids = torch.zeros(batch_size, n_max, dtype=torch.long)
    concept_sense_ids = torch.zeros(batch_size, n_max, dtype=torch.long)
    concept_ngram_lens = torch.zeros(batch_size, n_max, dtype=torch.long)
    concept_ngram_ids = torch.zeros(batch_size, n_max, max_k, dtype=torch.long)

    order_a = torch.zeros(batch_size, l_a_max, dtype=torch.long)
    order_b = torch.zeros(batch_size, l_b_max, dtype=torch.long)
    order_a_rel = torch.zeros(batch_size, l_a_max, dtype=torch.long)
    order_b_rel = torch.zeros(batch_size, l_b_max, dtype=torch.long)
    order_a_depths = torch.zeros(batch_size, l_a_max, dtype=torch.long)
    order_b_depths = torch.zeros(batch_size, l_b_max, dtype=torch.long)
    order_a_pos = torch.zeros(batch_size, l_a_max, dtype=torch.long)
    order_b_pos = torch.zeros(batch_size, l_b_max, dtype=torch.long)

    padding_mask = torch.zeros(batch_size, n_max, dtype=torch.bool)
    reentrant_mask = torch.zeros(batch_size, n_max, dtype=torch.bool)
    polarity_mask = torch.zeros(batch_size, n_max, dtype=torch.bool)
    bias_num_alt = torch.zeros(batch_size, n_max, dtype=torch.long)
    bias_rel_idx = torch.zeros(batch_size, n_max, dtype=torch.long)
    bias_hop = torch.zeros(batch_size, n_max, dtype=torch.long)
    adj_matrix = torch.zeros(batch_size, n_max, n_max, dtype=torch.bool)

    unk_rel_id = relation_vocab.encode("<unk>")

    for i, sample in enumerate(samples):
        n = min(sample.graph.num_nodes, n_max)
        la = sample.order_a_indices.shape[0]
        lb = sample.order_b_indices.shape[0]

        # Concepts and morphemes
        if sample.cached_concept_ids is not None:
            concept_ids[i, :n] = sample.cached_concept_ids[:n]
        if sample.cached_sense_ids is not None:
            concept_sense_ids[i, :n] = sample.cached_sense_ids[:n]
        if sample.cached_ngram_lens is not None:
            concept_ngram_lens[i, :n] = sample.cached_ngram_lens[:n]
        if sample.cached_ngram_ids is not None:
            ks = min(sample.cached_ngram_ids.shape[1], max_k)
            if ks > 0:
                concept_ngram_ids[i, :n, :ks] = sample.cached_ngram_ids[:n, :ks]

        # Order A
        if n < sample.graph.num_nodes:
            order_a[i, :la] = sample.order_a_indices[:la].clamp(max=n - 1)
        else:
            order_a[i, :la] = sample.order_a_indices[:la]
        if sample.order_a_pos is not None:
            order_a_pos[i, :la] = sample.order_a_pos[:la]
        else:
            order_a_pos[i, :la] = torch.arange(la, dtype=torch.long)
        if sample.order_a_depths is not None:
            order_a_depths[i, :la] = sample.order_a_depths[:la]
        if sample.cached_order_a_rel_ids is not None:
            order_a_rel[i, :la] = sample.cached_order_a_rel_ids[:la]
            if dropedge_rate > 0.0 and la > 1:
                drop_mask = torch.rand(la) < dropedge_rate
                drop_mask[0] = False
                order_a_rel[i, :la][drop_mask] = unk_rel_id

        # Order B
        if n < sample.graph.num_nodes:
            order_b[i, :lb] = sample.order_b_indices[:lb].clamp(max=n - 1)
        else:
            order_b[i, :lb] = sample.order_b_indices[:lb]
        if sample.order_b_pos is not None:
            order_b_pos[i, :lb] = sample.order_b_pos[:lb]
        else:
            order_b_pos[i, :lb] = torch.arange(lb, dtype=torch.long)
        if sample.order_b_depths is not None:
            order_b_depths[i, :lb] = sample.order_b_depths[:lb]
        if sample.cached_order_b_rel_ids is not None:
            order_b_rel[i, :lb] = sample.cached_order_b_rel_ids[:lb]
            if dropedge_rate > 0.0 and lb > 1:
                drop_mask = torch.rand(lb) < dropedge_rate
                drop_mask[0] = False
                order_b_rel[i, :lb][drop_mask] = unk_rel_id
                order_b_rel[i, :lb][drop_mask] = unk_rel_id

        # Masks
        padding_mask[i, :n] = True
        if sample.reentrant_mask is not None:
            reentrant_mask[i, :n] = sample.reentrant_mask[:n]
        pol = getattr(sample, "cached_polarity_mask", getattr(sample, "polarity_mask", None))
        if pol is not None and len(pol) > 0:
            polarity_mask[i, :min(n, len(pol))] = pol[:min(n, len(pol))]

        # Reentrancy biases
        if sample.cached_bias_num_alt is not None:
            bias_num_alt[i, :n] = sample.cached_bias_num_alt[:n]
            bias_rel_idx[i, :n] = sample.cached_bias_rel_idx[:n]
            bias_hop[i, :n] = sample.cached_bias_hop[:n]
            if dropedge_rate > 0.0 and sample.cached_has_alt_mask is not None:
                drop_alt = (torch.rand(n) < dropedge_rate) & sample.cached_has_alt_mask[:n]
                bias_num_alt[i, :n][drop_alt] = 0
                bias_rel_idx[i, :n][drop_alt] = 0
                bias_hop[i, :n][drop_alt] = 0

        # Adjacency
        if dropedge_rate > 0.0 and sample.cached_edge_pairs:
            for u, v in sample.cached_edge_pairs:
                if u < n and v < n:
                    if random.random() >= dropedge_rate:
                        adj_matrix[i, u, v] = True
                        adj_matrix[i, v, u] = True
        elif sample.cached_adj_matrix is not None:
            adj_matrix[i, :n, :n] = sample.cached_adj_matrix[:n, :n]

    result = {
        "concept_ids": concept_ids,
        "concept_sense_ids": concept_sense_ids,
        "concept_ngram_ids": concept_ngram_ids,
        "concept_ngram_lens": concept_ngram_lens,
        "order_a_indices": order_a,
        "order_b_indices": order_b,
        "order_a_relation_ids": order_a_rel,
        "order_b_relation_ids": order_b_rel,
        "order_a_depths": order_a_depths,
        "order_b_depths": order_b_depths,
        "order_a_positions": order_a_pos,
        "order_b_positions": order_b_pos,
        "padding_mask": padding_mask,
        "reentrant_mask": reentrant_mask,
        "polarity_mask": polarity_mask,
        "bias_num_alternates": bias_num_alt,
        "bias_relation_indices": bias_rel_idx,
        "bias_hop_counts": bias_hop,
        "adjacency_matrix": adj_matrix,
        "target_ids": concept_ids.clone(),
    }

    if all(s.label is not None for s in samples):
        result["labels"] = torch.tensor([s.label for s in samples], dtype=torch.long)

    return result


def collate_amr_batch(
    samples: List[AMRSample],
    concept_vocab: ConceptVocab,
    relation_vocab: RelationVocab,
    max_nodes: int = 512,
    dropedge_rate: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Collate AMRSamples into batched tensor dictionary with optional DropEdge augmentation."""
    if not samples:
        return {}

    # Fast path: pre-computed in-memory tensors available
    if samples[0].cached_concept_ids is not None:
        return _collate_amr_batch_fast(
            samples=samples,
            relation_vocab=relation_vocab,
            max_nodes=max_nodes,
            dropedge_rate=dropedge_rate,
        )
    batch_size = len(samples)
    n_max = min(max(s.graph.num_nodes for s in samples), max_nodes)
    l_a_max = max(s.order_a_indices.shape[0] for s in samples)
    l_b_max = max(s.order_b_indices.shape[0] for s in samples)

    concept_ids = torch.zeros(batch_size, n_max, dtype=torch.long)
    concept_sense_ids = torch.zeros(batch_size, n_max, dtype=torch.long)
    concept_ngram_lens = torch.zeros(batch_size, n_max, dtype=torch.long)
    order_a = torch.zeros(batch_size, l_a_max, dtype=torch.long)
    order_b = torch.zeros(batch_size, l_b_max, dtype=torch.long)
    order_a_rel = torch.zeros(batch_size, l_a_max, dtype=torch.long)
    order_b_rel = torch.zeros(batch_size, l_b_max, dtype=torch.long)
    order_a_depths = torch.zeros(batch_size, l_a_max, dtype=torch.long)
    order_b_depths = torch.zeros(batch_size, l_b_max, dtype=torch.long)
    order_a_pos = torch.zeros(batch_size, l_a_max, dtype=torch.long)
    order_b_pos = torch.zeros(batch_size, l_b_max, dtype=torch.long)
    padding_mask = torch.zeros(batch_size, n_max, dtype=torch.bool)
    reentrant_mask = torch.zeros(batch_size, n_max, dtype=torch.bool)
    polarity_mask = torch.zeros(batch_size, n_max, dtype=torch.bool)
    bias_num_alt = torch.zeros(batch_size, n_max, dtype=torch.long)
    bias_rel_idx = torch.zeros(batch_size, n_max, dtype=torch.long)
    bias_hop = torch.zeros(batch_size, n_max, dtype=torch.long)
    adj_matrix = torch.zeros(batch_size, n_max, n_max, dtype=torch.bool)

    # First pass: collect concepts, morphemes, and determine max_k n-grams
    sample_morphemes: List[List[Tuple[int, Tuple[int, ...]]]] = []
    max_k = 1
    for sample in samples:
        n = min(sample.graph.num_nodes, n_max)
        node_vars = list(sample.graph.nodes.keys())[:n]
        m_list = []
        for var in node_vars:
            c_str = sample.graph.nodes[var].concept
            s_id, ng_ids = extract_morpheme_info(c_str)
            m_list.append((s_id, ng_ids))
            if len(ng_ids) > max_k:
                max_k = len(ng_ids)
        sample_morphemes.append(m_list)

    concept_ngram_ids = torch.zeros(batch_size, n_max, max_k, dtype=torch.long)

    for i, sample in enumerate(samples):
        n = min(sample.graph.num_nodes, n_max)
        node_vars = list(sample.graph.nodes.keys())[:n]
        var_to_idx = {v: j for j, v in enumerate(node_vars)}

        for j, var in enumerate(node_vars):
            concept_ids[i, j] = concept_vocab.encode(sample.graph.nodes[var].concept)
            s_id, ng_ids = sample_morphemes[i][j]
            concept_sense_ids[i, j] = s_id
            k = len(ng_ids)
            concept_ngram_lens[i, j] = k
            if k > 0:
                concept_ngram_ids[i, j, :k] = torch.tensor(ng_ids, dtype=torch.long)

            node = sample.graph.nodes[var]
            for child_var, _role in node.children:
                if child_var in var_to_idx:
                    ci = var_to_idx[child_var]
                    if dropedge_rate <= 0.0 or random.random() >= dropedge_rate:
                        adj_matrix[i, j, ci] = True
                        adj_matrix[i, ci, j] = True

        la = sample.order_a_indices.shape[0]
        order_a[i, :la] = sample.order_a_indices.clamp(max=n - 1)
        order_a_pos[i, :la] = torch.arange(la, dtype=torch.long)
        if sample.order_a_depths is not None:
            order_a_depths[i, :la] = sample.order_a_depths[:la]
        if sample.order_a_relation_labels is not None:
            for t, r_lbl in enumerate(sample.order_a_relation_labels[:la]):
                if dropedge_rate > 0.0 and t > 0 and random.random() < dropedge_rate:
                    order_a_rel[i, t] = relation_vocab.encode("<unk>")
                else:
                    order_a_rel[i, t] = relation_vocab.encode(r_lbl) if r_lbl is not None else relation_vocab.encode(":root")

        lb = sample.order_b_indices.shape[0]
        order_b[i, :lb] = sample.order_b_indices.clamp(max=n - 1)
        order_b_pos[i, :lb] = torch.arange(lb, dtype=torch.long)
        if sample.order_b_depths is not None:
            order_b_depths[i, :lb] = sample.order_b_depths[:lb]
        if sample.order_b_relation_labels is not None:
            for t, r_lbl in enumerate(sample.order_b_relation_labels[:lb]):
                if dropedge_rate > 0.0 and t > 0 and random.random() < dropedge_rate:
                    order_b_rel[i, t] = relation_vocab.encode("<unk>")
                else:
                    order_b_rel[i, t] = relation_vocab.encode(r_lbl) if r_lbl is not None else relation_vocab.encode(":root")

        padding_mask[i, :n] = True
        reentrant_mask[i, :n] = sample.reentrant_mask[:n]
        pol = getattr(sample, "polarity_mask", None)
        if pol is not None and len(pol) > 0:
            polarity_mask[i, :min(n, len(pol))] = pol[:min(n, len(pol))]

        ri = sample.reentrancy_info
        for j, var in enumerate(node_vars):
            if var in ri.alternate_paths:
                paths = ri.alternate_paths[var]
                if dropedge_rate > 0.0 and random.random() < dropedge_rate:
                    paths = []
                bias_num_alt[i, j] = len(paths)
                if paths:
                    _, role, hops = paths[0]
                    bias_rel_idx[i, j] = relation_vocab.encode(role)
                    bias_hop[i, j] = max(hops, 0)

    result = {
        "concept_ids": concept_ids,
        "concept_sense_ids": concept_sense_ids,
        "concept_ngram_ids": concept_ngram_ids,
        "concept_ngram_lens": concept_ngram_lens,
        "order_a_indices": order_a,
        "order_b_indices": order_b,
        "order_a_relation_ids": order_a_rel,
        "order_b_relation_ids": order_b_rel,
        "order_a_depths": order_a_depths,
        "order_b_depths": order_b_depths,
        "order_a_positions": order_a_pos,
        "order_b_positions": order_b_pos,
        "padding_mask": padding_mask,
        "reentrant_mask": reentrant_mask,
        "polarity_mask": polarity_mask,
        "bias_num_alternates": bias_num_alt,
        "bias_relation_indices": bias_rel_idx,
        "bias_hop_counts": bias_hop,
        "adjacency_matrix": adj_matrix,
        "target_ids": concept_ids.clone(),
    }

    # Add labels for classification/regression tasks (when all samples have labels)
    if all(s.label is not None for s in samples):
        is_float = any(isinstance(s.label, float) for s in samples)
        lbl_dtype = torch.float32 if is_float else torch.long
        result["labels"] = torch.tensor([s.label for s in samples], dtype=lbl_dtype)

    return result


def apply_denoising_corruption(
    concept_ids: torch.Tensor,
    padding_mask: torch.Tensor,
    mask_idx: int = MASK_IDX,
    vocab_size: int = 100,
    mask_prob: float = 0.15,
    mask_token_prob: float = 0.8,
    random_token_prob: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """15% masked concept denoising corruption for self-supervised pretraining."""
    corrupted = concept_ids.clone()
    B, N = concept_ids.shape

    valid = padding_mask & (concept_ids > MASK_IDX)
    rand_vals = torch.rand(B, N, device=concept_ids.device)
    corruption_mask = valid & (rand_vals < mask_prob)

    type_rand = torch.rand(B, N, device=concept_ids.device)
    mask_replace = corruption_mask & (type_rand < mask_token_prob)
    corrupted[mask_replace] = mask_idx

    random_replace = corruption_mask & (type_rand >= mask_token_prob) & (
        type_rand < mask_token_prob + random_token_prob
    )
    num_random = random_replace.sum().item()
    if num_random > 0:
        random_tokens = torch.randint(
            len(SPECIAL_TOKENS), vocab_size,
            (num_random,), device=concept_ids.device,
        )
        corrupted[random_replace] = random_tokens

    return corrupted, corruption_mask
