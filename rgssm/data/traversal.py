"""
Multi-traversal generation and reentrancy analysis for AMR graphs.

Produces two complementary depth-first traversal orderings:
  - Order A: The standard PENMAN DFS traversal (parser's native order, free).
  - Order B: A reentrancy-complementary traversal that enters each reentrant
    node through a DIFFERENT parent edge than Order A used.

Also provides per-graph and corpus-level reentrancy statistics.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from rgssm.data.graph import AMRGraph
from rgssm.utils.utils import get_logger

log = get_logger(__name__)


# ===========================================================================
# Data structures for traversal results
# ===========================================================================

@dataclass
class TraversalStep:
    """A single step in a graph traversal."""
    variable: str          # Node variable visited
    concept: str           # Node concept
    parent_var: Optional[str]   # Parent in this traversal (None for root)
    edge_label: Optional[str]   # Edge label from parent (None for root)
    depth: int             # Depth in the DFS tree
    is_reentrant: bool     # Whether this node has multiple parents in the AMR graph
    visit_index: int       # Position in the traversal sequence


@dataclass
class TraversalOrder:
    """Complete traversal of an AMR graph."""
    name: str                        # "A" or "B"
    steps: List[TraversalStep]       # Ordered sequence of node visits
    entry_edges: Dict[str, Tuple[str, str]]  # var -> (parent_var, edge_label) used to enter

    @property
    def sequence(self) -> List[str]:
        """Just the variable names in traversal order."""
        return [step.variable for step in self.steps]

    @property
    def num_steps(self) -> int:
        return len(self.steps)

    def get_entry_edge(self, variable: str) -> Optional[Tuple[str, str]]:
        """Get the (parent, edge_label) used to enter a node in this traversal."""
        return self.entry_edges.get(variable)


@dataclass
class DualTraversal:
    """The pair of traversal orderings for one AMR graph."""
    graph: AMRGraph
    order_a: TraversalOrder
    order_b: TraversalOrder

    @property
    def reentrant_nodes_covered(self) -> FrozenSet[str]:
        """Reentrant nodes that are entered via different edges in A vs B."""
        covered = set()
        for var in self.graph.reentrant_nodes:
            edge_a = self.order_a.get_entry_edge(var)
            edge_b = self.order_b.get_entry_edge(var)
            if edge_a != edge_b:
                covered.add(var)
        return frozenset(covered)

    @property
    def coverage_ratio(self) -> float:
        """Fraction of reentrant nodes with different entry edges in A vs B."""
        if self.graph.num_reentrant == 0:
            return 1.0  # No reentrancy to cover
        return len(self.reentrant_nodes_covered) / self.graph.num_reentrant


# ---------------------------------------------------------------------------
# Order A: Standard PENMAN DFS traversal
# ---------------------------------------------------------------------------

def generate_order_a(graph: AMRGraph) -> TraversalOrder:
    """Generate Order A: the standard PENMAN depth-first traversal.

    This is the parser's native order — we just read it from the penman graph.
    The traversal follows the order in which triples appear in the PENMAN notation,
    which is a depth-first walk of the graph.
    """
    steps: List[TraversalStep] = []
    entry_edges: Dict[str, Tuple[str, str]] = {}
    visited: Set[str] = set()

    def _dfs(variable: str, parent_var: Optional[str], edge_label: Optional[str],
             depth: int) -> None:
        if variable not in graph.nodes:
            return
        if variable in visited:
            return

        visited.add(variable)
        node = graph.get_node(variable)

        step = TraversalStep(
            variable=variable,
            concept=node.concept,
            parent_var=parent_var,
            edge_label=edge_label,
            depth=depth,
            is_reentrant=node.is_reentrant,
            visit_index=len(steps),
        )
        steps.append(step)

        if parent_var is not None:
            entry_edges[variable] = (parent_var, edge_label)

        # Visit children in PENMAN tree order (handles inverted relations)
        for child_var, role in node.tree_children:
            _dfs(child_var, variable, role, depth + 1)

    _dfs(graph.root, None, None, 0)

    # Post-pass: ensure all graph nodes are in the traversal even on malformed inputs
    for var in graph.nodes:
        if var not in visited:
            node = graph.get_node(var)
            visited.add(var)
            step = TraversalStep(
                variable=var,
                concept=node.concept,
                parent_var=None,
                edge_label=None,
                depth=graph.distance_from_root(var) or 0,
                is_reentrant=node.is_reentrant,
                visit_index=len(steps),
            )
            steps.append(step)

    return TraversalOrder(name="A", steps=steps, entry_edges=entry_edges)


# ---------------------------------------------------------------------------
# Order B: Reentrancy-complementary DFS traversal
# ---------------------------------------------------------------------------

def generate_order_b(graph: AMRGraph, order_a: TraversalOrder) -> TraversalOrder:
    """Generate Order B: a reentrancy-complementary DFS traversal.

    For every reentrant node, Order B enters through a DIFFERENT parent edge
    than Order A used. For non-reentrant nodes, Order B may use any order
    (typically reversed children order for maximal difference).

    Algorithm:
      1. For each reentrant node, identify all parent edges.
      2. Determine which parent edge Order A used to enter each reentrant node.
      3. Choose an alternative parent edge for Order B.
      4. Run a modified DFS that respects these alternative entry constraints.
    """
    # Step 1: Build the alternative entry map for reentrant nodes
    alt_entry: Dict[str, Tuple[str, str]] = {}  # var -> (preferred_parent, edge_label)

    for var in graph.reentrant_nodes:
        a_entry = order_a.get_entry_edge(var)
        node = graph.get_node(var)

        # Find a parent edge different from what Order A used
        for parent_var, role in node.parents:
            if a_entry is None or (parent_var, role) != a_entry:
                alt_entry[var] = (parent_var, role)
                break

    # Step 2: Run a modified DFS that respects alternative entry preferences.
    #
    # The key insight: to enter a reentrant node through a different parent,
    # we need to restructure the DFS so the alternative parent is visited
    # BEFORE the original parent would reach the reentrant node.
    #
    # Strategy: run DFS from root with reversed child ordering, and at
    # each reentrant node, only allow entry from the preferred alternative parent.

    steps: List[TraversalStep] = []
    entry_edges: Dict[str, Tuple[str, str]] = {}
    visited: Set[str] = set()

    # Build a "who should enter whom" map: parent -> set of reentrant children
    # that should be entered through this parent in Order B
    preferred_parent_for: Dict[str, str] = {}  # reentrant_var -> preferred_parent_var
    for var, (pvar, _role) in alt_entry.items():
        preferred_parent_for[var] = pvar

    def _dfs_b(variable: str, parent_var: Optional[str], edge_label: Optional[str],
               depth: int) -> None:
        if variable not in graph.nodes:
            return
        if variable in visited:
            return

        # For reentrant nodes: only enter if this is the preferred parent
        if variable in preferred_parent_for:
            preferred = preferred_parent_for[variable]
            if parent_var is not None and parent_var != preferred:
                # Skip — this node should be entered from a different parent
                return

        visited.add(variable)
        node = graph.get_node(variable)

        step = TraversalStep(
            variable=variable,
            concept=node.concept,
            parent_var=parent_var,
            edge_label=edge_label,
            depth=depth,
            is_reentrant=node.is_reentrant,
            visit_index=len(steps),
        )
        steps.append(step)

        if parent_var is not None:
            entry_edges[variable] = (parent_var, edge_label)

        # Visit children in REVERSED tree order for maximal traversal difference
        children = list(node.tree_children)
        children.reverse()
        for child_var, role in children:
            _dfs_b(child_var, variable, role, depth + 1)

    _dfs_b(graph.root, None, None, 0)

    # Post-pass: any nodes not yet visited (could happen if the preferred parent
    # is not an ancestor of root in the modified traversal) get visited now
    for var in graph.nodes:
        if var not in visited:
            node = graph.get_node(var)
            parent_info = alt_entry.get(var)
            parent_v = parent_info[0] if parent_info else None
            edge_l = parent_info[1] if parent_info else None
            visited.add(var)
            step = TraversalStep(
                variable=var,
                concept=node.concept,
                parent_var=parent_v,
                edge_label=edge_l,
                depth=graph.distance_from_root(var) or 0,
                is_reentrant=node.is_reentrant,
                visit_index=len(steps),
            )
            steps.append(step)
            if parent_v is not None:
                entry_edges[var] = (parent_v, edge_l)

    return TraversalOrder(name="B", steps=steps, entry_edges=entry_edges)


# ---------------------------------------------------------------------------
# Public API: generate both orderings
# ---------------------------------------------------------------------------

def generate_dual_traversal(graph: AMRGraph) -> DualTraversal:
    """Generate both traversal orderings for an AMR graph.

    This is the main entry point for Stage 3 of the architecture.

    Args:
        graph: An AMRGraph object.

    Returns:
        A DualTraversal containing Order A and Order B.
    """
    order_a = generate_order_a(graph)
    order_b = generate_order_b(graph, order_a)

    dt = DualTraversal(graph=graph, order_a=order_a, order_b=order_b)

    if graph.num_reentrant > 0:
        log.debug(
            f"Dual traversal: {graph.num_nodes} nodes, "
            f"{graph.num_reentrant} reentrant, "
            f"coverage={dt.coverage_ratio:.2%}"
        )

    return dt


# ===========================================================================
# Reentrancy analysis
# ===========================================================================

@dataclass
class ReentrancyInfo:
    """Reentrancy metadata for a single AMR graph.

    Used by Phase 5's bias module to construct alternate-path features.
    """
    graph: AMRGraph

    # Per reentrant node: list of (parent_var, relation, hop_from_root)
    alternate_paths: Dict[str, List[Tuple[str, str, int]]] = field(default_factory=dict)
    # alternate_paths[var] = [(parent1, role1, hops1), (parent2, role2, hops2), ...]

    @classmethod
    def from_graph(cls, graph: AMRGraph) -> "ReentrancyInfo":
        """Extract reentrancy metadata from an AMR graph."""
        info = cls(graph=graph)

        for var in graph.reentrant_nodes:
            node = graph.get_node(var)
            paths = []
            for parent_var, role in node.parents:
                hop_count = graph.distance_from_root(parent_var)
                if hop_count is None:
                    hop_count = -1  # Unreachable from root (shouldn't happen)
                paths.append((parent_var, role, hop_count))
            info.alternate_paths[var] = paths

        return info

    @property
    def num_reentrant(self) -> int:
        return len(self.alternate_paths)

    def get_alternate_path_features(self, variable: str, primary_parent: Optional[str] = None
                                     ) -> Optional[Dict]:
        """Get the alternate-path feature for a reentrant node.

        Returns a dict with:
          - relation_labels: list of relation labels along the non-primary parent edge(s)
          - hop_counts: list of hop counts from root for each alternate parent
          - num_alternates: number of alternate paths

        Args:
            variable: The reentrant node's variable name.
            primary_parent: The parent used in the current traversal (to exclude).

        Returns:
            Feature dict, or None if the node is not reentrant.
        """
        if variable not in self.alternate_paths:
            return None

        paths = self.alternate_paths[variable]
        if primary_parent is not None:
            # Filter to paths NOT through the primary parent
            alt_paths = [(p, r, h) for p, r, h in paths if p != primary_parent]
        else:
            alt_paths = paths

        if not alt_paths:
            # Fallback: use all paths if filtering removed everything
            alt_paths = paths

        return {
            "relation_labels": [r for _, r, _ in alt_paths],
            "hop_counts": [h for _, _, h in alt_paths],
            "num_alternates": len(alt_paths),
        }


# ---------------------------------------------------------------------------
# Corpus-level statistics
# ---------------------------------------------------------------------------

@dataclass
class CorpusReentrancyStats:
    """Aggregated reentrancy statistics across a corpus of AMR graphs."""

    total_graphs: int = 0
    total_nodes: int = 0
    total_edges: int = 0

    # Counts by parent-degree
    nodes_with_1_parent: int = 0
    nodes_with_2_parents: int = 0
    nodes_with_3plus_parents: int = 0

    # Graph-level counts
    graphs_with_reentrancy: int = 0

    # Detailed distribution: degree -> count
    degree_distribution: Dict[int, int] = field(default_factory=Counter)

    # Per-graph reentrancy counts (for histogram)
    per_graph_reentrant_counts: List[int] = field(default_factory=list)

    def add_graph(self, graph: AMRGraph) -> None:
        """Accumulate statistics from one graph."""
        self.total_graphs += 1
        self.total_nodes += graph.num_nodes
        self.total_edges += graph.num_edges

        reentrant_count = 0
        for var, node in graph.nodes.items():
            degree = node.reentrancy_degree
            self.degree_distribution[degree] += 1

            if degree == 1:
                self.nodes_with_1_parent += 1
            elif degree == 2:
                self.nodes_with_2_parents += 1
            else:  # 3+
                self.nodes_with_3plus_parents += 1
                reentrant_count += 1

            if degree >= 2:
                reentrant_count += 1

        # Fix: only count degree >= 2 as reentrant
        reentrant_count = sum(1 for n in graph.nodes.values() if n.is_reentrant)
        self.per_graph_reentrant_counts.append(reentrant_count)

        if reentrant_count > 0:
            self.graphs_with_reentrancy += 1

    def summary(self) -> Dict:
        """Return a summary dict suitable for logging or reporting."""
        total_non_root = self.total_nodes - self.total_graphs  # roots have 0 parents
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

    def print_report(self) -> None:
        """Print a formatted reentrancy report."""
        s = self.summary()
        log.info("=" * 60)
        log.info("[bold]AMR Corpus Reentrancy Report[/bold]")
        log.info("=" * 60)
        log.info(f"  Graphs:              {s['total_graphs']}")
        log.info(f"  Total nodes:         {s['total_nodes']}")
        log.info(f"  Total edges:         {s['total_edges']}")
        log.info(f"  Graphs w/ reentrancy: {s['graphs_with_reentrancy']} ({s['pct_graphs_with_reentrancy']}%)")
        log.info("-" * 60)
        log.info(f"  Nodes w/ 1 parent:   {s['nodes_1_parent']} ({s['pct_nodes_1_parent']}%)")
        log.info(f"  Nodes w/ 2 parents:  {s['nodes_2_parents']} ({s['pct_nodes_2_parents']}%)")
        log.info(f"  Nodes w/ 3+ parents: {s['nodes_3plus_parents']} ({s['pct_nodes_3plus_parents']}%)")
        log.info("-" * 60)
        log.info(f"  Avg reentrant/graph: {s['avg_reentrant_per_graph']}")
        log.info(f"  Two orders sufficient: {s['two_orders_sufficient']}")
        log.info("=" * 60)


def compute_corpus_stats(graphs: List[AMRGraph]) -> CorpusReentrancyStats:
    """Compute reentrancy statistics across a corpus of AMR graphs.

    Args:
        graphs: List of AMRGraph objects.

    Returns:
        Aggregated CorpusReentrancyStats.
    """
    stats = CorpusReentrancyStats()
    for g in graphs:
        stats.add_graph(g)
    return stats
