"""
AMR Graph representation for RGSSM.

Converts PENMAN-notation AMR strings into explicit graph objects with
full reentrancy tracking. This is Architecture Stage 2 from the proposal:
"The parser's output is kept as an explicit graph object, concepts as nodes
and relations as labeled edges, rather than flattened back into a string."

Key design decisions:
  - Reentrant nodes are kept as SINGLE nodes with multiple parents,
    never duplicated or collapsed into a tree.
  - Each node tracks all incoming edges (parents) for reentrancy analysis.
  - The graph stores both the penman.Graph object and a networkx DiGraph
    for algorithmic operations (traversals, shortest paths, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

import networkx as nx
import penman
from penman import Graph as PenmanGraph
from penman.tree import Tree

from rgssm.utils.utils import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class AMRNode:
    """A single node in an AMR graph."""
    variable: str               # e.g. "w"
    concept: str                # e.g. "want-01"
    parents: List[Tuple[str, str]] = field(default_factory=list)
    # List of (parent_variable, relation_label), e.g. [("w", ":ARG0"), ("g", ":ARG0")]
    children: List[Tuple[str, str]] = field(default_factory=list)
    # List of (child_variable, relation_label) — SEMANTIC edges
    tree_children: List[Tuple[str, str]] = field(default_factory=list)
    # List of (child_variable, edge_label) in PENMAN tree order.
    # This preserves the tree structure including inverted relations like :ARG1-of.
    # DFS traversals should follow tree_children, not semantic children.

    @property
    def is_reentrant(self) -> bool:
        """A node is reentrant if it has more than one parent edge."""
        return len(self.parents) > 1

    @property
    def reentrancy_degree(self) -> int:
        """Number of parent edges. 1 = normal, >1 = reentrant."""
        return len(self.parents)


@dataclass
class AMRGraph:
    """An explicit AMR graph with reentrancy tracking.

    This is the primary data structure for RGSSM's data pipeline.
    It wraps both a penman.Graph (for serialization) and a networkx.DiGraph
    (for graph algorithms).
    """
    # Source data
    penman_graph: PenmanGraph
    sentence: Optional[str] = None

    # Derived structures (populated by from_penman_string or from_penman_graph)
    nodes: Dict[str, AMRNode] = field(default_factory=dict)
    nx_graph: Optional[nx.DiGraph] = field(default=None, repr=False)

    # Cached properties
    _reentrant_nodes: Optional[FrozenSet[str]] = field(default=None, repr=False)

    @classmethod
    def from_penman_string(cls, amr_string: str, sentence: Optional[str] = None) -> "AMRGraph":
        """Parse a PENMAN-notation string into an AMRGraph.

        Args:
            amr_string: AMR in PENMAN notation.
            sentence: Optional source sentence.

        Returns:
            A fully constructed AMRGraph with reentrancy tracking.
        """
        pg = penman.decode(amr_string)
        return cls.from_penman_graph(pg, sentence=sentence)

    @classmethod
    def from_penman_graph(cls, pg: PenmanGraph, sentence: Optional[str] = None) -> "AMRGraph":
        """Build an AMRGraph from an existing penman.Graph object.

        This is the core constructor that:
          1. Extracts all nodes (concepts) from :instance triples
          2. Builds parent/child edge lists from relation triples
          3. Identifies reentrant nodes (multiple parents)
          4. Constructs a NetworkX DiGraph for algorithmic access
        """
        graph = cls(penman_graph=pg, sentence=sentence)
        graph._build_from_penman()
        return graph

    def _build_from_penman(self) -> None:
        """Populate nodes, edges, and the networkx graph from the penman graph."""
        pg = self.penman_graph

        # Step 1: Extract all concept nodes from :instance triples
        for src, role, tgt in pg.triples:
            if role == ":instance":
                self.nodes[src] = AMRNode(variable=src, concept=tgt if tgt is not None else "")

        # Step 2: Build SEMANTIC edge lists from relation triples
        # penman normalizes inverse relations (e.g. :ARG1-of becomes
        # (s, :ARG1, b) in the triples). These represent the true semantic
        # direction: src is semantically the parent of tgt via role.
        for src, role, tgt in pg.triples:
            if role == ":instance":
                continue

            if tgt in self.nodes:
                # Semantic edge: src --role--> tgt
                self.nodes[src].children.append((tgt, role))
                self.nodes[tgt].parents.append((src, role))

        # Step 3: Build TREE CHILDREN from the penman tree structure.
        # The penman tree preserves the original notation order including
        # inverted relations like :ARG1-of. This is what DFS traversals
        # should follow, because it represents the actual linearization
        # order the parser produced.
        self._extract_tree_children(pg)

        # Step 4: Build NetworkX DiGraph (semantic edges)
        self.nx_graph = nx.DiGraph()
        for var, node in self.nodes.items():
            self.nx_graph.add_node(var, concept=node.concept)
        for var, node in self.nodes.items():
            for child_var, role in node.children:
                self.nx_graph.add_edge(var, child_var, role=role)

        # Step 5: Validate and enforce weak connectivity
        self._validate_and_ensure_connectivity()

        # Clear cached reentrant set
        self._reentrant_nodes = None

    def _validate_and_ensure_connectivity(self) -> None:
        """Validate and enforce weak connectivity and tree reachability from root.

        Ensures that:
          1. All nodes in self.nodes are reachable from self.root via tree_children.
          2. Any disconnected components are attached to the root via fallback ':rel' edges.
        """
        if not self.nodes or not self.root:
            return

        # Find reachable nodes via tree_children starting from root
        reachable_tree: Set[str] = set()
        stack = [self.root]
        while stack:
            curr = stack.pop()
            if curr not in reachable_tree and curr in self.nodes:
                reachable_tree.add(curr)
                for child_var, _ in self.nodes[curr].tree_children:
                    if child_var not in reachable_tree:
                        stack.append(child_var)

        # Check for any unreached nodes
        unreachable = [v for v in self.nodes if v not in reachable_tree]
        if unreachable:
            log.warning(
                f"AMRGraph has {len(unreachable)} disconnected/unreachable nodes from root '{self.root}': "
                f"{unreachable}. Enforcing weak connectivity via fallback edges."
            )
            for var in unreachable:
                # Attach to root in tree structure
                self.nodes[self.root].tree_children.append((var, ":rel"))
                # Attach in semantic graph if not connected
                if self.nx_graph is not None:
                    undirected = self.nx_graph.to_undirected()
                    if not (nx.has_path(undirected, self.root, var) if var in undirected and self.root in undirected else False):
                        self.nodes[self.root].children.append((var, ":rel"))
                        self.nodes[var].parents.append((self.root, ":rel"))
                        self.nx_graph.add_edge(self.root, var, role=":rel")

    def _extract_tree_children(self, pg: PenmanGraph) -> None:
        """Extract tree-structure children from the penman tree.

        The penman tree differs from the semantic graph in how it handles
        inverted relations. For example, in:
          (b / boy :ARG1-of (s / see-01))
        The tree has b as parent of s (via :ARG1-of), even though
        semantically s is the parent of b (via :ARG1).

        DFS traversals must follow the tree structure to visit all nodes.
        """
        # Get the tree by encoding and re-parsing (penman.Graph has no .tree() method)
        try:
            encoded = penman.encode(pg)
            tree = penman.parse(encoded)
        except Exception:
            # Fallback: use semantic children as tree children
            for var, node in self.nodes.items():
                node.tree_children = list(node.children)
            return

        # Walk the penman tree to extract parent->child relationships
        def _walk_tree(node_data: Any) -> None:
            if isinstance(node_data, tuple) and len(node_data) == 2:
                var, edges = node_data
                if var in self.nodes:
                    for role, target in edges:
                        if role == '/':
                            continue
                        if isinstance(target, tuple):
                            # target is a subtree: (child_var, child_edges)
                            child_var = target[0]
                            if child_var in self.nodes:
                                self.nodes[var].tree_children.append((child_var, role))
                            _walk_tree(target)
                        elif isinstance(target, str) and target in self.nodes:
                            # target is a variable reference (reentrancy)
                            self.nodes[var].tree_children.append((target, role))

        _walk_tree(tree.node)

    @property
    def root(self) -> str:
        """The root variable of the AMR graph."""
        return self.penman_graph.top

    @property
    def num_nodes(self) -> int:
        """Total number of concept nodes."""
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        """Total number of relation edges (node-to-node only)."""
        return sum(len(n.children) for n in self.nodes.values())

    @property
    def reentrant_nodes(self) -> FrozenSet[str]:
        """Set of variable names for all reentrant nodes (>1 parent)."""
        if self._reentrant_nodes is None:
            self._reentrant_nodes = frozenset(
                var for var, node in self.nodes.items() if node.is_reentrant
            )
        return self._reentrant_nodes

    @property
    def num_reentrant(self) -> int:
        """Number of reentrant nodes."""
        return len(self.reentrant_nodes)

    @property
    def reentrancy_ratio(self) -> float:
        """Fraction of nodes that are reentrant."""
        if self.num_nodes == 0:
            return 0.0
        return self.num_reentrant / self.num_nodes

    def get_node(self, variable: str) -> AMRNode:
        """Get a node by its variable name."""
        return self.nodes[variable]

    def get_parents(self, variable: str) -> List[Tuple[str, str]]:
        """Get all (parent_variable, relation) pairs for a node."""
        return self.nodes[variable].parents

    def get_children(self, variable: str) -> List[Tuple[str, str]]:
        """Get all (child_variable, relation) pairs for a node."""
        return self.nodes[variable].children

    def hop_distance(self, source: str, target: str) -> Optional[int]:
        """Shortest path distance between two nodes (ignoring edge direction).

        Returns None if no path exists.
        """
        try:
            return nx.shortest_path_length(self.nx_graph.to_undirected(), source, target)
        except nx.NetworkXNoPath:
            return None

    def distance_from_root(self, variable: str) -> Optional[int]:
        """Shortest directed distance from the root to a given node."""
        try:
            return nx.shortest_path_length(self.nx_graph, self.root, variable)
        except nx.NetworkXNoPath:
            return None

    def summary(self) -> Dict[str, Any]:
        """Return a summary dict for logging."""
        return {
            "root": self.root,
            "num_nodes": self.num_nodes,
            "num_edges": self.num_edges,
            "num_reentrant": self.num_reentrant,
            "reentrancy_ratio": round(self.reentrancy_ratio, 4),
            "reentrant_vars": sorted(self.reentrant_nodes),
        }

    def __repr__(self) -> str:
        return (
            f"AMRGraph(root={self.root!r}, nodes={self.num_nodes}, "
            f"edges={self.num_edges}, reentrant={self.num_reentrant})"
        )
