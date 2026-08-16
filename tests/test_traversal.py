"""
Tests for Phase 2: Graph construction, traversal, and reentrancy analysis.

These tests verify the core data pipeline that all later phases depend on.
They use hand-checked AMR examples to confirm:
  1. Graph construction preserves reentrancy
  2. Order A produces a valid DFS traversal
  3. Order B enters reentrant nodes through different parent edges
  4. Reentrancy statistics are computed correctly
"""

from __future__ import annotations

import pytest

from rgssm.data.amr_parser import SAMPLE_AMR_GRAPHS, load_sample_graphs, parse_amr_string
from rgssm.data.graph import AMRGraph
from rgssm.data.reentrancy import (
    CorpusReentrancyStats,
    ReentrancyInfo,
    compute_corpus_stats,
)
from rgssm.data.traversal import (
    generate_dual_traversal,
    generate_order_a,
    generate_order_b,
)


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def simple_graph() -> AMRGraph:
    """'The boy wants a ball.' — no reentrancy."""
    return parse_amr_string(SAMPLE_AMR_GRAPHS["simple_no_reentrant"]["amr"])


@pytest.fixture
def reentrant_graph() -> AMRGraph:
    """'The boy wants to go.' — 'boy' is ARG0 of both want-01 and go-02."""
    return parse_amr_string(SAMPLE_AMR_GRAPHS["single_reentrant"]["amr"])


@pytest.fixture
def multi_reentrant_graph() -> AMRGraph:
    """'The boy told the girl to help him.' — both 'boy' and 'girl' are reentrant."""
    return parse_amr_string(SAMPLE_AMR_GRAPHS["multi_reentrant"]["amr"])


@pytest.fixture
def complex_graph() -> AMRGraph:
    """'The boy wants the girl to believe that he saw her.' — complex reentrancy."""
    return parse_amr_string(SAMPLE_AMR_GRAPHS["complex_reentrant"]["amr"])


# ── Test: Graph Construction ────────────────────────────────────────────────

class TestGraphConstruction:
    """Tests for AMR graph construction (Stage 2)."""

    def test_simple_graph_structure(self, simple_graph: AMRGraph):
        """Simple graph has correct nodes and no reentrancy."""
        g = simple_graph
        assert g.num_nodes == 3  # want-01, boy, ball
        assert g.root == "w"
        assert g.num_reentrant == 0
        assert g.reentrancy_ratio == 0.0

    def test_reentrant_graph_identifies_reentrancy(self, reentrant_graph: AMRGraph):
        """'boy' (b) should be identified as reentrant."""
        g = reentrant_graph
        assert g.num_nodes == 3  # want-01, boy, go-02
        assert g.num_reentrant == 1
        assert "b" in g.reentrant_nodes
        assert g.nodes["b"].is_reentrant
        assert g.nodes["b"].reentrancy_degree == 2

    def test_reentrant_node_has_multiple_parents(self, reentrant_graph: AMRGraph):
        """Reentrant node 'b' has two parent edges: from w and from g."""
        g = reentrant_graph
        parents = g.get_parents("b")
        parent_vars = {p[0] for p in parents}
        assert parent_vars == {"w", "g"}

    def test_multi_reentrant_graph(self, multi_reentrant_graph: AMRGraph):
        """Both 'boy' and 'girl' should be reentrant."""
        g = multi_reentrant_graph
        assert g.num_reentrant == 2
        assert "b" in g.reentrant_nodes  # boy
        assert "g" in g.reentrant_nodes  # girl

    def test_complex_graph_reentrancy(self, complex_graph: AMRGraph):
        """Complex graph should identify both 'boy' and 'girl' as reentrant."""
        g = complex_graph
        assert "b" in g.reentrant_nodes
        assert "g" in g.reentrant_nodes

    def test_networkx_graph_consistent(self, reentrant_graph: AMRGraph):
        """NetworkX graph should have same node/edge counts."""
        g = reentrant_graph
        assert g.nx_graph is not None
        assert g.nx_graph.number_of_nodes() == g.num_nodes
        assert g.nx_graph.number_of_edges() == g.num_edges

    def test_hop_distance(self, reentrant_graph: AMRGraph):
        """Hop distances should be correct."""
        g = reentrant_graph
        assert g.distance_from_root("w") == 0
        assert g.distance_from_root("b") == 1
        assert g.distance_from_root("g") == 1


# ── Test: Order A ───────────────────────────────────────────────────────────

class TestOrderA:
    """Tests for Order A (standard PENMAN DFS traversal)."""

    def test_visits_all_nodes(self, reentrant_graph: AMRGraph):
        """Order A visits every node exactly once."""
        order_a = generate_order_a(reentrant_graph)
        visited = set(order_a.sequence)
        assert visited == set(reentrant_graph.nodes.keys())
        assert len(order_a.sequence) == reentrant_graph.num_nodes

    def test_starts_at_root(self, reentrant_graph: AMRGraph):
        """Order A starts at the graph root."""
        order_a = generate_order_a(reentrant_graph)
        assert order_a.steps[0].variable == reentrant_graph.root

    def test_root_has_no_parent(self, reentrant_graph: AMRGraph):
        """Root node has no parent in the traversal."""
        order_a = generate_order_a(reentrant_graph)
        root_step = order_a.steps[0]
        assert root_step.parent_var is None
        assert root_step.edge_label is None
        assert root_step.depth == 0

    def test_entry_edges_recorded(self, reentrant_graph: AMRGraph):
        """Entry edges are recorded for non-root nodes."""
        order_a = generate_order_a(reentrant_graph)
        # 'b' and 'g' should both have entry edges
        assert "b" in order_a.entry_edges or "g" in order_a.entry_edges

    def test_simple_graph_order(self, simple_graph: AMRGraph):
        """Simple graph with no reentrancy should have straightforward order."""
        order_a = generate_order_a(simple_graph)
        assert order_a.num_steps == 3
        assert order_a.steps[0].variable == "w"  # root first


# ── Test: Order B ───────────────────────────────────────────────────────────

class TestOrderB:
    """Tests for Order B (reentrancy-complementary traversal)."""

    def test_visits_all_nodes(self, reentrant_graph: AMRGraph):
        """Order B visits every node exactly once."""
        order_a = generate_order_a(reentrant_graph)
        order_b = generate_order_b(reentrant_graph, order_a)
        visited = set(order_b.sequence)
        assert visited == set(reentrant_graph.nodes.keys())

    def test_different_entry_for_reentrant(self, reentrant_graph: AMRGraph):
        """Order B enters reentrant node 'b' through a DIFFERENT parent than Order A."""
        order_a = generate_order_a(reentrant_graph)
        order_b = generate_order_b(reentrant_graph, order_a)

        entry_a = order_a.get_entry_edge("b")
        entry_b = order_b.get_entry_edge("b")

        # Both should exist and be different
        assert entry_a is not None
        assert entry_b is not None
        assert entry_a != entry_b, (
            f"Order B should use a different entry edge for reentrant node 'b'. "
            f"A={entry_a}, B={entry_b}"
        )

    def test_starts_at_root(self, reentrant_graph: AMRGraph):
        """Order B also starts at the root."""
        order_a = generate_order_a(reentrant_graph)
        order_b = generate_order_b(reentrant_graph, order_a)
        assert order_b.steps[0].variable == reentrant_graph.root


# ── Test: DualTraversal ─────────────────────────────────────────────────────

class TestDualTraversal:
    """Tests for the combined dual traversal generation."""

    def test_dual_traversal_generation(self, reentrant_graph: AMRGraph):
        """Dual traversal produces both orders successfully."""
        dt = generate_dual_traversal(reentrant_graph)
        assert dt.order_a.name == "A"
        assert dt.order_b.name == "B"
        assert dt.order_a.num_steps == reentrant_graph.num_nodes
        assert dt.order_b.num_steps == reentrant_graph.num_nodes

    def test_coverage_of_reentrant_nodes(self, reentrant_graph: AMRGraph):
        """Reentrant nodes should have different entry edges in A vs B."""
        dt = generate_dual_traversal(reentrant_graph)
        assert dt.coverage_ratio == 1.0  # All reentrant nodes covered

    def test_no_reentrancy_coverage(self, simple_graph: AMRGraph):
        """Graph with no reentrancy should have 100% coverage (vacuously true)."""
        dt = generate_dual_traversal(simple_graph)
        assert dt.coverage_ratio == 1.0

    def test_multi_reentrant_coverage(self, multi_reentrant_graph: AMRGraph):
        """Multiple reentrant nodes should be covered."""
        dt = generate_dual_traversal(multi_reentrant_graph)
        # At least some reentrant nodes should have different entries
        assert dt.coverage_ratio > 0


# ── Test: Reentrancy Statistics ─────────────────────────────────────────────

class TestReentrancyStats:
    """Tests for reentrancy analysis and corpus statistics."""

    def test_reentrancy_info_basic(self, reentrant_graph: AMRGraph):
        """ReentrancyInfo correctly identifies alternate paths."""
        info = ReentrancyInfo.from_graph(reentrant_graph)
        assert info.num_reentrant == 1
        assert "b" in info.alternate_paths
        assert len(info.alternate_paths["b"]) == 2  # two parent paths

    def test_alternate_path_features(self, reentrant_graph: AMRGraph):
        """Alternate path features contain relation labels and hop counts."""
        info = ReentrancyInfo.from_graph(reentrant_graph)
        features = info.get_alternate_path_features("b", primary_parent="w")
        assert features is not None
        assert len(features["relation_labels"]) >= 1
        assert len(features["hop_counts"]) >= 1

    def test_non_reentrant_returns_none(self, reentrant_graph: AMRGraph):
        """Non-reentrant node returns None for alternate path features."""
        info = ReentrancyInfo.from_graph(reentrant_graph)
        features = info.get_alternate_path_features("w")  # root, not reentrant
        assert features is None

    def test_corpus_stats(self):
        """Corpus-level statistics computed over sample graphs."""
        graphs = load_sample_graphs()
        stats = compute_corpus_stats(graphs)

        assert stats.total_graphs == len(graphs)
        assert stats.total_nodes > 0
        assert stats.graphs_with_reentrancy > 0  # At least some have reentrancy

        summary = stats.summary()
        assert "total_graphs" in summary
        assert "pct_graphs_with_reentrancy" in summary
        assert "two_orders_sufficient" in summary

    def test_corpus_stats_degree_distribution(self):
        """Degree distribution should cover 0, 1, and 2-parent nodes."""
        graphs = load_sample_graphs()
        stats = compute_corpus_stats(graphs)
        # There should be nodes with 1 parent and nodes with 2 parents
        assert stats.nodes_with_1_parent > 0
        assert stats.nodes_with_2_parents > 0


# ── Test: Dataset ───────────────────────────────────────────────────────────

class TestAMRDataset:
    """Tests for the PyTorch Dataset wrapper."""

    def test_dataset_creation(self):
        """Dataset creates from built-in samples."""
        from rgssm.data.dataset import AMRDataset
        ds = AMRDataset.from_samples(use_builtin=True)
        assert len(ds) == len(SAMPLE_AMR_GRAPHS)

    def test_dataset_item_structure(self):
        """Each dataset item has the expected fields."""
        from rgssm.data.dataset import AMRDataset
        ds = AMRDataset.from_samples(use_builtin=True)
        sample = ds[0]

        assert sample.graph is not None
        assert sample.dual_traversal is not None
        assert sample.reentrancy_info is not None
        assert sample.order_a_indices is not None
        assert sample.order_b_indices is not None
        assert sample.reentrant_mask is not None

    def test_dataset_index_tensors(self):
        """Index tensors have correct shapes."""
        from rgssm.data.dataset import AMRDataset
        ds = AMRDataset.from_samples(use_builtin=True)

        for sample in ds:
            n = sample.graph.num_nodes
            assert sample.order_a_indices.shape[0] == n
            assert sample.order_b_indices.shape[0] == n
            assert sample.reentrant_mask.shape[0] == n


# ── Test: Disconnected Graph Connectivity Enforcement ───────────────────────

class TestDisconnectedGraphConnectivity:
    """Tests that AMRGraph properly handles disconnected/unreachable components."""

    def test_disconnected_subgraphs_reachability(self):
        """A disconnected graph gets weak connectivity enforced and full traversal coverage."""
        from penman import Graph as PenmanGraph

        # Two disconnected components: (v0 -> v1) and (v2 -> v3)
        triples = [
            ("v0", ":instance", "want-01"),
            ("v0", ":ARG0", "v1"),
            ("v1", ":instance", "boy"),
            ("v2", ":instance", "sing-01"),
            ("v2", ":ARG0", "v3"),
            ("v3", ":instance", "girl"),
        ]
        pg = PenmanGraph(triples=triples, top="v0")
        graph = AMRGraph.from_penman_graph(pg)

        assert graph.num_nodes == 4
        # Verify all 4 nodes are in Order A and Order B
        order_a = generate_order_a(graph)
        order_b = generate_order_b(graph, order_a)

        assert len(order_a.sequence) == 4
        assert len(order_b.sequence) == 4
        assert set(order_a.sequence) == {"v0", "v1", "v2", "v3"}
        assert set(order_b.sequence) == {"v0", "v1", "v2", "v3"}

