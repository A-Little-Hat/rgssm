"""
Tests for Evaluation Infrastructure (Phases 6, 7, 8):
  - Bucketed benchmark construction
  - Wall-clock & memory profiling
  - Synthetic graph generation & document-level concatenation
  - Multi-model ablation study pipeline
"""

from __future__ import annotations

import pytest
import torch

from rgssm.baselines.gnn import build_gnn_baseline
from rgssm.baselines.graph_transformer import build_graph_transformer_baseline
from rgssm.data.amr_parser import load_sample_graphs
from rgssm.data.collate import ConceptVocab, RelationVocab
from rgssm.data.dataset import AMRDataset
from rgssm.evaluation.benchmark import (
    DependencyBucket,
    ReentrancyBucket,
    build_bucketed_benchmark,
    classify_dependency,
    classify_reentrancy,
    compute_max_dependency_length,
)
from rgssm.evaluation.evaluator import (
    AblationStudyReport,
    EvaluationResult,
    evaluate_model_on_benchmark,
    evaluate_model_on_dataset,
    run_full_ablation_study,
)
from rgssm.evaluation.profiler import (
    ProfileResult,
    compare_scaling_profiles,
    concatenate_amr_graphs,
    generate_synthetic_amr_graph,
    profile_forward_pass,
    profile_model_scaling,
)
from rgssm.models.backbone import build_rgssm


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_setup():
    graphs = load_sample_graphs()
    c_vocab = ConceptVocab.from_graphs(graphs)
    r_vocab = RelationVocab.from_graphs(graphs)
    dataset = AMRDataset(graphs)
    benchmark = build_bucketed_benchmark(graphs)

    model_a = build_rgssm(
        stage="A", task="denoising", vocab_size=len(c_vocab),
        d_model=32, n_layers=1, d_state=4, d_conv=4, expand=2, use_cuda_mamba=False,
    )
    model_b = build_rgssm(
        stage="B", task="denoising", vocab_size=len(c_vocab),
        d_model=32, n_layers=1, d_state=4, d_conv=4, expand=2, use_cuda_mamba=False,
    )
    model_c = build_rgssm(
        stage="C", task="denoising", vocab_size=len(c_vocab),
        d_model=32, n_layers=1, d_state=4, d_conv=4, expand=2, use_cuda_mamba=False,
        num_relations=len(r_vocab),
    )

    return {
        "graphs": graphs,
        "concept_vocab": c_vocab,
        "relation_vocab": r_vocab,
        "dataset": dataset,
        "benchmark": benchmark,
        "models": {
            "Stage_A": model_a,
            "Stage_B": model_b,
            "Stage_C": model_c,
        },
    }


# ── Test: Benchmark Construction (Phase 6) ──────────────────────────────────

class TestBenchmark:
    """Tests for graph classification and benchmark bucketing."""

    def test_reentrancy_classification(self, sample_setup):
        graphs = sample_setup["graphs"]
        zero_reentrant = [g for g in graphs if classify_reentrancy(g) == ReentrancyBucket.ZERO]
        has_reentrant = [g for g in graphs if classify_reentrancy(g) != ReentrancyBucket.ZERO]

        assert len(zero_reentrant) >= 1
        assert len(has_reentrant) >= 1

    def test_dependency_classification(self, sample_setup):
        graphs = sample_setup["graphs"]
        for g in graphs:
            max_dep = compute_max_dependency_length(g)
            bucket = classify_dependency(g)
            assert max_dep >= 0
            assert bucket in (DependencyBucket.SHORT, DependencyBucket.MEDIUM, DependencyBucket.LONG)

    def test_bucketed_benchmark_structure(self, sample_setup):
        bench = sample_setup["benchmark"]
        summary = bench.summary()
        assert summary["total_graphs"] == len(sample_setup["graphs"])
        assert "reentrancy_buckets" in summary
        assert "dependency_buckets" in summary


# ── Test: Profiler & Synthetic Graphs (Phase 7) ──────────────────────────────

class TestProfiler:
    """Tests for efficiency profiling and synthetic graph construction."""

    def test_generate_synthetic_amr_graph(self):
        graph = generate_synthetic_amr_graph(num_nodes=15, reentrancy_ratio=0.2)
        assert graph.num_nodes == 15
        assert graph.root == "v0"
        assert graph.num_reentrant > 0

    def test_concatenate_amr_graphs(self, sample_setup):
        graphs = sample_setup["graphs"][:3]
        doc_graph = concatenate_amr_graphs(graphs)
        expected_nodes = sum(g.num_nodes for g in graphs) + 1  # + doc_root
        assert doc_graph.num_nodes == expected_nodes
        assert doc_graph.root == "doc_root"

    def test_profile_forward_pass(self, sample_setup):
        model = sample_setup["models"]["Stage_A"]
        dataset = sample_setup["dataset"]
        from rgssm.data.collate import collate_amr_batch

        batch = collate_amr_batch([dataset[0]], sample_setup["concept_vocab"], sample_setup["relation_vocab"])
        res = profile_forward_pass(model, batch, warmup_runs=1, num_runs=3, model_name="Stage_A")

        assert isinstance(res, ProfileResult)
        assert res.model_name == "Stage_A"
        assert res.mean_time_ms > 0
        assert res.num_nodes == batch["concept_ids"].shape[1]

    def test_profile_scaling(self, sample_setup):
        model = sample_setup["models"]["Stage_A"]
        results = profile_model_scaling(
            model=model,
            graph_sizes=[4, 8],
            concept_vocab=sample_setup["concept_vocab"],
            relation_vocab=sample_setup["relation_vocab"],
            model_name="Stage_A",
            warmup_runs=1,
            num_runs=2,
        )
        assert len(results) == 2
        assert results[0].num_nodes < results[1].num_nodes


# ── Test: Evaluator & Ablation Study (Phase 8) ───────────────────────────────

class TestEvaluator:
    """Tests for full evaluation harness and ablation reporting."""

    def test_evaluate_model_on_dataset(self, sample_setup):
        model = sample_setup["models"]["Stage_A"]
        metrics = evaluate_model_on_dataset(
            model=model,
            dataset=sample_setup["dataset"],
            concept_vocab=sample_setup["concept_vocab"],
            relation_vocab=sample_setup["relation_vocab"],
            batch_size=2,
        )
        assert "loss" in metrics
        assert "accuracy" in metrics
        assert metrics["loss"] >= 0

    def test_evaluate_model_on_benchmark(self, sample_setup):
        model = sample_setup["models"]["Stage_A"]
        results = evaluate_model_on_benchmark(
            model=model,
            benchmark=sample_setup["benchmark"],
            concept_vocab=sample_setup["concept_vocab"],
            relation_vocab=sample_setup["relation_vocab"],
            model_name="Stage_A",
            batch_size=2,
        )
        assert len(results) > 0
        for r in results:
            assert isinstance(r, EvaluationResult)
            assert r.num_samples > 0

    def test_run_full_ablation_study(self, sample_setup):
        models = sample_setup["models"]
        report = run_full_ablation_study(
            models=models,
            benchmark=sample_setup["benchmark"],
            concept_vocab=sample_setup["concept_vocab"],
            relation_vocab=sample_setup["relation_vocab"],
            batch_size=2,
        )

        assert isinstance(report, AblationStudyReport)
        assert len(report.results) > 0

        # Markdown table generation
        md_table = report.to_markdown_table(metric="accuracy")
        assert "| Bucket |" in md_table
        assert "Stage_A" in md_table
        assert "Stage_B" in md_table
        assert "Stage_C" in md_table

        # Reentrancy impact analysis
        analysis = report.analyze_reentrancy_gain()
        assert "hypothesis_supported" in analysis
