"""Evaluation package: benchmarks, profiling, and ablation study harness."""

from rgssm.evaluation.benchmark import (
    BenchmarkBucket,
    BucketedBenchmark,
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

__all__ = [
    "ReentrancyBucket",
    "DependencyBucket",
    "BenchmarkBucket",
    "BucketedBenchmark",
    "classify_reentrancy",
    "classify_dependency",
    "compute_max_dependency_length",
    "build_bucketed_benchmark",
    "ProfileResult",
    "generate_synthetic_amr_graph",
    "concatenate_amr_graphs",
    "profile_forward_pass",
    "profile_model_scaling",
    "compare_scaling_profiles",
    "EvaluationResult",
    "AblationStudyReport",
    "evaluate_model_on_dataset",
    "evaluate_model_on_benchmark",
    "run_full_ablation_study",
]
