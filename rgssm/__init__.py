"""
RGSSM: Reentrant Graph Selective State-Space Model for Abstract Meaning Representation.
"""

__version__ = "0.1.0"

# Core Models & Backbone
from rgssm.models import (
    SelectiveScanFn,
    PureTorchMambaBlock,
    BidirectionalMambaBlock,
    StackedBidirectionalMamba,
    ReentrancyBiasModule,
    AttentionPooling,
    MeanPooling,
    MaxPooling,
    build_pooling,
    GraphClassificationHead,
    AttentionGraphReadout,
    AttentionGraphClassificationHead,
    NodeClassificationHead,
    DenoisingHead,
    NodeEmbedding,
    RelationalSequenceComposer,
    RGSSMBackbone,
    RGSSM,
    build_rgssm,
)

# Data Structures & Pipeline
from rgssm.data import (
    AMRNode,
    AMRGraph,
    TraversalStep,
    TraversalOrder,
    DualTraversal,
    generate_order_a,
    generate_order_b,
    generate_dual_traversal,
    ReentrancyInfo,
    CorpusReentrancyStats,
    compute_corpus_stats,
    parse_amr_string,
    load_amr_corpus,
    load_sample_graphs,
    SAMPLE_AMR_GRAPHS,
    AMRSample,
    AMRDataset,
    ConceptVocab,
    MorphemeConceptVocab,
    extract_morpheme_info,
    RelationVocab,
    collate_amr_batch,
    apply_denoising_corruption,
    PAD_IDX,
    UNK_IDX,
    MASK_IDX,
    SPECIAL_TOKENS,
)

# Baseline Architectures
from rgssm.baselines import (
    GCNLayer,
    GATLayer,
    GNNBackbone,
    GNNBaseline,
    build_gnn_baseline,
    build_gcn_baseline,
    build_gat_baseline,
    GraphTransformerAttention,
    GraphTransformerLayer,
    GraphTransformerBackbone,
    GraphTransformerBaseline,
    build_graph_transformer_baseline,
)

# Training Engine
from rgssm.training import (
    MetricTracker,
    EMAModel,
    RGSSMTrainer,
    build_optimizer,
    build_scheduler,
    train_step,
    eval_step,
)

# Evaluation Suite
from rgssm.evaluation import (
    ReentrancyBucket,
    DependencyBucket,
    BenchmarkBucket,
    BucketedBenchmark,
    classify_reentrancy,
    classify_dependency,
    compute_max_dependency_length,
    build_bucketed_benchmark,
    ProfileResult,
    generate_synthetic_amr_graph,
    concatenate_amr_graphs,
    profile_forward_pass,
    profile_model_scaling,
    compare_scaling_profiles,
    EvaluationResult,
    AblationStudyReport,
    evaluate_model_on_dataset,
    evaluate_model_on_benchmark,
    run_full_ablation_study,
)

# Utilities
from rgssm.utils import (
    get_logger,
    ExperimentTracker,
    get_device,
    check_penman_available,
    seed_everything,
    print_environment_summary,
    ProjectConfig,
    DataConfig,
    ModelConfig,
    BiasConfig,
    PoolingConfig,
    TrainingConfig,
    LoggingConfig,
    PathsConfig,
    RGSSMConfig,
    load_config,
    config_to_dataclass,
    ensure_dirs,
)
