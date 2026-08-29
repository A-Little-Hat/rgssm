# RGSSM Complete User Guide & Operational Manual

**Reentrant Graph Selective State-Space Model for Abstract Meaning Representation**

---

## 1. Overview & Architecture Summary

**RGSSM** solves the quadratic computational bottleneck ($\mathcal{O}(N^2)$) of Graph Transformers and the localized over-squashing bottleneck of Graph Neural Networks (GNNs) for Abstract Meaning Representation (AMR) semantic graphs.

It achieves **strictly linear $\mathcal{O}(N)$ computational complexity** and long-range semantic representation through three core mechanisms:
1. **Dual Traversal Routing**: Computes a primary DFS traversal (**Order A**) along the PENMAN spanning tree and a complementary traversal (**Order B**) selecting alternate incoming edges for reentrant nodes.
2. **Bidirectional Selective State-Space (Mamba) Scanning**: Processes linear traversal sequences forward and backward with dynamic data-dependent selective recurrence.
3. **$\mathcal{O}(r)$ Sparse Reentrancy Step-Size Bias**: Injects semantic relations and root hop distances directly into the continuous step-size $\Delta_t$ for reentrant nodes, preserving $\mathcal{O}(N)$ complexity.

```
       [AMR Semantic Graph]
              │
       ┌──────┴──────┐
       ▼             ▼
   [Order A]     [Order B]
       │             │
  [Bi-Mamba]    [Bi-Mamba] (with Sparse Δ Bias)
       │             │
       └──────┬──────┘
              ▼
   [Cross-Attention Pooling]
              ▼
 [Task Readout: Denoising / Embedding]
```

---

## 2. Directory Structure & Key Files

The codebase has been organized into a clean, consolidated module structure:

```
RGSSM/
├── configs/
│   └── default.yaml          # Main configuration file (Hydra / OmegaConf)
├── data/                     # [USER PLACEHOLDER] Recommended folder for AMR datasets
│   └── amr3.0/               # e.g., LDC2020T02 corpus files (train.txt, dev.txt, test.txt)
├── checkpoints/              # Saved model weights (best.pt, final.pt)
├── logs/                     # TensorBoard training and validation metrics
├── progress/
│   └── implementation-status-and-analysis.md # Detailed technical status audit
├── rgssm/
│   ├── baselines/
│   │   ├── baselines.py      # Pure-PyTorch GCN, GAT, and Graph Transformer baselines
│   │   └── __init__.py
│   ├── data/
│   │   ├── graph.py          # Explicit AMRGraph data structure & connectivity repair
│   │   ├── traversal.py      # Dual DFS traversals (Order A/B) & reentrancy statistics
│   │   ├── pipeline.py       # AMR parser, dataset, collation, vocabs & corruption
│   │   └── __init__.py
│   ├── evaluation/
│   │   ├── evaluation.py     # Bucketed benchmarks, latency profiler, ablation study
│   │   └── __init__.py
│   ├── models/
│   │   ├── scan.py           # Pure-PyTorch & CUDA Selective Scan, Bi-Mamba blocks
│   │   ├── components.py     # Reentrancy bias, cross-traversal pooling, readout heads
│   │   ├── backbone.py       # RGSSMBackbone (Stages A, B, C) and top-level wrapper
│   │   └── __init__.py
│   ├── training/
│   │   ├── trainer.py        # RGSSMTrainer, MetricTracker, AMP FP16/BF16, optimizers
│   │   └── __init__.py
│   └── utils/
│       ├── utils.py          # Config loader, device manager, logger, deterministic seeds
│       └── __init__.py
├── scripts/
│   ├── sanity_check.py       # Phase 0 environment verification
│   ├── train.py              # CLI training entry point
│   └── evaluate.py           # CLI evaluation, ablation benchmarks, and latency profiler
├── tests/                    # 107 automated unit & integration tests
│   ├── test_baselines.py     # GNN & Graph Transformer baseline tests
│   ├── test_evaluation.py    # Benchmark, profiler, and ablation tests
│   ├── test_scan.py          # SSM scan, bidirectional Mamba, and model tests
│   ├── test_training.py      # Collation, dataset, metrics, and trainer tests
│   ├── test_traversal.py     # Graph construction, Order A/B, and reentrancy tests
│   └── test_utils.py         # Config, logging, and device utility tests
├── guide.md                  # This operational manual
├── init.txt                  # Quick start instructions
└── pyproject.toml            # Package installation metadata
```

---

## 3. Environment & Hardware Setup

### 3.1 Virtual Environment & Dependencies
Create and activate your Python environment (Python 3.10+ recommended):

```powershell
# Activate the virtual environment in PowerShell
.\.venv\Scripts\Activate.ps1

# Verify PyTorch detects your GPU
python -c "import torch; print('CUDA Available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### 3.2 Step 1: Run Sanity Verification
Always verify the environment before launching training:
```powershell
python scripts/sanity_check.py
```
This automatically verifies:
- PENMAN graph parser functionality.
- PyTorch GPU tensor allocation and forward/backward gradient flows.
- Package imports and configuration parsing.

---

## 4. Dataset Setup & Placement

### 4.1 Where to Place Your Dataset
Place your official AMR corpus files (e.g. **AMR 3.0 / LDC2020T02** or **AMR 2.0 / LDC2017T10**) inside a `data/` directory in the repository root.

Recommended layout:
```
RGSSM/
└── data/
    └── amr3.0/
        ├── train.txt
        ├── dev.txt
        └── test.txt
```

### 4.2 Supported File Formats
RGSSM natively parses standard PENMAN-notation corpus files (`.txt`, `.amr`, `.penman`). The parser automatically extracts:
- Multi-sentence metadata (e.g., `# ::id`, `# ::snt`).
- Parent-child tree structure and multi-parent reentrancy edges.
- Weak connectivity enforcement (handles unrooted fragments automatically).

> [!NOTE]
> **No dataset yet?** If you do not provide a dataset path, RGSSM automatically loads built-in multi-reentrant sample graphs out of the box for quick experimentation, sanity checks, and debugging.

---

## 5. Configuration Guide

All model hyperparameters, optimizer settings, dataset paths, and logging flags are managed via [`configs/default.yaml`](file:///d:/codes/Antigravity/RGSSM/configs/default.yaml) and can be overridden directly from the command line.

### Key Configuration Parameters:
| Configuration Key | Default | Description / Options |
|---|---|---|
| `data.amr_dir` | `null` | Path to AMR file or folder (e.g. `data/amr3.0/`). If `null`, uses sample graphs. |
| `data.max_nodes` | `512` | Maximum node capacity per graph for batch padding. |
| `data.split_ratios`| `[0.8, 0.1, 0.1]` | Train / Validation / Test automatic split ratios. |
| `model.stage` | `"A"` | `"A"` (Single Order), `"B"` (Dual Order), or `"C"` (Dual Order + Reentrancy Bias). |
| `model.d_model` | `768` | Model hidden representation dimension. |
| `model.n_layers` | `6` | Number of stacked bidirectional Mamba layers. |
| `model.d_state` | `16` | SSM state dimension $N$. |
| `model.expand` | `2` | Mamba block expansion factor. |
| `pooling.method`| `"attention"` | Cross-traversal pooling: `"attention"`, `"mean"`, or `"max"`. |
| `training.batch_size` | `16` | Batch size (graphs per step). |
| `training.lr` | `5.0e-4` | Peak learning rate for AdamW. |
| `training.use_amp` | `true` | Enables Automatic Mixed Precision (AMP) to save ~50% VRAM. |
| `training.amp_dtype` | `"fp16"` | AMP precision: `"fp16"` or `"bf16"`. |
| `training.max_steps` | `100000` | Maximum pretraining steps. |
| `training.eval_every`| `1000` | Step interval for validation evaluation. |
| `training.save_every`| `5000` | Step interval for periodic checkpointing. |

---

## 6. The Training Process & Engine Architecture

Understanding what happens during training enables effective hyperparameter tuning and experimental control.

```mermaid
flowchart TD
    A["Raw AMR Graphs (Corpus)"] --> B["Graph Construction & Connectivity Enforcement"]
    B --> C["Dual DFS Traversal: Order A & Order B"]
    C --> D["Batch Collation & Feature Extraction"]
    D --> E["15% BERT-Style Concept Denoising Corruption"]
    E --> F["Forward Pass: Bi-Mamba Scan + Sparse Δ Bias"]
    F --> G["Scatter-Mean Canonical Node Reordering"]
    G --> H["Cross-Traversal Multi-Head Attention Pooling"]
    H --> I["Denoising Readout Head (Vocab Logits)"]
    I --> J["Cross-Entropy Loss on Corrupted Tokens"]
    J --> K["AMP Scaled Backward Pass"]
    K --> L["Gradient Unscale + Norm Clip (1.0)"]
    L --> M["AdamW Step (Weight Decay 0.01) + Cosine Warmup"]
```

### 6.1 Objective: Masked Concept Denoising (Self-Supervised Pretraining)
RGSSM uses self-supervised concept denoising (inspired by BERT / BART graph pretraining):
- **Corruption Rate**: 15% of concept nodes in each AMR graph are selected for corruption (ignoring padding and special tokens).
- **Corruption Strategy**:
  - 80% replaced with special `[MASK]` token.
  - 10% replaced with a random concept from `ConceptVocab`.
  - 10% left unchanged.
- **Loss Computation**: Cross-entropy loss is computed **strictly on corrupted positions**:
  $$\mathcal{L}_{\text{denoising}} = -\frac{1}{|\mathcal{M}|} \sum_{i \in \mathcal{M}} \log P(c_i^* \mid \mathcal{G}_{\text{corrupted}})$$
  where $\mathcal{M}$ is the set of corrupted node indices and $c_i^*$ is the ground-truth concept ID.

### 6.2 Data Flow & Batch Collation
For every mini-batch:
1. `collate_amr_batch()` extracts:
   - `concept_ids` $(B, N)$: Integer concept tokens.
   - `order_a_indices` $(B, L_a)$ & `order_b_indices` $(B, L_b)$: Sequence traversal walk indices.
   - `padding_mask` $(B, N)$: Boolean mask (True for real nodes, False for padding).
   - `reentrant_mask` $(B, N)$: Boolean mask marking nodes with in-degree $\ge 2$.
   - `bias_relation_indices`, `bias_hop_counts`, `bias_num_alternates` $(B, N)$: Sparse reentrancy structural features.
   - `adjacency_matrix` $(B, N, N)$: Graph adjacency for baseline comparisons.
2. `apply_denoising_corruption()` generates corrupted IDs and the boolean `corruption_mask`.

### 6.3 Forward Pass & Dual-Traversal Fusion
1. **Node Embeddings**: `NodeEmbedding` maps concepts into $d_{\text{model}}$ dimensions and adds learned positional encodings.
2. **Order A Traversal Scan**: Bidirectional Mamba processes the PENMAN spanning tree DFS walk.
3. **Order B Traversal Scan with Bias**: Bidirectional Mamba processes the alternate-parent DFS walk with additive step-size bias:
   $$\Delta'_t = \Delta_t + \text{Bias}(v_{\pi_B(t)})$$
4. **Canonical Reordering (`scatter_mean`)**: Maps traversal sequence tokens back to original graph canonical node positions via count-normalized `scatter_add_`.
5. **Cross-Attention Pooling**: Fuses $h_A(v_i)$ and $h_B(v_i)$ using multi-head attention queries over mean representation.
6. **Classification Head**: Projects pooled representations to vocabulary dimension $(B, N, |V|)$.

### 6.4 Optimization & Regularization Pipeline
- **Optimizer**: `AdamW(lr=5e-4, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)`.
  - **No-Decay Parameter Group**: Biases, 1D normalization weights (`LayerNorm`, `RMSNorm`), and embeddings are excluded from weight decay to prevent under-fitting.
- **LR Scheduler**: Linear warmup for the first 1,000 steps followed by cosine annealing to 0:
  $$\eta_t = \frac{1}{2} \left(1 + \cos\left(\frac{t - t_{\text{warmup}}}{t_{\text{max}} - t_{\text{warmup}}} \pi\right)\right) \cdot \eta_{\text{peak}}$$
- **Gradient Clipping**: Gradients are clipped to `grad_clip=1.0` norm to prevent gradient explosions in long recurrent sequences.
- **Gradient Accumulation**: Simulates effective larger batch sizes ($B_{\text{eff}} = \text{batch\_size} \times \text{accumulation\_steps}$) without exceeding GPU VRAM.

### 6.5 Automatic Mixed Precision (AMP) Workflow
- Forward pass runs inside `torch.amp.autocast(device_type="cuda", dtype=torch.float16)`.
- Loss backward scaled with `torch.amp.GradScaler`.
- Gradients unscaled before clipping (`scaler.unscale_(optimizer)`).
- LR scheduler steps only if optimizer step was executed (prevents scheduler corruption from skipped Inf/NaN steps).

### 6.6 Validation, Checkpointing & Early Stopping
- **Validation Evaluation**: Executed every `eval_every` steps on the held-out validation set.
- **Metrics Tracked**: Running average loss, masked concept accuracy, learning rate, validation loss, validation accuracy.
- **Checkpointing**:
  - `best.pt`: Saved automatically whenever validation loss reaches a new global minimum.
  - `step_<N>.pt`: Saved periodically every `save_every` steps.
  - `final.pt`: Saved at the end of training.
- **Early Stopping**: If validation loss does not improve for `patience` consecutive evaluation checks (e.g. 10 evaluations = 10,000 steps), training terminates automatically to prevent overfitting.

---

## 7. How to Run Training

### Workflow A: Quick Smoke Test (Using Built-in Sample Data)
Run 100 training steps on Stage C using GPU mixed precision to test the end-to-end pipeline:
```powershell
python scripts/train.py model.stage=C training.max_steps=100 training.log_every=10
```

### Workflow B: Full Pretraining on AMR 3.0 Corpus
Point `data.amr_dir` to your AMR corpus directory or specific file:
```powershell
# Train Stage C (Full Dual-Order + Reentrancy Bias)
python scripts/train.py data.amr_dir=data/amr3.0/train.txt model.stage=C model.d_model=768 model.n_layers=6 training.batch_size=16 training.use_amp=true

# Train Stage B (Dual-Order without Bias)
python scripts/train.py data.amr_dir=data/amr3.0/train.txt model.stage=B model.d_model=768 model.n_layers=6

# Train Stage A (Single-Order baseline)
python scripts/train.py data.amr_dir=data/amr3.0/train.txt model.stage=A model.d_model=768 model.n_layers=6
```

### Checkpoints and Outputs:
- **Best Model:** `checkpoints/best.pt` (automatically saved whenever validation loss reaches a new minimum).
- **Periodic Checkpoint:** `checkpoints/step_<N>.pt`.
- **Final Model:** `checkpoints/final.pt`.

---

## 8. How to Run Evaluation & Benchmarks

The [`scripts/evaluate.py`](file:///d:/codes/Antigravity/RGSSM/scripts/evaluate.py) script provides three operational modes:

### Mode 1: Full Cross-Model Ablation Study
Evaluates **Stage A**, **Stage B**, **Stage C**, **GCN**, **GAT**, and **Graph Transformer** across multi-axis benchmark buckets (Reentrancy tiers: 0, 1, 2, 3+; Dependency lengths: Short, Medium, Long) and outputs a Markdown comparison table:
```powershell
# Using sample data
python scripts/evaluate.py --ablation

# Using your test corpus
python scripts/evaluate.py --amr-dir data/amr3.0/test.txt --ablation
```

### Mode 2: GPU Empirical Latency & Memory Scaling Profiler
Profiles wall-clock inference time and peak VRAM consumption across scaling graph sizes ($N \in [20, 50, 100, 200, 400]$ nodes) to demonstrate the $\mathcal{O}(N)$ vs $\mathcal{O}(N^2)$ advantage:
```powershell
python scripts/evaluate.py --profile
```

### Mode 3: Evaluate a Trained Checkpoint
Evaluate a specific saved checkpoint against a test set:
```powershell
python scripts/evaluate.py --checkpoint checkpoints/best.pt --stage C --amr-dir data/amr3.0/test.txt
```

---

## 9. Monitoring Training with TensorBoard

Training loss, masked concept prediction accuracy, learning rate schedule, and validation metrics are logged in real-time.

To open the TensorBoard dashboard:
```powershell
tensorboard --logdir logs/
```
Navigate to `http://localhost:6006` in your browser.

---

## 10. Running the Automated Test Suite

Verify that all 107 unit and integration tests pass:
```powershell
pytest tests/ -v
```

Test breakdown (107 tests total):
- `tests/test_scan.py` (22 tests): SSM selective recurrence, bidirectional scanning, bias projection, pooling, scatter-mean reordering.
- `tests/test_traversal.py` (25 tests): Graph construction, Order A/B DFS generation, connectivity repair, reentrancy distributions.
- `tests/test_training.py` (36 tests): Vocabularies, batch collation, corruption masks, AMP FP16/BF16, GradScaler, trainer loop.
- `tests/test_baselines.py` (7 tests): GCN, GAT, and Graph Transformer baselines.
- `tests/test_evaluation.py` (11 tests): Benchmark bucketing, scaling latency profiler, ablation reports.
- `tests/test_utils.py` (6 tests): Config parser, CUDA device detection, seeding, logging.

---

## 11. Step-by-Step Summary Cheat Sheet

| Step | Goal | Command |
|---|---|---|
| **1. Verify Environment** | Ensure GPU & dependencies are functional | `python scripts/sanity_check.py` |
| **2. Run Tests** | Run the complete 107-test test suite | `pytest tests/` |
| **3. Profile Scaling** | Measure GPU memory and latency scaling | `python scripts/evaluate.py --profile` |
| **4. Smoke Train** | Test 100 steps of training on sample data | `python scripts/train.py model.stage=C training.max_steps=100` |
| **5. Place Data** | Put your corpus in `data/` | Copy `train.txt`, `dev.txt`, `test.txt` to `data/amr3.0/` |
| **6. Full Train** | Pretrain Stage C on your corpus | `python scripts/train.py data.amr_dir=data/amr3.0/train.txt model.stage=C` |
| **7. Evaluate** | Run full benchmark ablation on test set | `python scripts/evaluate.py --amr-dir data/amr3.0/test.txt --ablation` |
| **8. Monitor** | Visualize loss and accuracy curves | `tensorboard --logdir logs/` |
