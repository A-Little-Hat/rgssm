# RGSSM GLUE Benchmark Expansion: Comprehensive Implementation Plan
## Expanding Pure Graph Selective State-Space Models across CoLA, MRPC, RTE, WNLI, and STS-B

**Document ID:** `RGSSM-PLAN-GLUE-2026-11-13`  
**Date:** November 13, 2026  
**Status:** PROPOSED & READY FOR IMPLEMENTATION  
**Target Benchmarks:** CoLA, MRPC, RTE, WNLI, STS-B (General Language Understanding Evaluation)

---

## 1. Executive Context & Benchmark Mapping

Following the successful completion of the **SST-2** sentiment classification benchmark with the pure **Reentrant Graph Selective State-Space Model (RGSSM)** achieving **80.29% accuracy** (surpassing GCN, GAT, Graph Transformer, and sequential Mamba-1D), the architecture is now expanding to the broader **GLUE (General Language Understanding Evaluation)** suite.

The 5 target benchmarks span two fundamental structural categories:
1. **Single-Sentence Graph Classification:** **CoLA** (Linguistic acceptability & grammaticality).
2. **Sentence-Pair Graph Matching & Regression:** **MRPC** (Paraphrase detection), **RTE** (Natural language inference), **WNLI** (Coreference resolution), and **STS-B** (Continuous semantic similarity regression).

### Benchmark Task Specification Matrix

```
┌─────────┬──────────────────────┬──────────────────────────┬──────────────────────┬────────────────────────────┐
│ Task    │ Task Paradigm        │ Head Output Dimension    │ Primary Loss         │ Evaluation Metric          │
├─────────┼──────────────────────┼──────────────────────────┼──────────────────────┼────────────────────────────┤
│ CoLA    │ Single-Sentence Clf  │ 2 (Binary logits)        │ Cross-Entropy        │ Matthews Corr (MCC)        │
│ MRPC    │ Sentence-Pair Clf    │ 2 (Binary logits)        │ Cross-Entropy        │ F1 / Accuracy              │
│ RTE     │ Sentence-Pair NLI    │ 2 (Binary logits)        │ Cross-Entropy        │ Accuracy                   │
│ WNLI    │ Sentence-Pair NLI    │ 2 (Binary logits)        │ Cross-Entropy        │ Accuracy                   │
│ STS-B   │ Sentence-Pair Regr   │ 1 (Continuous scalar)    │ Mean Squared (MSE)   │ Pearson (r) / Spearman (ρ) │
└─────────┴──────────────────────┴──────────────────────────┴──────────────────────┴────────────────────────────┘
```

---

## 2. Global Unified Architectural Strategy

To maintain RGSSM's core identity—**pure graph state-space inductive bias without pretrained language models (Zero PLM)** and **strict linear $\mathcal{O}(|V| + |E|)$ complexity**—the multi-task architecture will employ a unified dual-mode backbone:

```mermaid
flowchart TD
    classDef input fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef backbone fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px;
    classDef head fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;
    classDef metric fill:#fff3e0,stroke:#f57c00,stroke-width:2px;

    subgraph Inputs["Input Graph Ingestion"]
        S1["Single AMR Graph G"]:::input
        P1["Pair AMR Graphs (G_1, G_2)"]:::input
    end

    subgraph SharedBackbone["Shared RGSSM Backbone (Weights Shared)"]
        SSM1["Dual-Traversal Serialization (DFS & BFS)"]:::backbone
        SSM2["Bidirectional Mamba + RS-SSM Edge Modulation"]:::backbone
        SSM3["Layer-by-Layer Co-Scanning + Reentrancy Bias"]:::backbone
        SSM4["Root-Anchored Hierarchical Readout (RHR)"]:::backbone
    end

    subgraph TaskHeads["Modular Task Output Heads"]
        H_CoLA["CoLA Head: Single-Graph Readout -> Logits (2)"]:::head
        H_Pair["Siamese Interaction Head: [h_1; h_2; |h_1 - h_2|; h_1 ⊙ h_2]"]:::head
        H_Clf["Pair Classification Head -> Logits (2) [MRPC, RTE, WNLI]"]:::head
        H_Reg["Bounded Scalar Head: 5.0 * Sigmoid -> Scalar (1) [STS-B]"]:::head
    end

    subgraph Metrics["Task Evaluation Engines"]
        M_MCC["Matthews Correlation Coefficient (MCC)"]:::metric
        M_F1["Accuracy & F1-Score"]:::metric
        M_Acc["Exact Classification Accuracy"]:::metric
        M_Corr["Pearson r & Spearman rho"]:::metric
    end

    S1 --> SharedBackbone
    P1 --> SharedBackbone

    SharedBackbone -->|Single h_G| H_CoLA
    SharedBackbone -->|Pair (h_G1, h_G2)| H_Pair

    H_Pair --> H_Clf
    H_Pair --> H_Reg

    H_CoLA --> M_MCC
    H_Clf -->|MRPC| M_F1
    H_Clf -->|RTE, WNLI| M_Acc
    H_Reg --> M_Corr
```

### The Siamese Graph Matching Formula
For all sentence-pair tasks (MRPC, RTE, WNLI, STS-B), both graphs $G_1$ and $G_2$ are encoded by the identical RGSSM backbone, producing root-anchored pooled vectors $\mathbf{h}_{G_1}, \mathbf{h}_{G_2} \in \mathbb{R}^D$. They are synthesized via the four-way relational interaction tensor:
$$\mathbf{h}_{\text{pair}} = \left[ \mathbf{h}_{G_1} \,\|\, \mathbf{h}_{G_2} \,\|\, \left|\mathbf{h}_{G_1} - \mathbf{h}_{G_2}\right| \,\|\, \left(\mathbf{h}_{G_1} \odot \mathbf{h}_{G_2}\right) \right] \in \mathbb{R}^{4D}$$

---

## 3. Detailed Task Implementation Plans

---

### Task 1: CoLA (Corpus of Linguistic Acceptability)
* **Objective:** Predict whether an English sentence is linguistically acceptable (grammatical) or unacceptable according to generative grammar literature.
* **Dataset Size:** 8,551 train, 1,043 dev, 1,063 test. Class split: ~70% acceptable (label 1), ~30% unacceptable (label 0).
* **Head Output:** 2 (Binary logits). Loss: Cross-Entropy. Evaluation Metric: Matthews Correlation Coefficient (MCC).

#### Sub-Phase 1.1: Data Acquisition & Syntax-Disjoint AMR Parsing Pipeline
* **Challenge:** Ungrammatical sentences (e.g., *"The book was read by itself."* or *"Sally poured the butter into glass."*) often cause AMR parsers to either hallucinate missing arguments or produce disconnected graph components.
* **Implementation:**
  1. Create `scripts/data/prepare_cola.py` to ingest the official GLUE CoLA split.
  2. Parse sentences into AMR 3.0 PENMAN notation using Spring/AMR-T5.
  3. Extract and store **structural syntax flags** as graph metadata:
     - `num_components`: Number of weakly connected components ($>1$ indicates ungrammatical parse fragmentation).
     - `has_disconnected_root`: Whether the predicted root lacks edges.
     - `alignment_gap`: Ratio of unaligned tokens to sentence length.
  4. Write partitioned datasets to `data/cola/train.penman`, `dev.penman`, and `test.penman`.

#### Sub-Phase 1.2: Architecture Adaptation & Acceptability Head
* **Implementation:**
  1. Add `LinguisticAcceptabilityHead` in `rgssm/models.py`.
  2. Feed $\mathbf{h}_G \in \mathbb{R}^D$ from Root-Anchored Readout concatenated with structural graph flags $\mathbf{f}_{\text{syntax}} \in \mathbb{R}^4$:
     $$\mathbf{h}_{\text{cola}} = \text{LayerNorm}(\mathbf{W}_1 [\mathbf{h}_G \parallel \mathbf{f}_{\text{syntax}}] + \mathbf{b}_1)$$
     $$\mathbf{z}_{\text{cola}} = \mathbf{W}_2 \text{GELU}(\mathbf{h}_{\text{cola}}) + \mathbf{b}_2 \in \mathbb{R}^2$$

#### Sub-Phase 1.3: Class Imbalance & Loss Calibration
* **Implementation:**
  1. Implement weighted cross-entropy loss with positive weight $w_0 = \frac{N_{\text{total}}}{2 N_0} \approx 1.65$ and $w_1 = \frac{N_{\text{total}}}{2 N_1} \approx 0.71$.
  2. Maintain R-Drop consistency regularization with $\alpha_{\text{rdrop}} = 1.0$ to prevent overconfident classification.

#### Sub-Phase 1.4: Matthews Correlation Coefficient (MCC) Engine
* **Formula:**
  $$\text{MCC} = \frac{TP \times TN - FP \times FN}{\sqrt{(TP + FP)(TP + FN)(TN + FP)(TN + FN)}}$$
* **Implementation:**
  1. Add `compute_mcc(preds, labels)` in `rgssm/evaluation.py`.
  2. Implement continuous threshold sweep on validation logits ($\tau \in [-1.0, 1.0]$) to find optimal decision boundary maximizing MCC before evaluating on test.

#### Sub-Phase 1.5: Configuration & Training Script Setup
* **Implementation:**
  1. Create `configs/cola.yaml`: `batch_size: 32`, `lr: 2.5e-4`, `warmup_steps: 200`, `max_steps: 5000`, `dropout: 0.3`.
  2. Wire `config=cola` into `scripts/train.py` and `scripts/evaluate.py`.

---

### Task 2: MRPC (Microsoft Research Paraphrase Corpus)
* **Objective:** Determine whether two sentences extracted from news sources are semantically equivalent (paraphrases).
* **Dataset Size:** 3,668 train pairs, 408 dev pairs, 1,725 test pairs. Class split: ~67% paraphrase, ~33% non-paraphrase.
* **Head Output:** 2 (Binary logits). Loss: Cross-Entropy. Evaluation Metric: F1-Score & Classification Accuracy.

#### Sub-Phase 2.1: Dual-Graph Data Ingestion & Alignment
* **Implementation:**
  1. Create `scripts/data/prepare_mrpc.py` to download and parse MRPC sentence pairs $(s_1, s_2)$.
  2. Parse each sentence pair into two distinct AMR graphs $(G_1, G_2)$.
  3. Save in composite PENMAN format with dual graph blocks (`# ::id mrpc_train_1_s1`, `# ::id mrpc_train_1_s2`, `# ::label 1`).

#### Sub-Phase 2.2: Dual-Graph Dataset & Collation Engine (`AMRPairDataset`)
* **Implementation:**
  1. Implement `AMRPairSample` and `AMRPairDataset` in `rgssm/data.py`.
  2. Implement `collate_amr_pair_batch` supporting vectorized batch collation of both stream 1 and stream 2:
     - Output tensors: `batch_s1.node_ids`, `batch_s2.node_ids`, `batch_s1.reentrancy_bias`, `batch_s2.reentrancy_bias`.
  3. Pre-bind vocabulary across both splits simultaneously.

#### Sub-Phase 2.3: Siamese Graph State-Space Architecture & Matching Head
* **Implementation:**
  1. Add `SiamesePairClassificationHead` in `rgssm/models.py`:
     $$\mathbf{h}_{\text{pair}} = [\mathbf{h}_{G_1} \,\|\, \mathbf{h}_{G_2} \,\|\, |\mathbf{h}_{G_1} - \mathbf{h}_{G_2}| \,\|\, (\mathbf{h}_{G_1} \odot \mathbf{h}_{G_2})] \in \mathbb{R}^{4D}$$
     $$\mathbf{z}_{\text{pair}} = \mathbf{W}_2 \text{Dropout}(\text{GELU}(\text{LayerNorm}(\mathbf{W}_1 \mathbf{h}_{\text{pair}} + \mathbf{b}_1))) + \mathbf{b}_2 \in \mathbb{R}^2$$
  2. Forward pass processes $G_1$ and $G_2$ through shared Mamba blocks with shared weights, enforcing representation consistency.

#### Sub-Phase 2.4: Concept Overlap & Jaccard Inductive Bias
* **Implementation:**
  1. Compute explicit AMR concept overlap:
     $$J(V_1, V_2) = \frac{|V_1 \cap V_2|}{|V_1 \cup V_2|}$$
  2. Concatenate concept Jaccard similarity and PropBank predicate match ratio directly into the matching MLP.

#### Sub-Phase 2.5: Dual-Metric Evaluation (F1 + Accuracy) & Config
* **Implementation:**
  1. Implement `compute_f1_accuracy(preds, labels)` computing:
     $$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F_1 = \frac{2 \cdot P \cdot R}{P + R}$$
  2. Create `configs/mrpc.yaml`: `batch_size: 16`, `lr: 2.0e-4`, `warmup_steps: 150`, `max_steps: 4000`, `dropout: 0.35`.

---

### Task 3: RTE (Recognizing Textual Entailment)
* **Objective:** Given a premise $P$ and hypothesis $H$, determine if $H$ is entailed by $P$ (binary: `entailment` vs. `not_entailment`).
* **Dataset Size:** 2,490 train pairs, 277 dev pairs, 3,000 test pairs (combining RTE-1, RTE-2, RTE-3, and RTE-5).
* **Head Output:** 2 (Binary logits). Loss: Cross-Entropy. Evaluation Metric: Accuracy.

#### Sub-Phase 3.1: Entailment Data Preparation & Asymmetric Roles
* **Challenge:** Unlike MRPC (which is symmetric: $A$ is paraphrase of $B \iff B$ is paraphrase of $A$), RTE is strictly **directional** ($P \implies H \not\iff H \implies P$).
* **Implementation:**
  1. Create `scripts/data/prepare_rte.py` mapping GLUE RTE TSVs into $(G_P, G_H)$ AMR graphs.
  2. Explicitly track directed role ordering: Stream 1 = Premise ($P$), Stream 2 = Hypothesis ($H$).

#### Sub-Phase 3.2: Directional Asymmetric Matching Head (`AsymmetricPairHead`)
* **Implementation:**
  1. Implement directional interaction in `rgssm/models.py`:
     $$\mathbf{h}_{\text{asym}} = [\mathbf{h}_P \,\|\, \mathbf{h}_H \,\|\, (\mathbf{h}_P - \mathbf{h}_H) \,\|\, (\mathbf{h}_P \odot \mathbf{h}_H)] \in \mathbb{R}^{4D}$$
     *(Note: Uses directed difference $(\mathbf{h}_P - \mathbf{h}_H)$ rather than absolute difference $|\mathbf{h}_P - \mathbf{h}_H|$ to encode directional coverage).*
  2. Add predicate subsumption feature: Check whether all PropBank predicates of $H$ are reachable in $P$.

#### Sub-Phase 3.3: Small-Data Anti-Overfitting Protocol
* **Challenge:** RTE is the smallest dataset in GLUE (~2.5k pairs). A 14.8M parameter model will easily overfit to near 100% train accuracy while collapsing on val.
* **Implementation:**
  1. Set high weight decay: `0.15`.
  2. Dropout: `0.40`.
  3. DropEdge on Premise graphs: `p_edge = 0.20`.
  4. R-Drop consistency regularization with weight $\alpha = 1.5$.
  5. Early stopping with patience 20.

#### Sub-Phase 3.4: Evaluation & Config
* **Implementation:**
  1. Add RTE evaluation mode in `rgssm/evaluation.py`.
  2. Create `configs/rte.yaml`: `batch_size: 16`, `lr: 1.5e-4`, `warmup_steps: 100`, `max_steps: 3000`.

---

### Task 4: WNLI (Winograd NLI / Coreference Resolution)
* **Objective:** Winograd schema pairs testing whether an ambiguous pronoun in sentence 1 is correctly resolved in sentence 2.
* **Dataset Size:** 635 train pairs, 71 dev pairs, 146 test pairs.
* **Head Output:** 2 (Binary logits). Loss: Cross-Entropy. Evaluation Metric: Accuracy.

#### Sub-Phase 4.1: The Winograd Coreference Challenge
* **Unique Advantage of RGSSM:** In natural language, pronouns are ambiguous surface tokens. But in Abstract Meaning Representation (AMR), **coreference is resolved topologically through reentrant nodes ($d_{\text{in}} \ge 2$)!**
* **Implementation:**
  1. Create `scripts/data/prepare_wnli.py`.
  2. During AMR parsing, enable coreference resolution in the AMR parser so that the ambiguous entity and the target concept share the identical graph node variable.

#### Sub-Phase 4.2: Reentrancy Subgraph Extraction
* **Implementation:**
  1. Implement `extract_reentrant_subgraph(G)` in `rgssm/traversal.py`.
  2. Isolate the exact reentrant node paths between sentence 1 and sentence 2.
  3. Feed reentrancy bias matrices $M_{\text{reentrancy}}^{(1)}$ and $M_{\text{reentrancy}}^{(2)}$ into Stage C bidirectional Mamba.

#### Sub-Phase 4.3: Adversarial Regularization & Calibration
* **Challenge:** WNLI has notorious distribution quirks (an uninformed majority-class baseline yields ~56%).
* **Implementation:**
  1. Implement class-balanced sampling to prevent majority-class collapse.
  2. Use label smoothing $\epsilon = 0.20$ to prevent catastrophic gradient spikes on the tiny 635-sample training set.

#### Sub-Phase 4.4: Config & Tracking
* **Implementation:**
  1. Create `configs/wnli.yaml`: `batch_size: 8`, `lr: 1.0e-4`, `warmup_steps: 50`, `max_steps: 1500`.

---

### Task 5: STS-B (Semantic Textual Similarity Benchmark)
* **Objective:** Predict a continuous semantic similarity score between two sentences on a real-valued scale from **0.0 (completely dissimilar)** to **5.0 (completely equivalent)**.
* **Dataset Size:** 5,749 train pairs, 1,500 dev pairs, 1,379 test pairs.
* **Head Output:** 1 (Continuous scalar). Loss: Mean Squared Error (MSE) / Huber Loss. Evaluation Metric: Pearson Correlation ($r$) & Spearman Rank Correlation ($\rho$).

#### Sub-Phase 5.1: Continuous Regression Data Pipeline
* **Implementation:**
  1. Create `scripts/data/prepare_stsb.py`.
  2. Normalize ground truth labels $y \in [0.0, 5.0]$ to target range $[0.0, 1.0]$ via $y_{\text{norm}} = \frac{y}{5.0}$ during training, or predict directly with bounded scaling.
  3. Save AMR pairs in `data/stsb/train.penman`, `dev.penman`, and `test.penman`.

#### Sub-Phase 5.2: Bounded Scalar Regression Head (`GraphRegressionHead`)
* **Implementation:**
  1. Implement `GraphRegressionHead` in `rgssm/models.py`:
     $$\mathbf{h}_{\text{pair}} = [\mathbf{h}_{G_1} \,\|\, \mathbf{h}_{G_2} \,\|\, |\mathbf{h}_{G_1} - \mathbf{h}_{G_2}| \,\|\, (\mathbf{h}_{G_1} \odot \mathbf{h}_{G_2})] \in \mathbb{R}^{4D}$$
     $$\hat{y} = 5.0 \times \sigma\left(\mathbf{W}_2 \text{GELU}(\text{LayerNorm}(\mathbf{W}_1 \mathbf{h}_{\text{pair}} + \mathbf{b}_1)) + b_2\right)$$
  2. The $5.0 \times \sigma(\cdot)$ activation mathematically guarantees that all predictions lie strictly within the valid range $[0.0, 5.0]$ without requiring heuristic post-processing or clipping.

#### Sub-Phase 5.3: Loss Function: Smooth L1 (Huber) + Cosine Distance
* **Formula:**
  $$\mathcal{L}_{\text{Huber}}(y, \hat{y}) = \begin{cases} 0.5 (y - \hat{y})^2 & \text{if } |y - \hat{y}| < \delta \\ \delta (|y - \hat{y}| - 0.5 \delta) & \text{otherwise} \end{cases}$$
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Huber}} + \lambda_{\text{cos}} \left(1 - \cos(\mathbf{h}_{G_1}, \mathbf{h}_{G_2}) \cdot \frac{y}{5.0}\right)$$
* **Advantage:** Huber loss prevents outlier gradient explosions, while the cosine auxiliary loss forces the latent geometry of the two graph vectors to mirror their semantic score.

#### Sub-Phase 5.4: Pearson ($r$) & Spearman ($\rho$) Metric Engine
* **Formula:**
  $$r = \frac{\sum (y_i - \bar{y})(\hat{y}_i - \bar{\hat{y}})}{\sqrt{\sum (y_i - \bar{y})^2 \sum (\hat{y}_i - \bar{\hat{y}})^2}}, \quad \rho = 1 - \frac{6 \sum d_i^2}{n(n^2 - 1)}$$
* **Implementation:**
  1. Add `compute_pearson_spearman(preds, targets)` in `rgssm/evaluation.py` using pure PyTorch/NumPy.
  2. Track both metrics during evaluation; save checkpoints on highest validation Pearson $r$.

#### Sub-Phase 5.5: Config & Training Setup
* **Implementation:**
  1. Create `configs/stsb.yaml`: `batch_size: 32`, `lr: 2.0e-4`, `warmup_steps: 250`, `max_steps: 6000`, `loss: huber`.

---

## 4. Phase-by-Phase Execution Roadmap

```mermaid
gantt
    title GLUE Expansion Implementation Roadmap
    dateFormat  YYYY-MM-DD
    section Phase 1: Core Framework
    Pair-Graph Data & Collation Engine    :active, p1, 2026-11-14, 2d
    Siamese Matching & Regression Heads   :p2, after p1, 2d
    Metric Suite (MCC, F1, Pearson/Spearman):p3, after p1, 1d
    section Phase 2: Single-Sentence Task
    CoLA Data Prep & Syntax Flags         :p4, after p2, 1d
    CoLA Training & MCC Calibration       :p5, after p4, 2d
    section Phase 3: Sentence-Pair Tasks
    MRPC Data Prep & Pair Training        :p6, after p3, 2d
    RTE Data Prep & Asymmetric Head       :p7, after p6, 2d
    WNLI Coreference Reentrancy Setup     :p8, after p7, 2d
    STS-B Regression Pipeline & Loss      :p9, after p8, 2d
    section Phase 4: Benchmarking & Reporting
    Comprehensive Multi-Task Evaluation  :p10, after p9, 3d
    Final GLUE Cross-Task Report & Docs   :p11, after p10, 1d
```

### Milestone Deliverables

| Milestone | Target Tasks | Key Code Deliverables | Target Primary Metric |
|---|---|---|---|
| **M1: Framework Core** | All 5 Tasks | `AMRPairDataset`, `SiamesePairHead`, `GraphRegressionHead`, GLUE metrics | Unit test coverage (100% pass) |
| **M2: CoLA** | CoLA | `prepare_cola.py`, `configs/cola.yaml`, `LinguisticAcceptabilityHead` | MCC $\ge 0.35$ (Pure Scratch) |
| **M3: MRPC** | MRPC | `prepare_mrpc.py`, `configs/mrpc.yaml`, Siamese interaction | F1 $\ge 80.0\%$, Acc $\ge 72.0\%$ |
| **M4: RTE** | RTE | `prepare_rte.py`, `configs/rte.yaml`, Asymmetric directed head | Acc $\ge 60.0\%$ |
| **M5: WNLI** | WNLI | `prepare_wnli.py`, `configs/wnli.yaml`, Reentrancy coref | Acc $\ge 58.0\%$ |
| **M6: STS-B** | STS-B | `prepare_stsb.py`, `configs/stsb.yaml`, Bounded scalar head | Pearson $r \ge 0.75$, Spearman $\rho \ge 0.73$ |

---

## 5. File Modification & Creation Inventory

```
RGSSM/
├── configs/
│   ├── cola.yaml                <-- NEW: CoLA configuration profile
│   ├── mrpc.yaml                <-- NEW: MRPC configuration profile
│   ├── rte.yaml                 <-- NEW: RTE configuration profile
│   ├── wnli.yaml                <-- NEW: WNLI configuration profile
│   └── stsb.yaml                <-- NEW: STS-B regression configuration profile
├── rgssm/
│   ├── data.py                  <-- UPDATE: AMRPairSample, AMRPairDataset, collate_amr_pair_batch
│   ├── models.py                <-- UPDATE: SiamesePairHead, AsymmetricPairHead, GraphRegressionHead
│   ├── training.py              <-- UPDATE: Support regression loss (Huber/MSE) + Pair forward pass
│   └── evaluation.py            <-- UPDATE: Add MCC, F1/Acc, Pearson/Spearman correlation metrics
├── scripts/
│   ├── data/
│   │   ├── prepare_cola.py      <-- NEW: CoLA parser & syntax flag generator
│   │   ├── prepare_mrpc.py      <-- NEW: MRPC sentence-pair parser
│   │   ├── prepare_rte.py       <-- NEW: RTE premise-hypothesis parser
│   │   ├── prepare_wnli.py      <-- NEW: WNLI Winograd coreference parser
│   └── prepare_stsb.py          <-- NEW: STS-B sentence-pair & continuous score parser
├── scripts/
│   ├── train.py                 <-- UPDATE: Dispatch task-specific training & validation loops
│   └── evaluate.py              <-- UPDATE: Single-task & multi-task GLUE benchmark evaluators
└── tests/
    ├── test_pair_dataset.py     <-- NEW: Unit tests for pair collation & shapes
    ├── test_task_heads.py       <-- NEW: Unit tests for Siamese, Asymmetric, and Regression heads
    └── test_glue_metrics.py     <-- NEW: Unit tests for MCC, F1, Pearson, and Spearman
```

---

## 6. Verification and Acceptance Criteria

1. **Architecture Invariance:** Existing SST-2 functionality, test suites (173 tests), and saved checkpoints (`checkpoints/best.pt`) must remain 100% backward compatible without breakage.
2. **Deterministic Metric Integrity:** All new GLUE evaluation functions (MCC, F1, Pearson, Spearman) must have isolated unit tests validated against `scikit-learn` / `scipy.stats` standard reference outputs.
3. **Bounded Regression Range:** STS-B predictions must be guaranteed to lie strictly in $[0.0, 5.0]$ without post-hoc clipping.
4. **Memory Constraint Compliance:** Batch sizes and gradient accumulation in all configs must fit within the target NVIDIA RTX 3050 Laptop GPU (4.0 GB VRAM) using FP16 AMP.

