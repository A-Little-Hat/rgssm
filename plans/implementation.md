# RGSSM v3: Pure Graph State-Space Encoder Implementation Plan & Master TODO List

**Target:** Transform RGSSM into a state-of-the-art, 100% pure-PyTorch bidirectional Graph State-Space Encoder, justified empirically on SST-2 binary sentiment classification (`num_classes: 2`) without relying on any external pretrained language models (zero BERT/DeBERTa hybrids) and eliminating overfitting.

**Specification Reference:** [`plans/rgssm-proposal-v3.md`](file:///d:/codes/Antigravity/RGSSM/plans/rgssm-proposal-v3.md)  
**Comparison Reference:** [`plans/pla_v2_v3_comparison.md`](file:///d:/codes/Antigravity/RGSSM/plans/pla_v2_v3_comparison.md)  
**Current Baseline:** 77.38% Test Acc (1409/1821), 81.08% Val Acc (Step 4200), 93.9% Train Acc (Overfit).

---

## 🏗️ Architectural Objectives

1. **Information Completeness**: The encoder sequence input $u_t$ must ingest the incoming relation role label ($r_t$) and hierarchical tree depth ($d_t$) alongside the concept ($v_t$), resolving edge-role blindness.
2. **True Traversal Sequencing**: Replace arbitrary dictionary-order positional encodings with true sequence-step vectors $P_t$ along Order A and Order B paths.
3. **0% OOV Universal Coverage**: Decompose concepts into subwords/character n-grams and PropBank sense suffixes, eliminating all 844 `<unk>` test concepts natively.
4. **Layer-by-Layer Co-Scanning**: Enable interleaved cross-stream communication between Order A (top-down tree) and Order B (bottom-up reentrancies) at every layer.
5. **Overfitting Elimination**: Integrate symmetric KL R-Drop consistency regularization and DropEdge to constrain train-val generalization gap to $< 4\%$.

---

## 📋 Phase-by-Phase Implementation Blueprint

```mermaid
flowchart LR
    P1["Phase 1: Relational & Positional Inputs"] --> P2["Phase 2: Subword Morpheme Embeddings"]
    P2 --> P3["Phase 3: R-Drop & DropEdge Regularization"]
    P3 --> P4["Phase 4: Cross-Stream Mamba Co-Scanning"]
    P4 --> P5["Phase 5: Native Graph Denoising Pretraining"]
```

---

### Phase 1: Composite Relational & Traversal-Step Encodings
**Goal**: Feed semantic relations ($r_t$) and hierarchy depths ($d_t$) directly into Mamba, and fix sequence positional encodings.

* **Files Affected**:
  * [`rgssm/data.py`](file:///d:/codes/Antigravity/RGSSM/rgssm/data.py):
    * Update `TraversalStep` and `generate_order_a` / `generate_order_b` to record the exact incoming relation role ID and tree depth for every node step.
    * Update `collate_amr_batch` to produce:
      * `order_a_relation_ids`: `(B, L_A)` tensor of relation vocabulary indices.
      * `order_b_relation_ids`: `(B, L_B)` tensor of relation vocabulary indices.
      * `order_a_depths`: `(B, L_A)` integer tensor of hop distances from root.
      * `order_b_depths`: `(B, L_B)` integer tensor of hop distances from root.
  * [`rgssm/models.py`](file:///d:/codes/Antigravity/RGSSM/rgssm/models.py):
    * Refactor `NodeEmbedding` into `RelationalTraversalEmbedding`:
      * Remove `pos_embed(0..N-1)` from arbitrary node dictionary indices.
      * Add `relation_embed = nn.Embedding(num_relations, d_rel, padding_idx=0)`.
      * Add `depth_embed = nn.Embedding(max_depth + 1, d_depth)`.
      * Add `step_pos_embed = nn.Embedding(max_seq_len, d_model)`.
      * Project composite vector:
        $$u_t = \mathbf{W}_{\text{in}}\left[ e_{\text{concept}}(v_t) \oplus e_{\text{relation}}(r_t) \oplus e_{\text{depth}}(d_t) \right] + \mathbf{P}_t$$
  * [`tests/test_v3_encoder.py`](file:///d:/codes/Antigravity/RGSSM/tests/test_v3_encoder.py):
    * New tests verifying tensor shapes, non-zero gradient flow into relation and depth embeddings, and sequence position monotonicity.

---

### Phase 2: Native Subword & Morpheme Embeddings (0% OOV)
**Goal**: Eliminate the 844 unseen test concepts without importing external language models.

* **Files Affected**:
  * [`rgssm/data.py`](file:///d:/codes/Antigravity/RGSSM/rgssm/data.py):
    * Create `MorphemeConceptVocab`:
      * Decompose concepts: `dispiriting-01` $\rightarrow$ base lemma `dispiriting`, sense suffix `01`.
      * Extract character 3-to-6-grams from base lemma.
      * Hash n-grams into a fixed hash space (e.g., $M = 20,000$ buckets).
    * Collation yields `concept_lemma_ids`, `concept_sense_ids`, and `concept_ngram_ids` with lengths.
  * [`rgssm/models.py`](file:///d:/codes/Antigravity/RGSSM/rgssm/models.py):
    * Update embedding layer:
      $$e_{\text{concept}}(C) = \mathbf{W}_e \left[ \mathbf{E}_{\text{lemma}}(C_{\text{base}}) + \frac{1}{|N|} \sum_{g \in N} \mathbf{E}_{\text{ngram}}(\text{hash}(g)) \right] + \mathbf{E}_{\text{sense}}(s)$$
  * [`tests/test_v3_encoder.py`](file:///d:/codes/Antigravity/RGSSM/tests/test_v3_encoder.py):
    * Test OOV resolution: verify that unseen words produce non-zero, distinct embeddings with cosine similarity matching semantic neighbors (e.g., `captivating-01` vs `captivate`).

---

### Phase 3: Anti-Overfitting Engine (R-Drop & DropEdge)
**Goal**: Restrict model memorization so training accuracy cannot diverge to 94% while validation sits at 81%.

* **Files Affected**:
  * [`rgssm/training.py`](file:///d:/codes/Antigravity/RGSSM/rgssm/training.py):
    * Implement `compute_rdrop_loss(logits_1, logits_2, targets, alpha)`:
      $$\mathcal{L}_{\text{total}} = \frac{1}{2}(\mathcal{L}_{\text{CE}, 1} + \mathcal{L}_{\text{CE}, 2}) + \frac{\alpha}{2}(\mathcal{D}_{\text{KL}}(P_1 \parallel P_2) + \mathcal{D}_{\text{KL}}(P_2 \parallel P_1))$$
    * Update `train_step()` to run dual stochastic forward passes when `use_rdrop=True`.
    * Integrate `DropEdge(p=0.10)` in `AMRDataset`: randomly mask 10% of edges during training batches.
  * [`configs/sst2.yaml`](file:///d:/codes/Antigravity/RGSSM/configs/sst2.yaml):
    * `training.use_rdrop: true`, `training.rdrop_alpha: 2.0`, `training.dropedge: 0.10`.
    * Increase `model.dropout: 0.30`, `training.weight_decay: 0.10`.

---

### Phase 4: Cross-Stream Mamba Co-Scanning
**Goal**: Allow Order A (top-down tree) and Order B (bottom-up reentrancy) to communicate layer-by-layer.

* **Files Affected**:
  * [`rgssm/models.py`](file:///d:/codes/Antigravity/RGSSM/rgssm/models.py):
    * Create `CoScanningRGSSMBackbone`:
      * Replace sequential stacked loops with layer-by-layer execution:
        For layer $l = 1 \dots L$:
        1. Scan Order A $\rightarrow h_A^{(l)}$
        2. Scan Order B (with Reentrancy Bias) $\rightarrow h_B^{(l)}$
        3. Project both to node space via count-normalized `scatter_mean`.
        4. Gated Bilateral Fusion:
           $$\mathbf{G}^{(l)} = \sigma(\mathbf{W}_g [\mathbf{H}_A^{(l)}; \mathbf{H}_B^{(l)}])$$
           $$\tilde{\mathbf{H}}_A^{(l)} = \mathbf{H}_A^{(l)} + \mathbf{G}^{(l)} \odot \mathbf{H}_B^{(l)}, \quad \tilde{\mathbf{H}}_B^{(l)} = \mathbf{H}_B^{(l)} + (1 - \mathbf{G}^{(l)}) \odot \mathbf{H}_A^{(l)}$$
        5. Regather to sequence representations for layer $l+1$.
  * [`tests/test_v3_encoder.py`](file:///d:/codes/Antigravity/RGSSM/tests/test_v3_encoder.py):
    * Verify forward/backward gradient flow through cross-stream gating; confirm $\mathcal{O}(N)$ speed benchmark.

---

### Phase 5: Curriculum Alignment & Native Pretraining
**Goal**: Specialize on complex full-sentence discourse graphs and establish pretrained semantic graph priors.

* **Files Affected**:
  * [`rgssm/training.py`](file:///d:/codes/Antigravity/RGSSM/rgssm/training.py) & [`scripts/train.py`](file:///d:/codes/Antigravity/RGSSM/scripts/train.py):
    * Add `CurriculumSampler`: In Epoch 1, train on all 67K graphs. In Epoch 2+, filter out 1-node fragments (`min_nodes >= 3`), focusing gradients on multi-node sentence reasoning.
    * Link native masked concept denoising pretraining via [`scripts/pretrain.py`](file:///d:/codes/Antigravity/RGSSM/scripts/pretrain.py) with downstream classifier fine-tuning.

---

## 🎯 Master Implementation Checklist & TODO List

### Phase 1: Composite Relational & Traversal Encodings
- [x] **Data Pipeline Updates (`rgssm/data.py`)**:
  - [x] Add `edge_role` and `depth` tracking in `TraversalStep`.
  - [x] Add relation ID mapping and depth lists in `DualTraversal`.
  - [x] Update `collate_amr_batch` to pad and emit `order_a_relation_ids`, `order_b_relation_ids`, `order_a_depths`, and `order_b_depths`.
- [x] **Model Architecture Updates (`rgssm/models.py`)**:
  - [x] Implement `RelationalSequenceComposer` with relation, depth, and step-position embeddings.
  - [x] Update `RGSSMBackbone.forward` to compose $u_t$ using the new relational features.
  - [x] Add linear projection $\mathbf{W}_{\text{in}}$ mapping composite features to `d_model`.
- [x] **Verification & Testing**:
  - [x] Create `tests/test_v3_encoder.py` testing relational tensor batching and shapes.
  - [x] Confirm all existing tests (123 total) pass with 100% success without regression.

### Phase 2: Native Subword & Morpheme Tokenization (0% OOV)
- [x] **Vocab & Extraction (`rgssm/data.py`)**:
  - [x] Implement PropBank sense suffix parser (`re.search(r'-(\d{2,3})$')`).
  - [x] Implement character n-gram extractor ($n \in [3, 6]$) and CRC32 bucket hashing ($M=20,000$).
  - [x] Build `MorphemeConceptVocab` and `extract_morpheme_info` supporting zero-OOV fallback.
- [x] **Embedding Layer (`rgssm/models.py`)**:
  - [x] Integrate n-gram hash lookup table and sense embedding table into `NodeEmbedding`.
  - [x] Test OOV coverage: ensure unseen test concepts yield rich vectors and high cosine similarity with morphological stems.

### Phase 3: Anti-Overfitting Suite (R-Drop & DropEdge)
- [x] **R-Drop Loss (`rgssm/training.py`)**:
  - [x] Implement symmetric KL divergence loss function (`compute_rdrop_loss`).
  - [x] Update `train_step` to execute dual forward passes with independent dropout masks.
  - [x] Add `training.use_rdrop` flag in `TrainingConfig` and `configs/sst2.yaml`.
- [x] **DropEdge (`rgssm/data.py`)**:
  - [x] Implement stochastic edge, relation, and alternate path masking during training collation.
- [x] **Regularization Hyperparameters**:
  - [x] Set `dropout: 0.30`, `weight_decay: 0.10`, `label_smoothing: 0.15`, `use_rdrop: true`, `rdrop_alpha: 2.0`, `dropedge: 0.10` in `configs/sst2.yaml`.

### Phase 4: Cross-Stream Mamba Co-Scanning
- [x] **Layer-by-Layer Backbone (`rgssm/models.py`)**:
  - [x] Implement `CrossStreamGate` bilateral gated cross-fusion module.
  - [x] Implement interleaved co-scanning execution loop in `RGSSMBackbone`.
  - [x] Benchmark execution latency and verify VRAM stays $< 2.5\text{ GB}$ on RTX 3050 (measured: 42.31 MB).

### Phase 5: Curriculum Alignment & Evaluation Gate
- [x] **Training Curriculum (scripts/train.py, 
gssm/training.py, 
gssm/data.py)**:
  - [x] Implement two-phase dataset filtering (warmup on all $\rightarrow$ focus on sentences $\ge 3$ nodes).
  - [x] Unit test ilter_by_node_count and curriculum transition in RGSSMTrainer.
- [ ] **Benchmark Evaluation & Full Training Run**:
  - [ ] Train v3 encoder model on SST-2 with full suite (composite encodings + morphemes + R-drop + co-scanning + curriculum).
  - [ ] Evaluate checkpoint on 	est_labeled.penman (1,821 graphs).
  - [ ] Track generalization gap: ensure 	rain_acc - val_acc <= 4%.
  - [ ] Track Negation accuracy parity with non-negated graphs.
