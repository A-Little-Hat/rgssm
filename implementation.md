# RGSSM v3: Pure Graph State-Space Encoder Implementation Plan & Master TODO List

> **Note**: The primary specification and implementation plan is maintained in [`plans/implementation.md`](file:///d:/codes/Antigravity/RGSSM/plans/implementation.md). This file is a workspace-root copy for direct access.

**Target:** Transform RGSSM into a state-of-the-art, 100% pure-PyTorch bidirectional Graph State-Space Encoder, justified empirically on SST-2 binary sentiment classification (`num_classes: 2`) without relying on any external pretrained language models (zero BERT/DeBERTa hybrids) and eliminating overfitting.

**Specification Reference:** [`plans/rgssm-proposal-v3.md`](file:///d:/codes/Antigravity/RGSSM/plans/rgssm-proposal-v3.md)  
**Comparison Reference:** [`plans/pla_v2_v3_comparison.md`](file:///d:/codes/Antigravity/RGSSM/plans/pla_v2_v3_comparison.md)  
**Current Baseline:** 77.38% Test Acc (1409/1821), 81.08% Val Acc (Step 4200), 93.9% Train Acc (Overfit).

---

## 📋 Quick Phase Summary

1. **Phase 1: Composite Relational & Traversal Encodings** — $u_t = \mathbf{W}_{\text{in}}[v_t \oplus r_t \oplus d_t] + P_t$. Gives Mamba eyes for incoming edge roles and true sequence step positions.
2. **Phase 2: Native Subword & Morpheme Tokenization** — Character n-grams + PropBank sense suffixes. Eliminates all 844 test OOV concepts (**0% `<unk>`**) natively.
3. **Phase 3: Anti-Overfitting Engine** — R-Drop symmetric KL consistency loss + DropEdge (10%). Eliminates the 94% train vs. 81% val gap.
4. **Phase 4: Cross-Stream Mamba Co-Scanning** — Layer-by-layer interleaved gated fusion between Order A and Order B.
5. **Phase 5: Curriculum Alignment & Native Pretraining** — Transition from phrases to full discourse graphs + native masked concept denoising.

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
