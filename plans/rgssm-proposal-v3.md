# RGSSM v3: Deepening Pure Graph State-Space Reasoning via Relational Traversal Inputs, Cross-Stream Mamba Co-Scanning, and Morpheme Embeddings

**Document Version:** 3.0 (Pure Standalone Architecture & Generalization Specification)  
**Date:** October 31, 2026  
**Primary Artifacts:**  
- Architecture Comparison: [`plans/pla_v2_v3_comparison.md`](file:///d:/codes/Antigravity/RGSSM/plans/pla_v2_v3_comparison.md)  
- Prior Specification: [`plans/rgssm-proposal-v2.md`](file:///d:/codes/Antigravity/RGSSM/plans/rgssm-proposal-v2.md)  
- Codebase Package: [`rgssm/`](file:///d:/codes/Antigravity/RGSSM/rgssm) (Flat 7-Module Architecture)  
- Test Suite: [`tests/`](file:///d:/codes/Antigravity/RGSSM/tests) (116 Passing Automated Unit & Integration Tests)  

---

## Abstract

Selective State-Space Models (SSMs), notably Mamba, achieve long-range sequential modeling at strictly linear $\mathcal{O}(N)$ computational complexity. **RGSSM v2** successfully adapted selective recurrence to Abstract Meaning Representation (AMR) graphs by introducing complementary dual traversals (**Order A** and **Order B**) with an $\mathcal{O}(r)$ sparse step-size bias ($\Delta_t$) at reentrant nodes, achieving **81.08%** validation accuracy and **77.38%** test accuracy on SST-2 binary classification while operating as a 100% pure-PyTorch engine.

However, empirical diagnosis of RGSSM v2 reveals three fundamental architectural bottlenecks that cap generalization and trigger overfitting:
1. **Blind Traversal Steps**: The primary Mamba scan receives only concept token IDs; incoming edge relations (e.g., `:ARG0`, `:ARG1`, `:polarity`, `:degree`) and hierarchical tree depths are omitted from the recurrence input, forcing the model to infer relations purely from linear sequence proximity.
2. **Positional Scrambling**: Learned positional embeddings were tied to arbitrary graph dictionary declaration indices rather than true traversal sequence steps, injecting scrambled positional noise along sequence paths.
3. **Isolated Dual Streams & Vocabulary Attrition**: Order A and Order B operate in total isolation across all $L$ layers without intermediate communication, while atomic whole-concept embedding tables cause an 18.9% Out-Of-Vocabulary (OOV) rate on unseen test concepts (mapping 844 test concepts to `<unk>`).

This specification introduces **RGSSM v3**, a fully pure, self-contained architecture that refrains from external language model dependencies (no BERT/RoBERTa/DeBERTa hybrids) and instead maximizes the intrinsic mathematical power of graph state-space reasoning:
1. **Composite Relational-Traversal Encodings**: Sequences are formed by composing concept representations with explicit parent relation labels, tree depths, and true step-order positional vectors:
   $$u_t = \mathbf{W}_{\text{in}} \left[ e_{\text{concept}}(v_t) + e_{\text{relation}}(r_t) + e_{\text{depth}}(d_t) \right] + P_t$$
2. **Native Subword & Morpheme Decomposition**: Resolves OOV completely (0% `<unk>`) via character n-gram and PropBank frame decomposition (`lemma + sense + morphemes`), guaranteeing meaningful continuous representations for all English vocabulary without external models.
3. **Layer-by-Layer Cross-Stream Mamba Co-Scanning**: Replaces late pooling with interleaved cross-traversal gated message passing between Order A (top-down syntactic DFS) and Order B (bottom-up reentrant DFS) at every layer.
4. **Graph-Level Regularization (R-Drop & DropEdge)**: Employs symmetric bidirectional KL divergence consistency and edge dropout to eliminate the 94% train vs. 81% validation overfit gap.

RGSSM v3 preserves the strictly linear $\mathcal{O}(N)$ time and $\mathcal{O}(N \cdot D)$ memory complexity bounds while scaling expressiveness to match benchmark demands.

---

## 1. Empirical Diagnosis of RGSSM v2

The transition from v2 to v3 is grounded in empirical findings from real-world SST-2 training runs (`checkpoints/prev_models/311026_1830/log.txt`):

```
Training Steps:    6,200 steps (~3 epochs of SST-2)
Train Accuracy:    93.9% (Loss: 0.3049)
Peak Val Accuracy: 81.08% (Step 4200, Val Loss: 0.4485)
Final Val Acc:     79.24% (Step 6200, Early Stopping triggered)
Test Accuracy:     77.38% (1409 / 1821 correct)
```

Fine-grained analysis of predictions reveals both the strengths of v2 and its architectural limits:

| Dimension | Observation in v2 | Root Cause |
|---|---|---|
| **Negation Gain** | Accuracy on negated sentences jumped from **72.08% to 75.45%** (+3.37%). | Adding explicit `:polarity -` leaf nodes restored negated semantic pathways in the graph. |
| **Overfitting Gap** | Severe divergence after step 4200 (Train 93.9% vs. Val 81.08% vs. Test 77.38%). | 12.6M parameters memorizing 67K small graphs; absence of consistency regularization (R-Drop). |
| **OOV Vulnerability** | 844 test concepts (18.9%) never appeared in `train.penman`. | Concept lookup table maps all 844 unseen concepts to `<unk>`, blinding the model on rare adjectives/verbs. |
| **Edge Role Blindness** | Model struggles with role-reversal queries (e.g., *dog bites man* vs. *man bites dog*). | Edge relation labels (`:ARG0` vs `:ARG1`) were omitted from Order A Mamba input tokens. |
| **Positional Scrambling** | Sequence input lacked traversal-step order; instead used dictionary declaration index. | `pos_embed(0..N-1)` was added to node definitions before traversal gathering, scrambling sequence order. |

---

## 2. Architectural Blueprint: RGSSM v3

```mermaid
flowchart TD
    subgraph DataRepresentation["1. Relational Graph Decomposition"]
        G["Raw AMR Graph G = (V, E, R)"] --> M["Morpheme/Subword Decomposition (0% OOV)"]
        G --> TA["Order A: Syntactic DFS Traversal"]
        G --> TB["Order B: Reentrant Alternate DFS Traversal"]
        G --> TR["Entry Edge Relations: r_t in R"]
        G --> TD["Tree Depth Levels: d_t in {0..max_depth}"]
    end

    subgraph InputComposition["2. Composite Input Construction"]
        M --> CompA["u_A,t = W_in [e_concept(v) + e_rel(r) + e_depth(d)] + P_t"]
        TR --> CompA
        TD --> CompA
        M --> CompB["u_B,t = W_in [e_concept(v) + e_rel(r) + e_depth(d)] + P_t"]
        TR --> CompB
        TD --> CompB
    end

    subgraph CoScanningBackbone["3. Cross-Stream Mamba Co-Scanning (Layer l = 1..L)"]
        CompA --> Layer1A["Mamba A Layer l"]
        CompB --> Layer1B["Mamba B Layer l (with Reentrancy Bias)"]
        Layer1A --> Scatter["Node Space Scatter: h_A, h_B"]
        Layer1B --> Scatter
        Scatter --> CrossGate["Interleaved Gated Cross-Fusion"]
        CrossGate --> Gather["Regather to Sequence A & B"]
        Gather --> LayerNext["Next Mamba Layer l+1 ..."]
    end

    subgraph ReadoutRegularization["4. Readout & Anti-Overfit Engine"]
        LayerNext --> AttnReadout["Attention Graph Readout Head"]
        AttnReadout --> RDrop["R-Drop Consistency Loss: D_KL(P_1 || P_2)"]
        RDrop --> OutLogits["Calibrated Sentiment Logits (Target: 90%+ Pure)"]
    end
```

---

## 3. Mathematical Formulation of v3 Upgrades

### 3.1 Composite Relational-Traversal Encodings

In RGSSM v2, the input vector for a node in a sequence was simply:
$$x_i = \text{LayerNorm}\left( e_{\text{concept}}(v_i) + e_{\text{dict\_pos}}(i) \right)$$
where $i$ is the variable index in the PENMAN file, and $e_{\text{dict\_pos}}(i)$ is arbitrary with respect to traversal ordering.

In **RGSSM v3**, each sequence step $t \in [0, L-1]$ explicitly encodes semantic identity, relational entry role, hierarchy, and traversal progression:

$$u_t = \mathbf{W}_{\text{in}} \left( e_{\text{concept}}(v_{\pi(t)}) \oplus e_{\text{relation}}(r_{\pi(t)}) \oplus e_{\text{depth}}(d_{\pi(t)}) \right) + \mathbf{P}_t$$

Where:
* $v_{\pi(t)}$: The concept node visited at sequence step $t$.
* $r_{\pi(t)} \in \mathcal{R}$: The relation label on the incoming edge through which node $v_{\pi(t)}$ was entered during traversal $\pi$ (e.g., `:polarity`, `:ARG0`, `:manner`). For root, $r = \text{ROOT}$.
* $d_{\pi(t)} \in \mathbb{N}$: The hop distance of node $v_{\pi(t)}$ from the graph root.
* $\mathbf{P}_t \in \mathbb{R}^D$: A sinusoidal or learned step-order positional vector corresponding directly to position $t$ in sequence $\pi$.
* $\mathbf{W}_{\text{in}} \in \mathbb{R}^{D \times (D_c + D_r + D_d)}$: Linear projection fusing concept, relation, and depth spaces into the model dimension $D$.

---

### 3.2 Native Subword & Morpheme Tokenization (0% OOV)

To eliminate the 844 OOV concepts without importing external language models, RGSSM v3 introduces a **native compositional concept embedding layer**:

Every AMR concept string $C$ is decomposed into:
1. **PropBank Sense Suffix**: e.g., `-01`, `-02` $\rightarrow$ mapped to a compact sense embedding $e_{\text{sense}} \in \mathbb{R}^{D_s}$ ($|\mathcal{S}| \approx 100$).
2. **Base Lemma**: e.g., `dispiriting-01` $\rightarrow$ `dispiriting`.
3. **Character n-grams**: Substrings of length $n \in \{3, 4, 5, 6\}$ extracted from the base lemma (e.g., `<di`, `disp`, `spir`, `riti`, `ing>`).

The representation is computed as:
$$e_{\text{concept}}(C) = \mathbf{W}_e \left[ \mathbf{E}_{\text{lemma}}(C_{\text{base}}) + \frac{1}{|N(C_{\text{base}})|} \sum_{g \in N(C_{\text{base}})} \mathbf{E}_{\text{ngram}}(\text{hash}(g)) \right] + e_{\text{sense}}(s)$$

* **Guaranteed Coverage**: Unseen concepts at test time (such as `unflinchingly` or `mesmerizing`) inherit representations from shared morphological stems (`flinch`, `mesmer`) and affixes (`un-`, `-ing`, `-ly`).
* **Zero Parameter Bloat**: The n-gram embedding table uses a fixed hashed bucket size (e.g., 20,000 buckets $\times$ 64d), entirely native to PyTorch.

---

### 3.3 Layer-by-Layer Cross-Stream Mamba Co-Scanning

In v2, Order A and Order B traversed the entire $L$-layer network independently. In **v3**, dual traversals engage in **interleaved cross-stream co-scanning**:

Let $h_{A, t}^{(l)}$ and $h_{B, t}^{(l)}$ denote the hidden states at layer $l$ for sequences A and B.

At the conclusion of each Mamba layer $l$:
1. **Node Space Projection**: Scatter sequence representations back to canonical node space $\mathcal{V}$:
   $$\mathbf{H}_A^{(l)} = \text{scatter\_mean}(h_A^{(l)}, \text{order\_a\_indices})$$
   $$\mathbf{H}_B^{(l)} = \text{scatter\_mean}(h_B^{(l)}, \text{order\_b\_indices})$$
2. **Gated Bilateral Fusion**:
   $$\mathbf{G}^{(l)} = \sigma\left( \mathbf{W}_g \left[ \mathbf{H}_A^{(l)} \,\|\, \mathbf{H}_B^{(l)} \right] \right)$$
   $$\tilde{\mathbf{H}}_A^{(l)} = \mathbf{H}_A^{(l)} + \mathbf{G}^{(l)} \odot \mathbf{H}_B^{(l)}$$
   $$\tilde{\mathbf{H}}_B^{(l)} = \mathbf{H}_B^{(l)} + (1 - \mathbf{G}^{(l)}) \odot \mathbf{H}_A^{(l)}$$
3. **Sequence Regathering**:
   $$u_{A, t}^{(l+1)} = \text{gather}(\tilde{\mathbf{H}}_A^{(l)}, \text{order\_a\_indices})$$
   $$u_{B, t}^{(l+1)} = \text{gather}(\tilde{\mathbf{H}}_B^{(l)}, \text{order\_b\_indices})$$

This mechanism ensures that top-down syntactic flow (Order A) and bottom-up reentrant routing (Order B) calibrate each other at every representation depth.

---

### 3.4 Regularization & Overfitting Elimination (R-Drop & DropEdge)

To eliminate the divergence where training accuracy reached 93.9% while validation stalled at 81%, v3 integrates two structural regularizers:

#### 1. R-Drop Consistency Regularization
For each input graph batch $\mathcal{B}$, evaluate the model twice under distinct random dropout seeds:
$$P_1 = \text{Softmax}(\text{RGSSM}_{\theta_1}(\mathcal{B})), \quad P_2 = \text{Softmax}(\text{RGSSM}_{\theta_2}(\mathcal{B}))$$

The overall loss balances supervised classification with bidirectional Kullback-Leibler divergence:
$$\mathcal{L}_{\text{total}} = \frac{1}{2}\left(\mathcal{L}_{\text{CE}}(P_1, Y) + \mathcal{L}_{\text{CE}}(P_2, Y)\right) + \frac{\alpha}{2}\left(\mathcal{D}_{\text{KL}}(P_1 \parallel P_2) + \mathcal{D}_{\text{KL}}(P_2 \parallel P_1)\right)$$

* By forcing the model's stochastic sub-networks to output consistent prediction distributions, R-Drop effectively regularizes the continuous recurrence matrices against memorization.

#### 2. DropEdge Augmentation
During training, each graph undergoes edge dropout with probability $p_e = 0.10$. Non-reentrant and attribute edges are stochastically omitted, forcing the Mamba recurrence to learn robust semantic pathways rather than relying on deterministic traversal order memorization.

---

## 4. Formal Complexity and Invariant Analysis

### Theorem 1: Strictly Linear Scaling Invariant
*Let $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathcal{R})$ be an AMR graph with $N = |\mathcal{V}|$ nodes, $E = |\mathcal{E}|$ edges, and $r = |\mathcal{V}_{\text{reentrant}}|$ reentrant nodes. The computational time and memory complexity of RGSSM v3 remains strictly $\mathcal{O}(N)$.*

*Proof Sketch:*
1. **Composite Input Construction**: Embedding concept tokens, relations, depths, and step positions takes $\mathcal{O}(N \cdot D)$ time.
2. **Selective Scan**: For sequence lengths $L_A, L_B \le 2N$, each bidirectional Mamba scan computes $L$ steps of state recurrence $\mathcal{O}(L \cdot D \cdot d_{\text{state}})$, which is $\mathcal{O}(N)$ for fixed $D$ and $d_{\text{state}}$.
3. **Cross-Stream Scattering & Gathering**: `scatter_mean` and `gather` operations run in $\mathcal{O}(L \cdot D) = \mathcal{O}(N \cdot D)$ time.
4. **Reentrancy Bias**: Computed exclusively at reentrant steps with cost $\mathcal{O}(r \cdot D_{\text{inner}})$, where $r \le N$.
5. **Attention Readout**: Single global query attending over $N$ nodes requires $\mathcal{O}(1 \cdot N \cdot D)$ time.
6. Total time complexity is $\mathcal{O}(L_{\text{layers}} \cdot N \cdot D)$, which is strictly linear in graph size $N$. Memory footprint is bounded by $\mathcal{O}(N \cdot D)$. $\blacksquare$

---

## 5. Implementation Roadmap for RGSSM v3

| Phase | Milestone | Core Changes | Expected Accuracy |
|---|---|---|---|
| **Phase 1** | **Composite Relational Inputs** | Update `data.py` collation to yield `relation_ids`, `depths`, and sequence-step `positions`. Update `models.py` to construct $u_t$. | **79% – 82%** |
| **Phase 2** | **Subword Morpheme Embedding** | Implement native n-gram hash hashing in `NodeEmbedding`. Strip sense suffixes. Verify 0% OOV on test set. | **82% – 85%** |
| **Phase 3** | **R-Drop & DropEdge Regularization** | Implement symmetric KL R-Drop loss in `training.py`. Integrate `DropEdge(0.1)` in `AMRDataset`. | **85% – 88%** |
| **Phase 4** | **Cross-Stream Mamba Co-Scanning** | Implement layer-by-layer `scatter_mean` $\rightarrow$ gated cross-fusion $\rightarrow$ `gather` in `RGSSMBackbone`. | **88% – 91%+** |
| **Phase 5** | **Native Graph Denoising Pretraining** | Pretrain RGSSM backbone on 67K graphs with 15% masked concept prediction via `DenoisingHead` prior to SST-2 fine-tuning. | **92% – 94%+** |

---

## 6. Verification and Regression Criteria

1. **Zero External Hybrid Dependency**: Complete execution without importing HuggingFace transformers or external PLM weights.
2. **All 116 Unit Tests Retained**: Full backward compatibility verified through `pytest tests/`.
3. **Train-Val Convergence Parity**: Training accuracy must remain within 4% of validation accuracy throughout training, confirming zero overfit divergence.
4. **Negation Parity**: Accuracy on negated sentences must remain within 1.0% of non-negated sentences.

