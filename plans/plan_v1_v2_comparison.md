Here is a detailed comparison between the **Original Proposal ([`plans/rgssm-proposal.md`](file:///d:/codes/Antigravity/RGSSM/plans/rgssm-proposal.md))** and **Proposal v2 ([`plans/rgssm-proposal-v2.md`](file:///d:/codes/Antigravity/RGSSM/plans/rgssm-proposal-v2.md))**:

---

### 📊 Side-by-Side Comparison

| Feature / Dimension | Original Proposal (v1) | Proposal v2 (Updated) |
|---|---|---|
| **Maturity & Scope** | Conceptual research proposal outlining theoretical goals. | Complete, verified technical specification grounded in a fully implemented, tested codebase (107 tests passing). |
| **Selective Scan Engine** | Assumed reliance on external compiled C++/CUDA binaries (`mamba-ssm`). | **100% Pure-PyTorch Engine**: Formulates exact analytical discretization equations with zero compiled C++ build dependencies. |
| **Reentrancy Bias Math** | High-level conceptual idea of adding a bias vector to step-size. | **Exact Mathematical Formulation**: Defines the projection MLP $f_{\text{reentrant}}(v)$, feature vector $[n_{\text{alt}}, e_{\text{rel}}, e_{\text{hop}}]$, and dynamic continuous offset $\Delta'_t = \text{Softplus}(\text{Linear}(x_t) + \text{Bias}(v))$. |
| **Graph Robustness** | Assumed all graphs are well-formed trees/DAGs. | **Weak Connectivity Guarantee**: Specifies automatic graph repair connecting unreachable fragments to root via fallback `:rel` edges. |
| **Canonical Node Projection** | Conceptual node sequence matching. | **Count-Normalized `scatter_mean`**: Mathematically specifies count-weighted accumulation for bijective and multi-visit graph traversals. |
| **Pretraining Objective** | Undecided/suggestive (either AMR-to-text generation or auto-encoding). | **Formal Masked Concept Denoising**: Exact 15% BERT-style corruption protocol (80% `[MASK]`, 10% random, 10% identity) with loss computed strictly on corrupted tokens. |
| **Evaluation Framework** | High-level suggestion of reentrancy bucketing. | **Multi-Axis Bucketed Matrix**: Orthogonal 2D matrix crossing Reentrancy Tiers ($r \in \{0, 1, 2, 3+\}$) with Dependency Length Tiers ($\text{dist} \le 5$, $6\text{--}15$, $\ge 16$ hops). |
| **Baselines Specification** | Assumed external GNN and Graph Transformer libraries. | **Self-Contained Baselines**: Full internal specifications for normalized GCN, multi-head GAT, and Cai & Lam's Graph Transformer. |
| **Complexity Analysis** | Stated $\mathcal{O}(N)$ informally. | **Formal Proof (Theorem 1)**: Mathematical proof establishing global $\mathcal{O}(N)$ time and $\mathcal{O}(N \cdot D)$ memory complexity bounds. |
| **Diagrams & Visuals** | Single external Mermaid flowchart. | **Multi-View Visual Suite**: Modular Mermaid diagrams for end-to-end 7 stages, dual DFS routing, selective scan block, and attention pooling. |

---

### 🔍 Key Thematic Upgrades in Proposal v2

#### 1. Zero External C++/CUDA Dependency (Pure PyTorch)
- **v1**: Depended on `selective_scan_cuda` and `causal-conv1d`, which required complex C++ build isolation flags and failed on CPU / non-CUDA environments.
- **v2**: Standardizes on a **pure-PyTorch selective scan block** that is 100% portable, running identically on CPU, CUDA GPUs, and Apple Silicon MPS.

#### 2. Concrete Reentrancy Step-Size ($\Delta_t$) Bias Formulation
- **v1**: Described the bias qualitatively.
- **v2**: Provides the explicit mathematical formulation:
  $$f_{\text{reentrant}}(v_i) = [n_{\text{alt}} \,\|\, e_{\text{rel}}(r_1) \,\|\, e_{\text{hop}}(\text{hop}_1)]$$
  $$\text{Bias}(v_i) = \mathbb{I}(v_i \in \mathcal{V}_{\text{reentrant}}) \cdot \text{MLP}(f_{\text{reentrant}}(v_i))$$
  $$\Delta'_t = \text{Softplus}\left(\text{Linear}(x_t) + \text{Bias}(v_{\pi(t)})\right)$$
  proving that the additional computational overhead is strictly bounded by $\mathcal{O}(r)$, where $r = |\mathcal{V}_{\text{reentrant}}| \ll N$.

#### 3. Automated Graph Connectivity & Sequence Reconstruction
- **v1**: Did not address fragmented graphs or how to aggregate representations when nodes are visited multiple times in complex traversals.
- **v2**: Adds:
  1. Automated weak connectivity repair for disconnected AMR parses.
  2. Count-normalized `scatter_mean` formulation ($Y = \sum X_i / \text{count}$) ensuring exact canonical graph reconstruction.

#### 4. Explicit Pretraining Protocol & Readout Heads
- **v1**: Left pretraining details to future phases.
- **v2**: Fully specifies the **Masked Concept Denoising pretraining task** with corruption probability $p=0.15$ and selective cross-entropy loss computation, along with downstream classification and sequence decoding heads.

#### 5. Multi-Axis Empirical Benchmark Design
- **v1**: Mentioned testing on reentrancy buckets.
- **v2**: Establishes a rigorous **2D evaluation matrix** testing both **reentrancy degree** and **maximum dependency length**, enabling direct empirical validation of long-range reasoning (hypotheses H1–H4).