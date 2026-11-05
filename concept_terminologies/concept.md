# RGSSM Concept & Terminology Glossary
## Comprehensive Reference from Foundational Concepts to Advanced Architectural Mechanics

**Document ID:** `RGSSM-CONCEPT-GLOSSARY-2026-11-05`  
**Location:** `concept_terminologies/concept.md`  
**Subject:** Reentrant Graph Selective State-Space Model (RGSSM) Architecture & Ecosystem  
**Target Audience:** Researchers, ML Engineers, System Architects

---

## Table of Contents
1. [Foundational Graph & Semantic Theory](#1-foundational-graph--semantic-theory)
2. [State-Space Models & Continuous Recurrence Foundations](#2-state-space-models--continuous-recurrence-foundations)
3. [Graph Representation Learning & The Trilemma](#3-graph-representation-learning--the-trilemma)
4. [RGSSM Serialization & Tokenization Architecture](#4-rgssm-serialization--tokenization-architecture)
5. [State-Space Modulation & Recurrent Scanning Mechanics](#5-state-space-modulation--recurrent-scanning-mechanics)
6. [Reentrancy & Structural Inductive Biases](#6-reentrancy--structural-inductive-biases)
7. [Algebraic Invariants & Mathematical Mechanics](#7-algebraic-invariants--mathematical-mechanics)
8. [Readout, Pooling & Graph Aggregation](#8-readout-pooling--graph-aggregation)
9. [Training Dynamics, Regularization & Optimization](#9-training-dynamics-regularization--optimization)
10. [Hardware, Collation & Inference Runtime](#10-hardware-collation--inference-runtime)

---

## 1. Foundational Graph & Semantic Theory

### Abstract Meaning Representation (AMR)
A rooted, directed, acyclic graph (DAG) formalism for natural language semantics that abstracts away syntactic idiosyncrasies. Vertices represent concepts (entities, events, states), and labeled directed edges represent semantic relations between them (e.g., who did what to whom).

### PENMAN Notation
A serialized linear text format used to represent AMR graphs using nested parenthetical structures. Indentation and parentheses denote tree hierarchy, node identifiers denote instances, and slash delimiters define concepts (e.g., `(l / like-01 :ARG0 (b / boy) :ARG1 (g / girl))`).

### Semantic Directed Acyclic Graph (DAG)
A graph structure containing directed edges and no directed cycles, where nodes encode linguistic or logical predicates and attributes, and edges represent predicate-argument dependencies.

### Reentrancy (Reentrant Node)
A topological phenomenon in AMR graphs where a single node has an in-degree greater than 1 ($d_{\text{in}}(v) \ge 2$), meaning it is targeted by multiple incoming edges from different parent nodes. Linguistically, reentrancies model phenomena such as coreference, anaphora, control structures, and shared arguments.

### PropBank Frame & Sense
A standardized semantic predicate lexicon derived from the Proposition Bank. Concepts are suffixed with numbered senses (e.g., `like-01`, `recommend-01`, `give-01`) that index precise semantic role sets defining valid arguments (`:ARG0`, `:ARG1`, etc.).

### Core vs. Non-Core Semantic Roles
* **Core Roles (`:ARG0` through `:ARG5`):** Syntactically and semantically obligatory arguments defined specifically by a PropBank frame (e.g., `:ARG0` = agent, `:ARG1` = patient/theme).
* **Non-Core / Adjunct Roles (`:time`, `:location`, `:manner`, `:purpose`, `:concession`):** General semantic modifiers applicable across arbitrary predicates.

### Root Node (Semantic Anchor)
The top-level governing vertex of an AMR graph ($v_{\text{root}}$) representing the primary event, speech act, or state of the sentence, from which all other concepts are reachable via directed or inverted paths.

### Inverted Roles (`:*-of`)
Relations with an `-of` suffix (e.g., `:ARG0-of`, `:consist-of`) that semantically reverse the direction of an edge, allowing passive or topical perspectives without violating the single-root DAG structure.

### Canonical Graph Traversal
A deterministic rule-based ordering used to convert non-linear graph topologies into sequential vertex orders while preserving topological adjacency and hierarchical dependencies.

---

## 2. State-Space Models & Continuous Recurrence Foundations

### Continuous-Time Linear Time-Invariant (LTI) System
A classical dynamical system that maps a continuous 1D input signal $u(t) \in \mathbb{R}$ to a continuous output signal $y(t) \in \mathbb{R}$ via an implicit $N$-dimensional latent state variable $h(t) \in \mathbb{R}^N$:
$$\frac{d}{dt}h(t) = \mathbf{A} h(t) + \mathbf{B} u(t), \quad y(t) = \mathbf{C} h(t) + \mathbf{D} u(t)$$

### Transition Matrix $\mathbf{A}$
The system transition matrix $\mathbf{A} \in \mathbb{R}^{N \times N}$ governing the internal autonomous continuous dynamics and decay rates of the hidden state vectors.

### Input Projection Matrix $\mathbf{B}$
The matrix $\mathbf{B} \in \mathbb{R}^{N \times 1}$ that projects incoming continuous input signals into the latent state-space coordinate system.

### Output Projection Matrix $\mathbf{C}$
The matrix $\mathbf{C} \in \mathbb{R}^{1 \times N}$ that reads out the latent state vector into the observable output space.

### Feedthrough Matrix $\mathbf{D}$
The direct skip-connection scalar or diagonal matrix $\mathbf{D} \in \mathbb{R}$ that routes the instantaneous input directly to the output without passing through the hidden state.

### Zero-Order Hold (ZOH) Discretization
A discretization transformation assuming the continuous input signal remains piecewise constant over sampling intervals $[t, t + \Delta_t)$. The continuous matrices $(\mathbf{A}, \mathbf{B})$ transform into discrete recurrence operators $(\mathbf{\bar{A}}, \mathbf{\bar{B}})$:
$$\mathbf{\bar{A}} = \exp(\Delta_t \mathbf{A}), \quad \mathbf{\bar{B}} = (\Delta_t \mathbf{A})^{-1} (\exp(\Delta_t \mathbf{A}) - \mathbf{I}) \cdot (\Delta_t \mathbf{B})$$

### Sampling Step Size ($\Delta_t$ / Delta)
The time-scale parameter governing how much weight the system assigns to the current input versus how much it retains or fades the existing latent state. High $\Delta_t$ forces state updates; low $\Delta_t$ preserves existing historical memory.

### Selective State-Space Model (Mamba)
A non-LTI state-space architecture where discretization parameters $\mathbf{B}$, $\mathbf{C}$, and $\Delta_t$ are dynamic functions of the current input token $x_t$ rather than fixed global constants. This allows the model to selectively filter out noise and retain salient context.

### HiPPO (High-Order Polynomial Projection Operators)
A mathematical framework for maintaining an optimal continuous online compression of past inputs onto a basis of orthogonal polynomials (e.g., Legendre polynomials), ensuring non-decaying memory across long sequences.

### Associative Scan (Parallel Prefix Scan)
An efficient algorithmic formulation of linear recurrences with associative binary operators that computes all prefix states in $\mathcal{O}(\log L)$ parallel steps on GPUs instead of $\mathcal{O}(L)$ sequential steps.

### State Contraction
A property where the spectral radius of the discrete transition operator satisfies $\rho(\mathbf{\bar{A}}) < 1$, preventing numerical explosion and ensuring numerical stability over arbitrary sequence lengths.

---

## 3. Graph Representation Learning & The Trilemma

### The Graph-Sequence Trilemma
The fundamental engineering and mathematical trade-off among standard neural architectures when modeling structured graphs:
1. **Message-Passing GNNs:** Local $\mathcal{O}(|V| + |E|)$ complexity, but suffer from catastrophic over-squashing and over-smoothing across multi-hop dependencies.
2. **Graph Transformers:** Global all-pairs interaction, but incur quadratic $\mathcal{O}(N^2)$ computation and discard directional edge bias unless patched with dense positional heuristics.
3. **Sequential RNNs / LSTMs:** Linear time $\mathcal{O}(N)$, but suffer exponential gradient vanishing across graph traversal paths.

### Over-Squashing
The loss of informational capacity in message-passing GNNs when exponentially many multi-hop neighbor features are compressed into fixed-size node vectors over graph radius $r$, heavily exacerbated at topological bottlenecks.

### Over-Smoothing
The degradation observed in deep GNNs where node representations converge toward identical, indistinguishable mean vectors due to repeated uniform Laplacian smoothing.

### Weisfeiler-Lehman (1-WL) Test
A combinatorial graph isomorphism test based on iterative color refinement. Traditional message-passing GNNs are upper-bounded in expressive power by the 1-WL test, limiting their ability to count triangles, cliques, or distinguish non-isomorphic regular graphs.

### DropEdge
A graph regularization technique that randomly removes a fraction $p_{\text{edge}}$ of edges during each training step to prevent over-smoothing, reduce structural co-adaptation, and act as a message-passing regularizer.

---

## 4. RGSSM Serialization & Tokenization Architecture

### Dual-Stream Graph Serialization
The deterministic process of converting a 2D directed graph into two complementary 1D token sequences ($\text{Seq}_A$ and $\text{Seq}_B$) that capture distinct topological aspects of the graph simultaneously.

### Order A (Depth-First Search / DFS with Backtracking)
A serialization path that traverses deepest into each branch first, inserting explicit `)` return tokens during backtracking. This sequence preserves local hierarchical scopes, clause nestings, and strict parent-child syntactic dependencies.

### Order B (Breadth-First Search / BFS Topological Order)
A serialization path that traverses the graph level-by-level based on topological distance from the root. This sequence groups structurally sibling nodes together and linearizes global scope progression.

### Backtracking Marker (Closing Parenthesis `)`)
A special token emitted during DFS traversal when returning to an ancestor node, maintaining exact stack-state reconstruction without losing parent context.

### Composite Relational Sequence Composer
A module that pairs every concept token with its incoming edge relation, its absolute tree depth, and its traversal index into a single multi-attribute sequence representation.

### Relational Positional Encoding (RelPE)
A learned continuous vector $\mathbf{e}_{\text{rel}} \in \mathbb{R}^D$ assigned to each AMR relation role (e.g., `:ARG0`, `:manner`, `:polarity`), embedding the semantic relationship between a node and its parent.

### Tree-Depth Coordinate Encoding
A discrete positional vector $\mathbf{e}_{\text{depth}} \in \mathbb{R}^D$ representing the exact shortest-path distance from the graph root to the current node, informing the state-space scan of semantic hierarchy.

### Traversal Index Embedding
A positional embedding $\mathbf{e}_{\text{pos}} \in \mathbb{R}^D$ representing the linear position index of a token within its specific traversal sequence ($t \in [0, L-1]$).

### Morpheme-Level Subword Tokenizer
A specialized linguistic tokenizer tailored for AMR concepts that splits hyphenated stems, verbal senses, and morphological affixes into discrete subword units, ensuring 0% out-of-vocabulary instances.

### Concept Sense Stripping
The deterministic extraction of the abstract lemma from a PropBank frame (e.g., separating `recommend-01` into base lemma `recommend` and sense index `01`).

### CRC32 Hash Fallback
A deterministic hashing algorithm that maps rare, unrecognized string characters or foreign named-entity tokens into the vocabulary embedding matrix across 256 fallback buckets, guaranteeing zero `<unk>` token replacements.

### Out-of-Vocabulary (OOV) Rate
The percentage of tokens in a test corpus mapped to the unknown token `<unk>`. In RGSSM, this rate is rigorously **0.0%**.

---

## 5. State-Space Modulation & Recurrent Scanning Mechanics

### Relational Selective State-Space Model (RS-SSM)
A proprietary state-space layer where continuous discretization step sizes $\Delta_t$ and input projections $\mathbf{B}$ are dynamically modulated by incoming semantic edge relations, directly coupling graph topology with state update speed.

### Edge-Modulated Discretization
The mechanism by which the continuous sampling parameter $\Delta_t$ is computed from both the token hidden state and the relational edge embedding:
$$\Delta_t^{\text{rel}} = \text{softplus}\left(\mathbf{W}_\Delta [\mathbf{x}_t \parallel \mathbf{e}_{\text{rel}}] + \mathbf{b}_\Delta\right)$$

### Relational Highway
A parallel parameterized shortcut connection that injects incoming edge representations directly into the post-SSM projection, allowing strong semantic relation signals to bypass the recurrent bottleneck.

### Bidirectional Mamba Scan
A recurrence paradigm where a sequence is processed concurrently in both forward ($1 \to L$) and backward ($L \to 1$) directions using dual state-space parameters, enabling full past-and-future contextualization without quadratic attention.

### Directional Scope Controller (`DirectionalScopeGate`)
A feature-wise gating module that dynamically arbitrates the balance between forward causal information and backward context propagation:
$$\mathbf{g}_{\text{dir}} = \sigma\left(\mathbf{W}_{\text{dir}} [\mathbf{u}_{\text{fwd}} \parallel \mathbf{u}_{\text{bwd}}] + \mathbf{b}_{\text{dir}}\right)$$

### Zero-Initialization Preservation
Initializing linear weights and biases of a new architectural module to zero ($\mathbf{W} = 0, \mathbf{b} = 0$) such that $\sigma(0) = 0.5$ and the initial gate factor $2\mathbf{g} = 1.0$. This guarantees strict mathematical identity with legacy checkpoints at step 0.

### Layer-by-Layer Cross-Stream Co-Scanning (`CrossStreamGate`)
A bilateral fusion mechanism executed between each recurrent layer where the DFS hidden representation of a node is updated by its BFS representation (and vice versa) using an adaptive sigmoid gate.

### Canonical Node Alignment Matrix
A sparse binary indexing operator $\mathbf{P} \in \{0, 1\}^{N_v \times L}$ that maps variable-length serialized traversal tokens to their underlying canonical graph vertex IDs, enabling exact node-to-node feature synchronization across different traversal orders.

---

## 6. Reentrancy & Structural Inductive Biases

### Sparse Reentrancy Bias Matrix ($M_{\text{reentrancy}}$)
A sparse topological matrix that explicitly encodes multi-parent connections in the traversal sequence, adding additive bias to the hidden states of tokens participating in reentrancy loops.

### Reentrancy Pair Detection
The algorithmic identification of pairs of sequence positions $(i, j)$ that correspond to the same underlying graph node reached through distinct parent paths.

### Multi-Parent Convergence
The structural property in DAGs where information from multiple ancestor branches converges on a single shared argument, requiring the neural network to synthesize multi-role contexts.

### Exponential Traversal Attenuation
A distance-dependent weighting scheme $\exp(-\lambda \cdot |i - j|)$ applied to reentrancy biases to prevent long-distance token pairs from overwhelming local syntactic signals.

### Logarithmic Tree Distance Bias
A structural bias scale proportional to $\log(1 + d_{\text{tree}}(u, v))$ that modulates cross-node attention or state updates based on the shortest undirected path between nodes in the graph.

---

## 7. Algebraic Invariants & Mathematical Mechanics

### Householder Reflection Matrix ($\mathbf{H}_{\text{pol}}$)
An orthogonal linear transformation operator defined along a unit reflection normal $\mathbf{u} \in \mathbb{R}^D$:
$$\mathbf{H}_{\text{pol}} = \mathbf{I} - 2\mathbf{u}\mathbf{u}^\top, \quad \|\mathbf{u}\|_2 = 1$$

### Algebraic Involution Property
A mathematical property where an operator is its own inverse:
$$\mathbf{H}_{\text{pol}}^2 = \mathbf{I}$$
In RGSSM, this guarantees that applying negation twice ($--$) algebraically returns to the exact positive semantic state:
$$\mathbf{H}_{\text{pol}}(\mathbf{H}_{\text{pol}} \mathbf{x}) = \mathbf{x}$$

### Isometric Metric Preservation
The property that the Householder reflection preserves Euclidean vector norms and geometric angles:
$$\|\mathbf{H}_{\text{pol}} \mathbf{x}\|_2 = \|\mathbf{x}\|_2$$
This prevents negated concepts from suffering numerical explosion or representation shrinkage.

### Semantic Inversion Vector ($\mathbf{v}_{\text{pol}}$)
A learned continuous vector defining the normal hyperplane separating positive and negative semantic concepts in the latent embedding space.

### Double-Negation Closure
The formal algebraic guarantee that a sequence of negative polarity attributes (`:polarity -`) cancels out identically without representation drift or manual rule-based heuristics.

---

## 8. Readout, Pooling & Graph Aggregation

### Root-Anchored Hierarchical Readout (RHR)
A hybrid graph pooling architecture that combines root-node semantic conditioning with cross-attention graph pooling and discourse gating.

### Root-Node Semantic Anchor ($\mathbf{h}_{\text{root}}$)
The contextual hidden state corresponding to the top-level governing predicate of the AMR graph, used as the primary semantic reference point for whole-graph interpretation.

### Dual-Query Cross-Attention Pooling
A pooling mechanism using two distinct learnable query vectors ($\mathbf{q}_{\text{sentiment}}$ and $\mathbf{q}_{\text{discourse}}$) to attend over all node hidden states, extracting task-relevant semantic evidence.

### Discourse-Weighted Graph Summarization
A pooling pathway that weights nodes based on their pragmatic and discourse centrality (e.g., contrastive conjunctions like `but-01`, concessions like `have-concession-91`), prioritizing dominant semantic clauses.

### Softmax Temperature Modulation ($\tau$)
A scaling hyperparameter applied to cross-attention logits ($\frac{\mathbf{q} \mathbf{k}^\top}{\sqrt{d} \cdot \tau}$) to control the entropy of node importance distributions over the graph.

### Classification Head
The terminal multi-layer perceptron (MLP) with LayerNorm and GELU activations that maps the pooled graph representation $\mathbf{h}_G \in \mathbb{R}^D$ to downstream class logits $\mathbf{z} \in \mathbb{R}^C$.

---

## 9. Training Dynamics, Regularization & Optimization

### R-Drop (Regularized Dropout Consistency)
A consistency regularization technique that feeds each input sample through the model twice under distinct stochastic dropout masks, penalizing the symmetric Kullback-Leibler (KL) divergence between the two output distributions:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}}^{(1)} + \mathcal{L}_{\text{CE}}^{(2)} + \frac{\alpha_{\text{rdrop}}}{2} \left(\mathcal{D}_{\text{KL}}(P_1 \parallel P_2) + \mathcal{D}_{\text{KL}}(P_2 \parallel P_1)\right)$$

### Bidirectional Kullback-Leibler (KL) Divergence
A symmetric statistical distance metric measuring the discrepancy between two probability distributions $P$ and $Q$ over classes:
$$\mathcal{D}_{\text{KL}}^{\text{sym}}(P \parallel Q) = \frac{1}{2} \left(\sum_c P(c) \log \frac{P(c)}{Q(c)} + \sum_c Q(c) \log \frac{Q(c)}{P(c)}\right)$$

### AdamW Optimizer
An extension of the Adam optimization algorithm that decouples $L_2$ weight decay regularization from gradient-based momentum and second-moment updates, preventing weight decay decay degradation on adaptive parameters.

### Cosine Annealing Learning Rate Schedule
A learning rate schedule that decays the learning rate following a cosine curve from maximum value $\eta_{\text{max}}$ down to a minimum floor $\eta_{\text{min}}$, facilitating smooth convergence into flat minima.

### Linear Warmup
A training phase during the first $N_{\text{warmup}}$ steps where the learning rate increases linearly from 0 to $\eta_{\text{max}}$, preventing gradient shock on randomly initialized weights.

### Gradient Norm Clipping
The rescaling of the global gradient vector when its $L_2$ norm exceeds a predefined threshold $G_{\text{clip}}$:
$$\mathbf{g} \leftarrow \mathbf{g} \cdot \frac{G_{\text{clip}}}{\max(G_{\text{clip}}, \|\mathbf{g}\|_2)}$$
This preserves gradient direction while preventing catastrophic divergence from rare outlier batches.

### Label Smoothing
A regularization technique that softens hard one-hot target distributions $y \in \{0, 1\}$ into smoothed targets $y_{\text{smooth}} = (1 - \epsilon) y + \frac{\epsilon}{K}$, preventing model overconfidence and excessive logit separation.

---

## 10. Hardware, Collation & Inference Runtime

### Fast In-Memory Pre-Bound Collation
An optimized data loading pipeline that pre-allocates contiguous pinned CPU memory buffers and performs vectorized padding, avoiding per-batch dictionary allocations and serialization bottlenecks.

### Pinned Memory (`pin_memory=True`)
Page-locked host memory that enables direct memory access (DMA) transfers from host RAM to GPU VRAM without CPU copy overhead, maximizing PCI-Express transfer bandwidth.

### Tensor Shape Conventions
The standard multi-dimensional tensor layouts utilized throughout RGSSM:
* $\mathbf{X} \in \mathbb{R}^{B \times L \times D}$: Batch size $B$, serialized sequence length $L$, hidden dimension $D$.
* $\mathbf{H} \in \mathbb{R}^{B \times N_v \times D}$: Batch size $B$, canonical graph vertex count $N_v$, hidden dimension $D$.
* $\mathbf{h}_G \in \mathbb{R}^{B \times D}$: Batch size $B$, pooled graph representation dimension $D$.
* $\mathbf{A} \in \mathbb{R}^{D \times N_{\text{ssm}}}$: Hidden dimension $D$, state-space expansion state dimension $N_{\text{ssm}}$ (typically 16).

### Pure-PyTorch Kernel Fallback
An optimized sequence recurrence scanning implementation written entirely in standard PyTorch tensor primitives, ensuring 100% cross-platform compatibility across Windows, Linux, and CUDA setups without requiring proprietary compiled C++ CUDA extensions.

### Checkpoint Isolation Boundary
An operational rule enforcing that legacy benchmark checkpoints (such as `checkpoints/prev_models/021126_1008/`) remain write-protected and strictly decoupled from active training runs.

---

## 11. Comprehensive Terminology Map

The following matrix cross-references the core terms to their operational modules in the RGSSM codebase:

```
┌─────────────────────────────────┬───────────────────────────────┬────────────────────────────┐
│ Terminology Concept             │ Primary Code Location         │ Algorithmic Purpose        │
├─────────────────────────────────┼───────────────────────────────┼────────────────────────────┤
│ AMR Parsing & Attributes        │ rgssm/amr_parser.py           │ Graph DAG Reconstruction   │
│ Dual-Stream Traversal (DFS/BFS) │ rgssm/traversal.py            │ Graph Linearization        │
│ Morpheme & CRC32 Tokenizer      │ rgssm/tokenizer.py            │ 0% OOV Token Decomposition │
│ Relational Sequence Composer    │ rgssm/data.py                 │ Multi-Attribute Encoding   │
│ Pre-Bound Fast Collation        │ rgssm/data.py                 │ Zero-Copy Batch Loading    │
│ Bidirectional Mamba Scanning    │ rgssm/models.py               │ State-Space Recurrence     │
│ Edge-SSM & Relational Highway   │ rgssm/models.py               │ Semantic Edge Modulation   │
│ Directional Scope Controller    │ rgssm/models.py               │ Dynamic Fwd/Bwd Gating     │
│ Sparse Reentrancy Bias          │ rgssm/models.py               │ Coreference Topology Bias  │
│ Cross-Stream Co-Scanning        │ rgssm/models.py               │ Bilateral DFS/BFS Fusion   │
│ Householder Polarity Reflection │ rgssm/models.py               │ Orthogonal Involution      │
│ RHR Readout Module              │ rgssm/models.py               │ Root Cross-Attention Pool  │
│ R-Drop & Consistency Loss       │ scripts/train.py              │ Stochastic Regularization  │
└─────────────────────────────────┴───────────────────────────────┴────────────────────────────┘
```

---
*End of Concept Glossary. For full architectural equations, benchmark results, and verification logs, see [`plans/05112026/rgssm-comprehensive-documentation.md`](file:///d:/codes/Antigravity/RGSSM/plans/05112026/rgssm-comprehensive-documentation.md).*

