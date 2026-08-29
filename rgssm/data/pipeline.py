"""
Data pipeline for RGSSM: AMR parsing, dataset construction, collation, and vocabulary.

Consolidates amr_parser, dataset, and collate modules into a single pipeline file.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import penman
import torch
from torch.utils.data import Dataset

from rgssm.data.graph import AMRGraph
from rgssm.data.traversal import (
    DualTraversal,
    ReentrancyInfo,
    generate_dual_traversal,
)
from rgssm.utils.utils import get_logger

log = get_logger(__name__)


# ===========================================================================
# AMR Parser wrapper (Architecture Stage 1)
# ===========================================================================

def parse_amr_string(amr_string: str, sentence: Optional[str] = None) -> AMRGraph:
    """Parse a single PENMAN-notation AMR string into an AMRGraph.

    Args:
        amr_string: AMR graph in PENMAN notation.
        sentence: Optional source sentence.

    Returns:
        An AMRGraph object with reentrancy tracking.
    """
    return AMRGraph.from_penman_string(amr_string, sentence=sentence)


def load_amr_corpus(filepath: str) -> List[AMRGraph]:
    """Load an AMR corpus file or directory containing multiple AMR graphs.

    AMR corpus files use a standard format:
      - Graphs are separated by blank lines
      - Metadata lines start with # (e.g., # ::id, # ::snt)
      - The graph itself is in PENMAN notation

    Args:
        filepath: Path to an AMR corpus file or a directory containing AMR files.

    Returns:
        List of AMRGraph objects.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"AMR corpus path not found: {filepath}")

    # Collect files
    if path.is_dir():
        file_list = []
        for ext in ("*.txt", "*.amr", "*.penman"):
            file_list.extend(path.rglob(ext))
        file_list = sorted(list(set(file_list)))
        if not file_list:
            raise FileNotFoundError(f"No AMR files (.txt, .amr, .penman) found in directory: {filepath}")
    else:
        file_list = [path]

    graphs = []
    for f in file_list:
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
            penman_graphs = penman.loads(text)
            for pg in penman_graphs:
                sentence = None
                for key, value in pg.metadata.items():
                    if key == "snt":
                        sentence = value
                        break
                try:
                    amr_graph = AMRGraph.from_penman_graph(pg, sentence=sentence)
                    graphs.append(amr_graph)
                except Exception as e:
                    graph_id = pg.metadata.get("id", "unknown")
                    log.warning(f"Failed to parse graph {graph_id} in {f.name}: {e}")
        except Exception as e:
            log.warning(f"Error reading file {f}: {e}")

    log.info(f"Loaded {len(graphs)} total graphs from {filepath}")
    return graphs


# ---------------------------------------------------------------------------
# Sample AMR graphs for development and testing
# ---------------------------------------------------------------------------

# A collection of real AMR examples with varying reentrancy patterns,
# useful for testing before LDC data is available.

SAMPLE_AMR_GRAPHS = {
    # No reentrancy: "The boy wants a ball."
    "simple_no_reentrant": {
        "sentence": "The boy wants a ball.",
        "amr": """(w / want-01
   :ARG0 (b / boy)
   :ARG1 (b2 / ball))""",
    },

    # Single reentrancy: "The boy wants to go." (boy is ARG0 of both want and go)
    "single_reentrant": {
        "sentence": "The boy wants to go.",
        "amr": """(w / want-01
   :ARG0 (b / boy)
   :ARG1 (g / go-02
            :ARG0 b))""",
    },

    # Double reentrancy: "The boy who the girl saw wants to go."
    "double_reentrant": {
        "sentence": "The boy who the girl saw wants to go.",
        "amr": """(w / want-01
   :ARG0 (b / boy
            :ARG1-of (s / see-01
                        :ARG0 (g / girl)))
   :ARG1 (g2 / go-02
            :ARG0 b))""",
    },

    # Multiple reentrant nodes: "The boy told the girl to help him."
    "multi_reentrant": {
        "sentence": "The boy told the girl to help him.",
        "amr": """(t / tell-01
   :ARG0 (b / boy)
   :ARG1 (h / help-01
            :ARG0 (g / girl)
            :ARG1 b)
   :ARG2 g)""",
    },

    # Complex: "The boy wants the girl to believe that he saw her."
    "complex_reentrant": {
        "sentence": "The boy wants the girl to believe that he saw her.",
        "amr": """(w / want-01
   :ARG0 (b / boy)
   :ARG1 (b2 / believe-01
            :ARG0 (g / girl)
            :ARG1 (s / see-01
                     :ARG0 b
                     :ARG1 g)))""",
    },
}


def load_sample_graphs() -> List[AMRGraph]:
    """Load the built-in sample AMR graphs for development.

    Returns:
        List of AMRGraph objects from SAMPLE_AMR_GRAPHS.
    """
    graphs = []
    for name, data in SAMPLE_AMR_GRAPHS.items():
        graph = parse_amr_string(data["amr"], sentence=data["sentence"])
        graphs.append(graph)
        log.debug(f"Loaded sample '{name}': {graph}")
    return graphs


# ===========================================================================
# PyTorch Dataset
# ===========================================================================

@dataclass
class AMRSample:
    """A single processed AMR sample ready for the model.

    Contains the graph, dual traversals, reentrancy metadata,
    and (eventually) tokenized/embedded representations.
    """
    graph: AMRGraph
    dual_traversal: DualTraversal
    reentrancy_info: ReentrancyInfo

    # Node-to-index mapping for this graph
    node_to_idx: Dict[str, int] = None  # type: ignore[assignment]

    # Traversal sequences as index tensors (populated during collation)
    order_a_indices: Optional[torch.Tensor] = None  # (seq_len_a,)
    order_b_indices: Optional[torch.Tensor] = None  # (seq_len_b,)

    # Reentrant node mask
    reentrant_mask: Optional[torch.Tensor] = None  # (num_nodes,) bool

    def __post_init__(self) -> None:
        if self.node_to_idx is None:
            # Assign indices based on the order of nodes in the graph
            self.node_to_idx = {var: i for i, var in enumerate(self.graph.nodes)}

        # Build index tensors from traversal sequences
        self.order_a_indices = torch.tensor(
            [self.node_to_idx[v] for v in self.dual_traversal.order_a.sequence],
            dtype=torch.long,
        )
        self.order_b_indices = torch.tensor(
            [self.node_to_idx[v] for v in self.dual_traversal.order_b.sequence],
            dtype=torch.long,
        )

        # Reentrant node mask
        self.reentrant_mask = torch.tensor(
            [self.graph.nodes[var].is_reentrant for var in self.graph.nodes],
            dtype=torch.bool,
        )


class AMRDataset(Dataset):
    """PyTorch Dataset wrapping a collection of AMR graphs with dual traversals.

    Each item returns an AMRSample with the graph, traversals, and reentrancy info.
    """

    def __init__(self, graphs: List[AMRGraph]) -> None:
        """
        Args:
            graphs: List of AMRGraph objects.
        """
        self.graphs = graphs
        self.samples: List[AMRSample] = []
        self._preprocess()

    def _preprocess(self) -> None:
        """Generate dual traversals and reentrancy info for all graphs."""
        for graph in self.graphs:
            dt = generate_dual_traversal(graph)
            ri = ReentrancyInfo.from_graph(graph)
            sample = AMRSample(graph=graph, dual_traversal=dt, reentrancy_info=ri)
            self.samples.append(sample)

        log.info(
            f"AMRDataset: {len(self.samples)} samples, "
            f"avg nodes={sum(g.num_nodes for g in self.graphs) / max(len(self.graphs), 1):.1f}"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> AMRSample:
        return self.samples[idx]

    @classmethod
    def from_corpus_file(cls, filepath: str) -> "AMRDataset":
        """Create a dataset from an AMR corpus file."""
        graphs = load_amr_corpus(filepath)
        return cls(graphs)

    @classmethod
    def from_samples(cls, use_builtin: bool = True) -> "AMRDataset":
        """Create a dataset from built-in sample graphs (for development)."""
        if use_builtin:
            graphs = load_sample_graphs()
        else:
            graphs = []
        return cls(graphs)


# ===========================================================================
# Vocabulary
# ===========================================================================

# Special token indices (fixed)
PAD_IDX = 0
UNK_IDX = 1
MASK_IDX = 2

SPECIAL_TOKENS = ["<pad>", "<unk>", "<mask>"]


class ConceptVocab:
    """Maps AMR concept strings to integer indices and back.

    Special tokens:
      0: <pad>   — padding
      1: <unk>   — unknown / out-of-vocabulary
      2: <mask>  — masked for denoising
    """

    def __init__(self) -> None:
        self._token2idx: Dict[str, int] = {}
        self._idx2token: List[str] = []

        # Reserve special tokens
        for tok in SPECIAL_TOKENS:
            self._idx2token.append(tok)
            self._token2idx[tok] = len(self._idx2token) - 1

    @classmethod
    def from_graphs(cls, graphs: Sequence[AMRGraph], min_freq: int = 1) -> "ConceptVocab":
        """Build a vocabulary from a collection of AMR graphs.

        Args:
            graphs: AMR graphs to extract concepts from.
            min_freq: Minimum frequency for a concept to be included.

        Returns:
            A ConceptVocab with all concepts meeting the frequency threshold.
        """
        counter: Counter = Counter()
        for graph in graphs:
            for node in graph.nodes.values():
                counter[node.concept] += 1

        vocab = cls()
        for concept, count in sorted(counter.items()):
            if count >= min_freq and concept not in vocab._token2idx:
                vocab._token2idx[concept] = len(vocab._idx2token)
                vocab._idx2token.append(concept)

        log.info(f"ConceptVocab: {len(vocab)} tokens (min_freq={min_freq})")
        return vocab

    def encode(self, concept: str) -> int:
        """Map a concept string to its integer index."""
        return self._token2idx.get(concept, UNK_IDX)

    def decode(self, idx: int) -> str:
        """Map an integer index back to its concept string."""
        if 0 <= idx < len(self._idx2token):
            return self._idx2token[idx]
        return "<unk>"

    def __len__(self) -> int:
        return len(self._idx2token)

    def __contains__(self, concept: str) -> bool:
        return concept in self._token2idx

    @property
    def pad_idx(self) -> int:
        return PAD_IDX

    @property
    def unk_idx(self) -> int:
        return UNK_IDX

    @property
    def mask_idx(self) -> int:
        return MASK_IDX


class RelationVocab:
    """Maps AMR relation labels to integer indices.

    Uses the same special-token convention as ConceptVocab (pad=0, unk=1).
    """

    def __init__(self) -> None:
        self._token2idx: Dict[str, int] = {"<pad>": 0, "<unk>": 1}
        self._idx2token: List[str] = ["<pad>", "<unk>"]

    @classmethod
    def from_graphs(cls, graphs: Sequence[AMRGraph]) -> "RelationVocab":
        """Build a relation vocabulary from a collection of AMR graphs."""
        vocab = cls()
        relations: set = set()
        for graph in graphs:
            for node in graph.nodes.values():
                for _, role in node.parents:
                    relations.add(role)
                for _, role in node.children:
                    relations.add(role)

        for rel in sorted(relations):
            if rel not in vocab._token2idx:
                vocab._token2idx[rel] = len(vocab._idx2token)
                vocab._idx2token.append(rel)

        log.info(f"RelationVocab: {len(vocab)} relations")
        return vocab

    def encode(self, relation: str) -> int:
        return self._token2idx.get(relation, 1)  # 1 = <unk>

    def decode(self, idx: int) -> str:
        if 0 <= idx < len(self._idx2token):
            return self._idx2token[idx]
        return "<unk>"

    def __len__(self) -> int:
        return len(self._idx2token)


# ===========================================================================
# Collation
# ===========================================================================

def collate_amr_batch(
    samples: List[AMRSample],
    concept_vocab: ConceptVocab,
    relation_vocab: RelationVocab,
    max_nodes: int = 512,
) -> Dict[str, torch.Tensor]:
    """Collate a list of AMRSamples into a batched tensor dict.

    Pads all variable-length dimensions to the maximum in the batch.
    Produces every tensor that RGSSMBackbone.forward() expects.

    Args:
        samples: List of AMRSample objects from AMRDataset.
        concept_vocab: ConceptVocab for encoding concept strings.
        relation_vocab: RelationVocab for encoding relation labels.
        max_nodes: Cap on the maximum number of nodes (for memory safety).

    Returns:
        Dict with keys matching RGSSMBackbone.forward() signature, plus
        'target_ids' for the denoising loss.
    """
    batch_size = len(samples)

    # Determine padding sizes
    n_max = min(max(s.graph.num_nodes for s in samples), max_nodes)
    l_a_max = max(s.order_a_indices.shape[0] for s in samples)
    l_b_max = max(s.order_b_indices.shape[0] for s in samples)

    # Initialize tensors
    concept_ids = torch.zeros(batch_size, n_max, dtype=torch.long)
    order_a = torch.zeros(batch_size, l_a_max, dtype=torch.long)
    order_b = torch.zeros(batch_size, l_b_max, dtype=torch.long)
    padding_mask = torch.zeros(batch_size, n_max, dtype=torch.bool)
    reentrant_mask = torch.zeros(batch_size, n_max, dtype=torch.bool)
    bias_num_alt = torch.zeros(batch_size, n_max, dtype=torch.long)
    bias_rel_idx = torch.zeros(batch_size, n_max, dtype=torch.long)
    bias_hop = torch.zeros(batch_size, n_max, dtype=torch.long)

    for i, sample in enumerate(samples):
        n = min(sample.graph.num_nodes, n_max)
        node_vars = list(sample.graph.nodes.keys())[:n]

        # Concept IDs
        for j, var in enumerate(node_vars):
            concept_ids[i, j] = concept_vocab.encode(sample.graph.nodes[var].concept)

        # Traversal indices (clamp to n_max range)
        la = sample.order_a_indices.shape[0]
        clamped_a = sample.order_a_indices.clamp(max=n - 1)
        order_a[i, :la] = clamped_a

        lb = sample.order_b_indices.shape[0]
        clamped_b = sample.order_b_indices.clamp(max=n - 1)
        order_b[i, :lb] = clamped_b

        # Padding mask
        padding_mask[i, :n] = True

        # Reentrant mask
        rm = sample.reentrant_mask[:n]
        reentrant_mask[i, :n] = rm

        # Reentrancy bias features
        ri = sample.reentrancy_info
        for j, var in enumerate(node_vars):
            if var in ri.alternate_paths:
                paths = ri.alternate_paths[var]
                bias_num_alt[i, j] = len(paths)
                # Use the first alternate path's relation and hop count
                if paths:
                    _, role, hops = paths[0]
                    bias_rel_idx[i, j] = relation_vocab.encode(role)
                    bias_hop[i, j] = max(hops, 0)

        # Adjacency matrix for GNN/Transformer baselines
        adj_matrix = torch.zeros(batch_size, n_max, n_max, dtype=torch.bool)
        for i, sample in enumerate(samples):
            n = min(sample.graph.num_nodes, n_max)
            node_vars = list(sample.graph.nodes.keys())[:n]
            var_to_idx = {v: j for j, v in enumerate(node_vars)}
            for j, var in enumerate(node_vars):
                node = sample.graph.nodes[var]
                for child_var, _role in node.children:
                    if child_var in var_to_idx:
                        ci = var_to_idx[child_var]
                        adj_matrix[i, j, ci] = True
                        adj_matrix[i, ci, j] = True  # undirected

    return {
        "concept_ids": concept_ids,
        "order_a_indices": order_a,
        "order_b_indices": order_b,
        "padding_mask": padding_mask,
        "reentrant_mask": reentrant_mask,
        "bias_num_alternates": bias_num_alt,
        "bias_relation_indices": bias_rel_idx,
        "bias_hop_counts": bias_hop,
        "adjacency_matrix": adj_matrix,
        # target_ids = uncorrupted concept_ids (caller applies corruption after)
        "target_ids": concept_ids.clone(),
    }


# ---------------------------------------------------------------------------
# Denoising corruption
# ---------------------------------------------------------------------------

def apply_denoising_corruption(
    concept_ids: torch.Tensor,
    padding_mask: torch.Tensor,
    mask_idx: int = MASK_IDX,
    vocab_size: int = 100,
    mask_prob: float = 0.15,
    mask_token_prob: float = 0.8,
    random_token_prob: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply denoising corruption to concept IDs.

    Following BERT/AMRBART masking strategy:
      - 15% of tokens selected for prediction
      - Of those: 80% → <mask>, 10% → random token, 10% → unchanged

    Args:
        concept_ids: (B, N) integer concept IDs.
        padding_mask: (B, N) bool, True for valid positions.
        mask_idx: Index of the <mask> token.
        vocab_size: Size of the concept vocabulary (for random replacement).
        mask_prob: Probability of selecting a token for prediction.
        mask_token_prob: Of selected tokens, fraction replaced with <mask>.
        random_token_prob: Of selected tokens, fraction replaced with random.

    Returns:
        corrupted_ids: (B, N) concept IDs with corruption applied.
        corruption_mask: (B, N) bool, True for positions that were selected
                         for prediction (the loss is computed only on these).
    """
    corrupted = concept_ids.clone()
    B, N = concept_ids.shape

    # Select tokens for prediction (only from valid positions, not special tokens)
    valid = padding_mask & (concept_ids > MASK_IDX)  # skip pad/unk/mask
    rand_vals = torch.rand(B, N, device=concept_ids.device)
    corruption_mask = valid & (rand_vals < mask_prob)

    # Determine corruption type for selected tokens
    type_rand = torch.rand(B, N, device=concept_ids.device)

    # 80% → <mask>
    mask_replace = corruption_mask & (type_rand < mask_token_prob)
    corrupted[mask_replace] = mask_idx

    # 10% → random token (indices >= len(SPECIAL_TOKENS))
    random_replace = corruption_mask & (type_rand >= mask_token_prob) & (
        type_rand < mask_token_prob + random_token_prob
    )
    num_random = random_replace.sum().item()
    if num_random > 0:
        random_tokens = torch.randint(
            len(SPECIAL_TOKENS), vocab_size,
            (num_random,), device=concept_ids.device,
        )
        corrupted[random_replace] = random_tokens

    # 10% → unchanged (already correct in corrupted)

    return corrupted, corruption_mask
