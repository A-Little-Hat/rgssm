"""
Sentence-Pair AMR Dataset and Collation Utilities.
=================================================
Provides data structures and batch collators for sentence-pair tasks (MRPC, RTE, WNLI, STS-B).
Each item comprises:
  - Premise / Sentence 1 AMR Graph
  - Hypothesis / Sentence 2 AMR Graph
  - Ground truth label (integer class for classification, float for regression)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch.utils.data import Dataset

from rgssm.data import (
    AMRGraph,
    AMRSample,
    ConceptVocab,
    RelationVocab,
    collate_amr_batch,
    generate_dual_traversal,
    load_amr_corpus,
    ReentrancyInfo,
)


class AMRPairSample:
    """Paired container holding two AMRSamples and their pair-level label."""

    def __init__(
        self,
        sample_1: AMRSample,
        sample_2: AMRSample,
        label: Union[int, float],
        pair_id: Optional[int] = None,
    ) -> None:
        self.sample_1 = sample_1
        self.sample_2 = sample_2
        self.label = label
        self.pair_id = pair_id

    def bind_vocab(self, concept_vocab: ConceptVocab, relation_vocab: RelationVocab) -> AMRPairSample:
        self.sample_1.bind_vocab(concept_vocab, relation_vocab)
        self.sample_2.bind_vocab(concept_vocab, relation_vocab)
        return self


class AMRPairDataset(Dataset):
    """PyTorch Dataset for paired AMR graphs with dual traversals."""

    def __init__(
        self,
        pairs: List[AMRPairSample],
    ) -> None:
        self.pairs = pairs
        self.concept_vocab: Optional[ConceptVocab] = None
        self.relation_vocab: Optional[RelationVocab] = None

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> AMRPairSample:
        return self.pairs[idx]

    def bind_vocab(self, concept_vocab: ConceptVocab, relation_vocab: RelationVocab) -> AMRPairDataset:
        self.concept_vocab = concept_vocab
        self.relation_vocab = relation_vocab
        for p in self.pairs:
            p.bind_vocab(concept_vocab, relation_vocab)
        return self

    @classmethod
    def from_paired_files(
        cls,
        file_s1: Union[str, Path],
        file_s2: Union[str, Path],
        labels: Optional[List[Union[int, float]]] = None,
    ) -> AMRPairDataset:
        """Load paired graphs from corresponding s1 and s2 PENMAN files."""
        graphs_1 = load_amr_corpus(str(file_s1))
        graphs_2 = load_amr_corpus(str(file_s2))

        if len(graphs_1) != len(graphs_2):
            raise ValueError(f"Mismatched pair lengths: {len(graphs_1)} in s1 vs {len(graphs_2)} in s2")

        pairs: List[AMRPairSample] = []
        for idx, (g1, g2) in enumerate(zip(graphs_1, graphs_2)):
            # Extract label from metadata if available and not explicitly provided
            pair_lbl = labels[idx] if labels is not None else getattr(g1, "label", getattr(g2, "label", 0))
            if pair_lbl is None:
                pair_lbl = 0

            # Generate dual traversals and reentrancy infos
            dt1 = generate_dual_traversal(g1)
            ri1 = ReentrancyInfo.from_graph(g1)
            s1 = AMRSample(graph=g1, dual_traversal=dt1, reentrancy_info=ri1, label=pair_lbl)

            dt2 = generate_dual_traversal(g2)
            ri2 = ReentrancyInfo.from_graph(g2)
            s2 = AMRSample(graph=g2, dual_traversal=dt2, reentrancy_info=ri2, label=pair_lbl)

            pair_id = getattr(g1, "metadata", {}).get("pair_id", idx) if hasattr(g1, "metadata") else idx
            pairs.append(AMRPairSample(sample_1=s1, sample_2=s2, label=pair_lbl, pair_id=int(pair_id)))

        return cls(pairs)

    def get_all_graphs(self) -> List[AMRGraph]:
        """Flatten all premise and hypothesis graphs for vocabulary extraction."""
        all_graphs = []
        for p in self.pairs:
            all_graphs.append(p.sample_1.graph)
            all_graphs.append(p.sample_2.graph)
        return all_graphs


def collate_amr_pair_batch(
    pair_samples: List[AMRPairSample],
    concept_vocab: ConceptVocab,
    relation_vocab: RelationVocab,
    max_nodes: int = 512,
    dropedge_rate: float = 0.0,
    is_regression: bool = False,
) -> Dict[str, Any]:
    """Collate pair samples into Siamese premise/hypothesis batches."""
    if not pair_samples:
        return {}

    s1_list = [p.sample_1 for p in pair_samples]
    s2_list = [p.sample_2 for p in pair_samples]

    batch_1 = collate_amr_batch(
        s1_list,
        concept_vocab=concept_vocab,
        relation_vocab=relation_vocab,
        max_nodes=max_nodes,
        dropedge_rate=dropedge_rate,
    )
    batch_2 = collate_amr_batch(
        s2_list,
        concept_vocab=concept_vocab,
        relation_vocab=relation_vocab,
        max_nodes=max_nodes,
        dropedge_rate=dropedge_rate,
    )

    lbl_dtype = torch.float32 if is_regression else torch.long
    labels = torch.tensor([p.label for p in pair_samples], dtype=lbl_dtype)

    return {
        "premise": batch_1,
        "hypothesis": batch_2,
        "labels": labels,
    }

