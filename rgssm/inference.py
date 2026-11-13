"""
Inference utilities for RGSSM.

Provides a high-level predictor class for running trained models on new AMR graphs,
handling the full pipeline from raw PENMAN string to predicted labels/probabilities.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from rgssm.data import (
    AMRGraph,
    AMRSample,
    ConceptVocab,
    ReentrancyInfo,
    RelationVocab,
    collate_amr_batch,
    generate_dual_traversal,
)
from rgssm.models import RGSSM, build_rgssm
from rgssm.utils import get_logger

log = get_logger(__name__)


class RGSSMPredictor:
    """High-level predictor for running inference with a trained RGSSM model.

    Usage:
        predictor = RGSSMPredictor.from_checkpoint(
            checkpoint_path="checkpoints/best.pt",
            concept_vocab_path="checkpoints/concept_vocab.json",
            relation_vocab_path="checkpoints/relation_vocab.json",
            task="graph_classification",
            num_classes=2,
            stage="C",
        )

        # Single prediction
        label, probs = predictor.predict(amr_string)

        # Batch prediction
        results = predictor.predict_batch([amr_string_1, amr_string_2])
    """

    def __init__(
        self,
        model: RGSSM,
        concept_vocab: ConceptVocab,
        relation_vocab: RelationVocab,
        device: Optional[torch.device] = None,
        label_names: Optional[Dict[int, str]] = None,
    ) -> None:
        self.model = model
        self.concept_vocab = concept_vocab
        self.relation_vocab = relation_vocab
        self.device = device or torch.device("cpu")
        self.label_names = label_names
        self.include_attributes = ("-" in concept_vocab)
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        concept_vocab_path: str,
        relation_vocab_path: str,
        task: str = "graph_classification",
        num_classes: int = 2,
        stage: str = "C",
        d_model: int = 768,
        n_layers: int = 6,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        pooling_method: str = "attention",
        graph_readout: str = "mean",
        device: Optional[torch.device] = None,
        label_names: Optional[Dict[int, str]] = None,
        **kwargs: Any,
    ) -> RGSSMPredictor:
        """Load a trained model from a checkpoint and vocab files.

        Args:
            checkpoint_path: Path to the saved .pt checkpoint file.
            concept_vocab_path: Path to concept_vocab.json saved during training.
            relation_vocab_path: Path to relation_vocab.json saved during training.
            task: The task the model was trained on.
            num_classes: Number of output classes (for classification tasks).
            stage: Architecture stage (A, B, or C).
            label_names: Optional mapping from class indices to human-readable names,
                         e.g. {0: "negative", 1: "positive"}.
        """
        # Load vocabularies
        concept_vocab = ConceptVocab.load(concept_vocab_path)
        relation_vocab = RelationVocab.load(relation_vocab_path)
        log.info(
            f"Loaded vocabs: {len(concept_vocab)} concepts, {len(relation_vocab)} relations"
        )

        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        state_dict = checkpoint.get("model_state_dict", checkpoint)

        # Auto-detect architecture dimensions from checkpoint if defaults provided
        if "backbone.embedding.pos_embed.weight" in state_dict:
            detected_dim = state_dict["backbone.embedding.pos_embed.weight"].shape[1]
            if d_model != detected_dim:
                d_model = detected_dim

        layer_keys = [k for k in state_dict.keys() if "backbone.mamba_a.layers." in k]
        if layer_keys:
            detected_layers = max(int(k.split(".layers.")[1].split(".")[0]) for k in layer_keys) + 1
            if n_layers != detected_layers:
                n_layers = detected_layers

        if any("task_head.readout.w_matrix" in k for k in state_dict.keys()):
            graph_readout = "root_anchored"
        elif any("task_head.readout" in k for k in state_dict.keys()):
            graph_readout = "attention"

        use_relational_composer = any("backbone.composer." in k for k in state_dict.keys())
        if "use_relational_composer" in kwargs:
            use_relational_composer = kwargs.pop("use_relational_composer")

        use_morphemes = any("backbone.embedding.ngram_embed" in k for k in state_dict.keys())
        if "use_morphemes" in kwargs:
            use_morphemes = kwargs.pop("use_morphemes")

        use_co_scanning = any("backbone.cross_gates." in k for k in state_dict.keys())
        if "use_co_scanning" in kwargs:
            use_co_scanning = kwargs.pop("use_co_scanning")

        use_relational_highway = any("backbone.rel_highway_a." in k for k in state_dict.keys())
        if "use_relational_highway" in kwargs:
            use_relational_highway = kwargs.pop("use_relational_highway")

        use_edge_ssm = any("backbone.rel_delta_proj_a." in k for k in state_dict.keys())
        if "use_edge_ssm" in kwargs:
            use_edge_ssm = kwargs.pop("use_edge_ssm")

        use_directional_gate = any("dir_gate." in k for k in state_dict.keys())
        if "use_directional_gate" in kwargs:
            use_directional_gate = kwargs.pop("use_directional_gate")

        use_polarity_reflection = any("polarity_reflector." in k for k in state_dict.keys())
        if "use_polarity_reflection" in kwargs:
            use_polarity_reflection = kwargs.pop("use_polarity_reflection")

        # Auto-detect pair tasks
        if "task_head.regressor.0.weight" in state_dict:
            task = "pair_regression"
        elif "task_head.classifier.0.weight" in state_dict and state_dict["task_head.classifier.0.weight"].shape[1] == 4 * d_model:
            task = "pair_classification"

        # Build model with the matching architecture
        model = build_rgssm(
            stage=stage,
            task=task,
            vocab_size=len(concept_vocab),
            d_model=d_model,
            n_layers=n_layers,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dropout=dropout,
            pooling_method=pooling_method,
            num_relations=len(relation_vocab),
            num_classes=num_classes,
            graph_readout=graph_readout,
            use_relational_composer=use_relational_composer,
            use_morphemes=use_morphemes,
            use_co_scanning=use_co_scanning,
            use_relational_highway=use_relational_highway,
            use_edge_ssm=use_edge_ssm,
            use_directional_gate=use_directional_gate,
            use_polarity_reflection=use_polarity_reflection,
            **kwargs,
        )

        model.load_state_dict(state_dict, strict=False)
        log.info(
            f"Loaded checkpoint from {checkpoint_path} "
            f"(step {checkpoint.get('global_step', '?')})"
        )

        return cls(
            model=model,
            concept_vocab=concept_vocab,
            relation_vocab=relation_vocab,
            device=device,
            label_names=label_names,
        )

    def _prepare_sample(self, amr_input: Union[str, AMRGraph]) -> AMRSample:
        """Convert a raw AMR string or AMRGraph into an AMRSample."""
        if isinstance(amr_input, str):
            graph = AMRGraph.from_penman_string(amr_input, include_attributes=self.include_attributes)
        elif not self.include_attributes and getattr(amr_input, "penman_graph", None) is not None and any(v.startswith("_attr_") for v in amr_input.nodes):
            graph = AMRGraph.from_penman_graph(amr_input.penman_graph, sentence=amr_input.sentence, include_attributes=False)
            graph.label = getattr(amr_input, "label", None)
        else:
            graph = amr_input
        dt = generate_dual_traversal(graph)
        ri = ReentrancyInfo.from_graph(graph)
        sample = AMRSample(graph=graph, dual_traversal=dt, reentrancy_info=ri, label=getattr(graph, "label", None))
        sample.bind_vocab(self.concept_vocab, self.relation_vocab)
        return sample

    def _collate_and_move(self, samples: List[AMRSample]) -> Dict[str, torch.Tensor]:
        """Collate samples into a batch and move to device."""
        batch = collate_amr_batch(samples, self.concept_vocab, self.relation_vocab)
        return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

    @torch.no_grad()
    def predict(
        self,
        amr_input: Union[str, AMRGraph],
    ) -> Tuple[int, List[float]]:
        """Predict the class label for a single AMR graph.

        Args:
            amr_input: A PENMAN AMR string or an AMRGraph object.

        Returns:
            A tuple of (predicted_label, class_probabilities).
            - predicted_label: int, the argmax class index (e.g. 0 or 1).
            - class_probabilities: list of float, softmax probabilities per class.
        """
        sample = self._prepare_sample(amr_input)
        batch = self._collate_and_move([sample])

        logits = self.model(**batch)  # (1, num_classes)
        probs = F.softmax(logits, dim=-1)
        predicted = logits.argmax(dim=-1).item()
        prob_list = probs[0].cpu().tolist()

        return predicted, prob_list

    @torch.no_grad()
    def predict_batch(
        self,
        amr_inputs: List[Union[str, AMRGraph]],
        batch_size: int = 32,
    ) -> List[Dict[str, Any]]:
        """Predict class labels for a batch of AMR graphs.

        Args:
            amr_inputs: List of PENMAN AMR strings or AMRGraph objects.
            batch_size: Number of graphs to process at once.

        Returns:
            List of dicts, each containing:
                - "label": int, predicted class index
                - "label_name": str or None, human-readable label (if label_names provided)
                - "probabilities": list of float, softmax probabilities per class
                - "confidence": float, probability of the predicted class
        """
        results: List[Dict[str, Any]] = []

        # Process in batches
        for start in range(0, len(amr_inputs), batch_size):
            chunk = amr_inputs[start : start + batch_size]
            samples = [self._prepare_sample(inp) for inp in chunk]
            batch = self._collate_and_move(samples)

            logits = self.model(**batch)  # (B, num_classes)
            probs = F.softmax(logits, dim=-1)
            preds = logits.argmax(dim=-1)

            for i in range(len(chunk)):
                label = preds[i].item()
                prob_list = probs[i].cpu().tolist()
                results.append({
                    "label": label,
                    "label_name": self.label_names.get(label) if self.label_names else None,
                    "probabilities": prob_list,
                    "confidence": prob_list[label],
                })

        return results

    @torch.no_grad()
    def predict_pair_batch(
        self,
        pair_dataset: Any,
        batch_size: int = 32,
    ) -> List[Dict[str, Any]]:
        """Predict class labels or regression scores for sentence-pair datasets."""
        from rgssm.pair_data import collate_amr_pair_batch
        from rgssm.training import _send_to_device

        results: List[Dict[str, Any]] = []
        is_regression = hasattr(self.model.task_head, "regressor")

        for start in range(0, len(pair_dataset), batch_size):
            chunk = [pair_dataset[i] for i in range(start, min(start + batch_size, len(pair_dataset)))]
            batch = collate_amr_pair_batch(
                chunk,
                self.concept_vocab,
                self.relation_vocab,
                is_regression=is_regression,
            )
            batch_dev = _send_to_device(batch, self.device)
            out = self.model(**batch_dev)

            if is_regression:
                scores = out.cpu().tolist() if isinstance(out, torch.Tensor) else out
                if isinstance(scores, float):
                    scores = [scores]
                for s in scores:
                    results.append({"score": float(s), "label": float(s)})
            else:
                probs = F.softmax(out, dim=-1)
                preds = out.argmax(dim=-1).cpu().tolist()
                for i in range(len(chunk)):
                    lbl = preds[i]
                    prob_list = probs[i].cpu().tolist()
                    results.append({
                        "label": lbl,
                        "label_name": self.label_names.get(lbl) if self.label_names else None,
                        "probabilities": prob_list,
                        "confidence": prob_list[lbl],
                    })

        return results

    @torch.no_grad()
    def predict_logits(
        self,
        amr_input: Union[str, AMRGraph],
    ) -> torch.Tensor:
        """Return raw logits for a single AMR graph (for advanced use).

        Args:
            amr_input: A PENMAN AMR string or an AMRGraph object.

        Returns:
            Logits tensor of shape (num_classes,).
        """
        sample = self._prepare_sample(amr_input)
        batch = self._collate_and_move([sample])
        logits = self.model(**batch)
        return logits[0].cpu()
