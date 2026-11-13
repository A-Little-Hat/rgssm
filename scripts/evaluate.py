#!/usr/bin/env python3
"""
CLI Evaluation and Profiling Script for RGSSM.
==============================================

Usage:
    # 1. Run ablation study on sample/corpus graphs:
    python scripts/evaluate.py --ablation

    # 2. Run ablation on a custom AMR dataset:
    python scripts/evaluate.py --amr-dir data/amr3.0/test.txt --ablation

    # 3. Profile GPU latency and memory scaling across graph sizes:
    python scripts/evaluate.py --profile

    # 4. Evaluate a specific trained checkpoint:
    python scripts/evaluate.py --checkpoint checkpoints/best.pt --amr-dir data/amr3.0/test.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from rgssm.baselines import build_gat_baseline, build_gcn_baseline, build_graph_transformer_baseline
from rgssm.data import AMRDataset, ConceptVocab, RelationVocab, load_amr_corpus, load_sample_graphs
from rgssm.evaluation import BucketedBenchmark, compare_scaling_profiles, run_full_ablation_study
from rgssm.models import build_rgssm
from rgssm.training import eval_step
from rgssm.utils import get_device, get_logger, seed_everything

log = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="RGSSM Evaluation and Profiling Suite")
    parser.add_argument("--amr-dir", type=str, default=None, help="Path to AMR corpus file or directory")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt", help="Path to trained model checkpoint (.pt)")
    parser.add_argument("--stage", type=str, default="C", choices=["A", "B", "C"], help="RGSSM model stage")
    parser.add_argument("--task", type=str, default="graph_classification", choices=["denoising", "graph_classification", "node_classification"], help="Task type")
    parser.add_argument("--num-classes", type=int, default=2, help="Number of classes for classification")
    parser.add_argument("--d-model", type=int, default=None, help="Model hidden dimension")
    parser.add_argument("--n-layers", type=int, default=None, help="Number of layers")
    parser.add_argument("--graph-readout", type=str, default=None, choices=["mean", "attention", "root_anchored", "hierarchical", "rhr"], help="Graph readout pooling")
    parser.add_argument("--config", type=str, default=None, help="Named configuration profile (e.g. sst2)")
    parser.add_argument("--ablation", action="store_true", help="Run full cross-model ablation comparison")
    parser.add_argument("--profile", action="store_true", help="Run GPU latency and peak memory scaling sweep")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    seed_everything(args.seed)
    device = get_device()
    log.info(f"Target execution device: {device}")

    # 1. Scaling Profiler Mode
    if args.profile:
        log.info("Running Empirical Scaling Profile across graph sizes...")
        sample_graphs = load_sample_graphs()
        concept_vocab = ConceptVocab.from_graphs(sample_graphs)
        relation_vocab = RelationVocab.from_graphs(sample_graphs)

        d_model = 64
        profiling_models = {
            "RGSSM (Stage C)": build_rgssm("C", vocab_size=len(concept_vocab), d_model=d_model, n_layers=2, num_relations=len(relation_vocab)).to(device),
            "Graph Transformer": build_graph_transformer_baseline(vocab_size=len(concept_vocab), d_model=d_model, n_layers=2).to(device),
            "GAT Baseline": build_gat_baseline(vocab_size=len(concept_vocab), d_model=d_model, n_layers=2).to(device),
        }

        sizes = [20, 50, 100, 200, 400]
        results_map = compare_scaling_profiles(
            models=profiling_models,
            graph_sizes=sizes,
            concept_vocab=concept_vocab,
            relation_vocab=relation_vocab,
        )

        print("\n" + "=" * 75)
        print(f"{'Model Architecture':<22} | {'Nodes (N)':<10} | {'Latency (ms)':<14} | {'Peak VRAM (MB)':<14}")
        print("-" * 75)
        for model_name, res_list in results_map.items():
            for r in res_list:
                print(f"{model_name:<22} | {r.num_nodes:<10} | {r.mean_time_ms:<14.2f} | {r.peak_memory_mb:<14.2f}")
            print("-" * 75)
        print("=" * 75 + "\n")
        return 0

    # 2. Load Evaluation Data
    if args.amr_dir:
        amr_path = Path(args.amr_dir)
        if not amr_path.exists():
            # Check for common SST-2 alias: eval.penman -> dev.penman
            if "eval" in amr_path.name.lower():
                alt = amr_path.parent / amr_path.name.lower().replace("eval", "dev")
                if alt.exists():
                    log.info(f"'{amr_path}' not found, using '{alt}' instead.")
                    amr_path = alt
                elif (Path("data/sst2/dev.penman")).exists():
                    log.info(f"'{amr_path}' not found, using 'data/sst2/dev.penman' instead.")
                    amr_path = Path("data/sst2/dev.penman")
        log.info(f"Loading evaluation graphs from: {amr_path}")
        graphs = load_amr_corpus(str(amr_path))
    else:
        log.info("No --amr-dir specified, checking default data/sst2/dev.penman")
        default_dev = Path("data/sst2/dev.penman")
        if default_dev.exists():
            graphs = load_amr_corpus(str(default_dev))
        else:
            log.info("Using built-in multi-reentrant sample graphs")
            graphs = load_sample_graphs()

    log.info(f"Loaded {len(graphs)} graphs for evaluation.")
    concept_vocab = ConceptVocab.from_graphs(graphs)
    relation_vocab = RelationVocab.from_graphs(graphs)

    # 3. Full Ablation Mode
    if args.ablation:
        log.info("Constructing bucketed benchmark partitions...")
        benchmark = BucketedBenchmark.from_graphs(graphs)

        d_model = 64
        models = {
            "Stage_A": build_rgssm("A", vocab_size=len(concept_vocab), d_model=d_model, n_layers=2, num_relations=len(relation_vocab)).to(device),
            "Stage_B": build_rgssm("B", vocab_size=len(concept_vocab), d_model=d_model, n_layers=2, num_relations=len(relation_vocab)).to(device),
            "Stage_C": build_rgssm("C", vocab_size=len(concept_vocab), d_model=d_model, n_layers=2, num_relations=len(relation_vocab)).to(device),
            "GCN": build_gcn_baseline(vocab_size=len(concept_vocab), d_model=d_model, n_layers=2).to(device),
            "GAT": build_gat_baseline(vocab_size=len(concept_vocab), d_model=d_model, n_layers=2).to(device),
            "GraphTransformer": build_graph_transformer_baseline(vocab_size=len(concept_vocab), d_model=d_model, n_layers=2).to(device),
        }

        log.info("Executing cross-model multi-bucket evaluation...")
        report = run_full_ablation_study(
            models=models,
            benchmark=benchmark,
            concept_vocab=concept_vocab,
            relation_vocab=relation_vocab,
        )

        print("\n" + "=" * 70)
        print("ABLATION STUDY REPORT (ACCURACY BY BUCKET)")
        print("=" * 70)
        print(report.to_markdown_table(metric="accuracy"))
        print("\n" + "=" * 70)
        print("REENTRANCY HYPOTHESIS ANALYSIS (STAGE C VS STAGE B GAIN)")
        print("=" * 70)
        gains = report.analyze_reentrancy_gain()
        for k, v in gains.items():
            print(f"  {k}: {v}")
        print("=" * 70 + "\n")
        return 0

    # 4. Single Checkpoint Evaluation Mode
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        log.info(f"Loading checkpoint from: {ckpt_path}")

        # Check for saved vocabularies from training
        ckpt_dir = ckpt_path.parent
        c_vocab_file = ckpt_dir / "concept_vocab.json"
        r_vocab_file = ckpt_dir / "relation_vocab.json"
        if c_vocab_file.exists():
            log.info(f"Loading saved concept vocab from {c_vocab_file}")
            concept_vocab = ConceptVocab.load(str(c_vocab_file))
        if r_vocab_file.exists():
            log.info(f"Loading saved relation vocab from {r_vocab_file}")
            relation_vocab = RelationVocab.load(str(r_vocab_file))

        if "pair" in args.task or (args.amr_dir and ("_s1" in args.amr_dir or (Path(args.amr_dir).is_dir() and (Path(args.amr_dir) / "dev_s1.penman").exists()))):
            from rgssm.pair_data import AMRPairDataset
            from rgssm.inference import RGSSMPredictor
            amr_p = Path(args.amr_dir) if args.amr_dir else Path("data/mrpc")
            if amr_p.is_dir():
                s1_file = amr_p / "dev_s1.penman"
                s2_file = amr_p / "dev_s2.penman"
            elif "_s1" in amr_p.name:
                s1_file = amr_p
                s2_file = amr_p.parent / amr_p.name.replace("_s1", "_s2")
            else:
                s1_file = amr_p
                s2_file = amr_p

            pair_dataset = AMRPairDataset.from_paired_files(s1_file, s2_file)
            task_type = "pair_regression" if ("stsb" in str(amr_path).lower() or "regression" in args.task) else "pair_classification"
            predictor = RGSSMPredictor.from_checkpoint(
                checkpoint_path=str(ckpt_path),
                concept_vocab_path=str(c_vocab_file),
                relation_vocab_path=str(r_vocab_file),
                task=task_type,
                device=device,
            )
            results = predictor.predict_pair_batch(pair_dataset, batch_size=32)

            if task_type == "pair_regression":
                preds = [float(r.get("score", r["label"])) for r in results]
                labels = [float(p.label) for p in pair_dataset.pairs]
                import numpy as np
                from scipy.stats import pearsonr, spearmanr
                pr = float(pearsonr(preds, labels)[0]) if len(preds) > 2 and np.std(preds) > 1e-8 else 0.0
                sr = float(spearmanr(preds, labels)[0]) if len(preds) > 2 and np.std(preds) > 1e-8 else 0.0

                print("\n" + "=" * 50)
                print(f"CHECKPOINT EVALUATION RESULTS ({args.checkpoint})")
                print("=" * 50)
                print(f"  Task:       pair_regression")
                print(f"  Samples:    {len(pair_dataset)}")
                print(f"  Pearson:    {pr:.4f}")
                print(f"  Spearman:   {sr:.4f}")
                print(f"  Average:    {(pr + sr) / 2.0:.4f}")
                print("=" * 50 + "\n")
                return 0

            preds = [r["label"] for r in results]
            labels = [p.label for p in pair_dataset.pairs]
            from rgssm.evaluation import compute_f1_accuracy, compute_mcc
            f1_dict = compute_f1_accuracy(preds, labels)
            mcc = compute_mcc(preds, labels)

            print("\n" + "=" * 50)
            print(f"CHECKPOINT EVALUATION RESULTS ({args.checkpoint})")
            print("=" * 50)
            print(f"  Task:       pair_classification")
            print(f"  Samples:    {len(pair_dataset)}")
            print(f"  Accuracy:   {f1_dict['accuracy']:.2%}")
            print(f"  F1-Score:   {f1_dict['f1']:.4f}")
            print(f"  MCC:        {mcc:.4f}")
            print("=" * 50 + "\n")
            return 0

        if args.task == "graph_classification":
            from rgssm.inference import RGSSMPredictor

            extra_kwargs = {}
            if args.d_model is not None:
                extra_kwargs["d_model"] = args.d_model
            if args.n_layers is not None:
                extra_kwargs["n_layers"] = args.n_layers
            if args.graph_readout is not None:
                extra_kwargs["graph_readout"] = args.graph_readout

            predictor = RGSSMPredictor.from_checkpoint(
                checkpoint_path=str(ckpt_path),
                concept_vocab_path=str(c_vocab_file),
                relation_vocab_path=str(r_vocab_file),
                task=args.task,
                num_classes=args.num_classes,
                stage=args.stage,
                device=device,
                **extra_kwargs,
            )
            results = predictor.predict_batch(graphs, batch_size=32)
            preds = [r["label"] for r in results]
            valid_pairs = [(r["label"], g.label) for g, r in zip(graphs, results) if getattr(g, "label", None) is not None]
            correct = sum(1 for p, y in valid_pairs if p == y)
            total = len(valid_pairs)
            acc = correct / max(total, 1)

            from rgssm.evaluation import compute_mcc, compute_f1_accuracy
            mcc = compute_mcc([p for p, _ in valid_pairs], [y for _, y in valid_pairs]) if valid_pairs else 0.0

            print("\n" + "=" * 50)
            print(f"CHECKPOINT EVALUATION RESULTS ({args.checkpoint})")
            print("=" * 50)
            print(f"  Task:       {args.task}")
            print(f"  Samples:    {len(graphs)}")
            print(f"  Accuracy:   {acc:.2%} ({correct}/{total} correct)")
            print(f"  MCC:        {mcc:.4f}")
            print("=" * 50 + "\n")
            return 0

        model = build_rgssm(
            stage=args.stage,
            vocab_size=len(concept_vocab),
            num_relations=len(relation_vocab),
            task=args.task,
            num_classes=args.num_classes,
        )
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()

        dataset = AMRDataset(graphs)
        from rgssm.evaluation import evaluate_model_on_dataset
        metrics = evaluate_model_on_dataset(
            model=model,
            dataset=dataset,
            concept_vocab=concept_vocab,
            relation_vocab=relation_vocab,
            device=device,
        )
        print("\n" + "=" * 50)
        print(f"CHECKPOINT EVALUATION RESULTS ({args.checkpoint})")
        print("=" * 50)
        print(f"  Loss:     {metrics['loss']:.4f}")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print("=" * 50 + "\n")
        return 0

    log.info("No action specified. Run with --help, --ablation, or --profile.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
