#!/usr/bin/env python3
"""
Model Parameter & Architecture Inspector for RGSSM.
===================================================
Provides comprehensive analysis of model parameters:
  - Total parameters, trainable parameters, frozen parameters
  - Model weight memory footprint (MB)
  - Component / Submodule breakdown (Embedding, Mamba streams, Readout, etc.)
  - Optional detailed layer-by-layer tensor listing

Usage:
  # Inspect trained checkpoint:
  python scripts/inspect_model.py --checkpoint checkpoints/cola/best.pt

  # Detailed layer-by-layer listing:
  python scripts/inspect_model.py --checkpoint checkpoints/cola/best.pt --detailed

  # Inspect a freshly built model configuration:
  python scripts/inspect_model.py --stage C --d-model 768 --n-layers 6 --task graph_classification
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rgssm.models import RGSSM, build_rgssm
from rgssm.inference import RGSSMPredictor


def format_num(n: int) -> str:
    """Format an integer with commas."""
    return f"{n:,}"


def format_bytes(num_bytes: int) -> str:
    """Format bytes into human-readable string (MB/GB)."""
    mb = num_bytes / (1024 ** 2)
    if mb >= 1024:
        return f"{mb / 1024:.2f} GB ({mb:.1f} MB)"
    return f"{mb:.2f} MB"


def get_parameter_summary(model: nn.Module) -> Dict[str, any]:
    """Calculate summary statistics for model parameters."""
    total_params = 0
    trainable_params = 0
    frozen_params = 0
    total_bytes = 0

    dtypes = set()
    for p in model.parameters():
        count = p.numel()
        total_params += count
        total_bytes += count * p.element_size()
        dtypes.add(str(p.dtype).replace("torch.", ""))
        if p.requires_grad:
            trainable_params += count
        else:
            frozen_params += count

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_params": frozen_params,
        "total_bytes": total_bytes,
        "dtypes": list(dtypes),
    }


def inspect_model(
    model: nn.Module,
    title: str = "RGSSM Architecture Parameter Breakdown",
    detailed: bool = False,
) -> None:
    """Print a rich formatted breakdown of model parameters."""
    console = Console()
    summary = get_parameter_summary(model)
    total_p = summary["total_params"]
    trainable_p = summary["trainable_params"]
    frozen_p = summary["frozen_params"]
    total_bytes = summary["total_bytes"]
    dtypes_str = ", ".join(summary["dtypes"])

    # High-level Summary Panel
    trainable_pct = (trainable_p / total_p * 100.0) if total_p > 0 else 0.0
    summary_text = (
        f"[bold cyan]Total Parameters:[/bold cyan]        [bold white]{format_num(total_p)}[/bold white]\n"
        f"[bold green]Trainable Parameters:[/bold green]    [bold green]{format_num(trainable_p)}[/bold green] ({trainable_pct:.2f}%)\n"
        f"[bold yellow]Non-trainable (Frozen):[/bold yellow] [bold yellow]{format_num(frozen_p)}[/bold yellow] ({100.0 - trainable_pct:.2f}%)\n"
        f"[bold magenta]Model Memory (Weights):[/bold magenta] [bold white]{format_bytes(total_bytes)}[/bold white]\n"
        f"[bold blue]Precision / Data Types:[/bold blue]  [white]{dtypes_str}[/white]"
    )
    console.print()
    console.print(Panel(summary_text, title=f"[bold gold1]{title}[/bold gold1]", expand=False))

    # Submodule Breakdown Table
    table = Table(title="Component Breakdown (Top-level & Major Submodules)", show_header=True, header_style="bold cyan")
    table.add_column("Component / Module", style="bold", min_width=32)
    table.add_column("Parameters", justify="right", style="green")
    table.add_column("% of Total", justify="right", style="magenta")
    table.add_column("Trainable", justify="right", style="yellow")
    table.add_column("Frozen", justify="right", style="dim")

    # Group components hierarchically
    components: List[Tuple[str, nn.Module]] = []
    if hasattr(model, "backbone") and isinstance(model.backbone, nn.Module):
        components.append(("[bold]backbone (total)[/bold]", model.backbone))
        for sub_name, sub_mod in model.backbone.named_children():
            components.append((f"  └─ backbone.{sub_name}", sub_mod))
    if hasattr(model, "task_head") and isinstance(model.task_head, nn.Module):
        components.append(("[bold]task_head (total)[/bold]", model.task_head))
        for sub_name, sub_mod in model.task_head.named_children():
            components.append((f"  └─ task_head.{sub_name}", sub_mod))

    if not components:
        # Fallback to general named_children
        for name, mod in model.named_children():
            components.append((name, mod))

    for comp_name, comp_mod in components:
        c_tot = sum(p.numel() for p in comp_mod.parameters())
        c_tr = sum(p.numel() for p in comp_mod.parameters() if p.requires_grad)
        c_fr = c_tot - c_tr
        pct = (c_tot / total_p * 100.0) if total_p > 0 else 0.0

        table.add_row(
            comp_name,
            format_num(c_tot),
            f"{pct:5.2f}%",
            format_num(c_tr),
            format_num(c_fr) if c_fr > 0 else "-",
        )

    console.print(table)

    # Detailed Tensor Listing (optional)
    if detailed:
        d_table = Table(title="Detailed Parameter Tensors (Layer-by-Layer)", show_header=True, header_style="bold yellow")
        d_table.add_column("Parameter Name", style="white", min_width=45)
        d_table.add_column("Shape", justify="center", style="cyan")
        d_table.add_column("Elements", justify="right", style="green")
        d_table.add_column("Dtype", justify="center", style="blue")
        d_table.add_column("Trainable", justify="center", style="magenta")

        for name, param in model.named_parameters():
            shape_str = "x".join(str(d) for d in param.shape)
            d_table.add_row(
                name,
                f"[{shape_str}]",
                format_num(param.numel()),
                str(param.dtype).replace("torch.", ""),
                "✓ Yes" if param.requires_grad else "✗ No",
            )

        console.print()
        console.print(d_table)


def main():
    parser = argparse.ArgumentParser(description="Inspect RGSSM Parameter Details")
    parser.add_argument("--checkpoint", type=str, help="Path to .pt checkpoint file")
    parser.add_argument("--task", type=str, default="graph_classification", help="Task type (graph_classification, pair_classification, pair_regression)")
    parser.add_argument("--num-classes", type=int, default=2, help="Number of classes")
    parser.add_argument("--stage", type=str, default="C", help="Architecture stage (A, B, C)")
    parser.add_argument("--d-model", type=int, default=768, help="Model hidden dimension")
    parser.add_argument("--n-layers", type=int, default=6, help="Number of SSM layers")
    parser.add_argument("--vocab-size", type=int, default=10000, help="Concept vocabulary size")
    parser.add_argument("--num-relations", type=int, default=128, help="Relation vocabulary size")
    parser.add_argument("--detailed", action="store_true", help="Print layer-by-layer tensor breakdown")

    args = parser.parse_args()

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.exists():
            print(f"Error: checkpoint file not found: {ckpt_path}", file=sys.stderr)
            sys.exit(1)

        ckpt_dir = ckpt_path.parent
        c_vocab = ckpt_dir / "concept_vocab.json"
        r_vocab = ckpt_dir / "relation_vocab.json"
        if not c_vocab.exists() or not r_vocab.exists():
            c_vocab = PROJECT_ROOT / "checkpoints" / "concept_vocab.json"
            r_vocab = PROJECT_ROOT / "checkpoints" / "relation_vocab.json"

        # Determine task from path if possible
        task = args.task
        if any(k in str(ckpt_path).lower() for k in ("mrpc", "rte", "wnli")):
            task = "pair_classification"
        elif "stsb" in str(ckpt_path).lower():
            task = "pair_regression"

        predictor = RGSSMPredictor.from_checkpoint(
            checkpoint_path=str(ckpt_path),
            concept_vocab_path=str(c_vocab),
            relation_vocab_path=str(r_vocab),
            task=task,
            num_classes=args.num_classes,
            stage=args.stage,
            device=torch.device("cpu"),
        )
        model = predictor.model
        title = f"Checkpoint Parameter Analysis: {ckpt_path.name} ({task})"
    else:
        model = build_rgssm(
            stage=args.stage,
            task=args.task,
            vocab_size=args.vocab_size,
            num_relations=args.num_relations,
            d_model=args.d_model,
            n_layers=args.n_layers,
            num_classes=args.num_classes,
        )
        title = f"RGSSM Architecture (Config: d_model={args.d_model}, n_layers={args.n_layers}, stage={args.stage})"

    inspect_model(model, title=title, detailed=args.detailed)


if __name__ == "__main__":
    main()

