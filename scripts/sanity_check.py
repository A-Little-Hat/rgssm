#!/usr/bin/env python3
"""
Phase 0 Sanity Check — RGSSM Environment Verification
======================================================

Exit criteria for Phase 0:
  1. penman parses a sample AMR string              ✓/✗
  2. mamba-ssm forward/backward on dummy tensor      ✓/✗ (or SKIP if no CUDA)
  3. rgssm package imports cleanly                   ✓/✗
  4. Config loads and validates                      ✓/✗

Run:
    python scripts/sanity_check.py
"""

from __future__ import annotations

import sys
import traceback

# ── Colours for terminal output ──────────────────────────────────────────────

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
BOLD = "\033[1m"
RESET = "\033[0m"


def ok(msg: str) -> None:
    print(f"  {GREEN}[OK]{RESET} {msg}")


def fail(msg: str) -> None:
    print(f"  {RED}[FAIL]{RESET} {msg}")


def skip(msg: str) -> None:
    print(f"  {YELLOW}[SKIP]{RESET} {msg}")


def header(msg: str) -> None:
    print(f"\n{BOLD}{'-' * 60}{RESET}")
    print(f"{BOLD}  {msg}{RESET}")
    print(f"{BOLD}{'-' * 60}{RESET}")


# ── Check 1: penman ──────────────────────────────────────────────────────────

def check_penman() -> bool:
    """Parse a sample AMR string with penman."""
    header("Check 1: penman — AMR parsing")

    try:
        import penman

        # A real AMR graph: "The boy wants to go."
        amr_string = """
        (w / want-01
           :ARG0 (b / boy)
           :ARG1 (g / go-02
                    :ARG0 b))
        """

        graph = penman.decode(amr_string)

        # Verify basic structure
        assert graph.top == "w", f"Expected top='w', got '{graph.top}'"
        assert len(graph.triples) > 0, "No triples found"

        # Check that we can find nodes
        instances = [t for t in graph.triples if t[1] == ":instance"]
        node_concepts = {t[0]: t[2] for t in instances}

        assert "w" in node_concepts, "Node 'w' not found"
        assert node_concepts["w"] == "want-01", f"Expected want-01, got {node_concepts['w']}"
        assert "b" in node_concepts, "Node 'b' not found"

        # Check reentrancy: 'b' appears as :ARG0 of both want-01 and go-02
        b_roles = [t for t in graph.triples if t[2] == "b" and t[1] != ":instance"]
        reentrant = len(b_roles) > 1

        ok(f"penman {penman.__version__} — parsed AMR with {len(graph.triples)} triples")
        ok(f"Found {len(instances)} nodes: {node_concepts}")
        ok(f"Reentrancy detected for node 'b': {reentrant}")

        return True

    except ImportError:
        fail("penman not installed — run: pip install penman")
        return False
    except Exception as e:
        fail(f"penman check failed: {e}")
        traceback.print_exc()
        return False


# ── Check 2: mamba-ssm ───────────────────────────────────────────────────────

def check_mamba() -> bool | None:
    """Run a forward + backward pass through a minimal Mamba block."""
    header("Check 2: mamba-ssm — forward/backward pass")

    try:
        import torch

        if not torch.cuda.is_available():
            skip("CUDA not available — mamba-ssm CUDA kernels require a GPU")
            skip("This is OK for development; full training requires CUDA")
            return None  # skip, not fail

        import mamba_ssm
        from mamba_ssm import Mamba

        # Create a minimal Mamba block
        d_model = 64
        batch_size = 2
        seq_len = 32

        model = Mamba(d_model=d_model, d_state=16, d_conv=4, expand=2).cuda()

        # Dummy input
        x = torch.randn(batch_size, seq_len, d_model, device="cuda", requires_grad=False)

        # Forward pass
        y = model(x)
        assert y.shape == x.shape, f"Shape mismatch: {y.shape} vs {x.shape}"

        # Backward pass
        loss = y.sum()
        loss.backward()

        # Check gradients exist
        has_grads = all(
            p.grad is not None for p in model.parameters() if p.requires_grad
        )

        ok(f"mamba-ssm {mamba_ssm.__version__} — forward pass: {x.shape} → {y.shape}")
        ok(f"Backward pass completed, gradients present: {has_grads}")

        return True

    except ImportError:
        skip("mamba-ssm not installed — install with:")
        skip("  pip install causal-conv1d --no-build-isolation")
        skip("  pip install mamba-ssm --no-build-isolation")
        return None
    except Exception as e:
        fail(f"mamba-ssm check failed: {e}")
        traceback.print_exc()
        return False


# ── Check 3: rgssm package import ────────────────────────────────────────────

def check_rgssm_import() -> bool:
    """Verify the rgssm package imports cleanly."""
    header("Check 3: rgssm package imports")

    try:
        import rgssm
        ok(f"rgssm {rgssm.__version__}")

        from rgssm.utils.config import load_config, RGSSMConfig
        ok("rgssm.utils.config — load_config, RGSSMConfig")

        from rgssm.utils.logging import get_logger, ExperimentTracker
        ok("rgssm.utils.logging — get_logger, ExperimentTracker")

        from rgssm.utils.device import get_device, seed_everything, print_environment_summary
        ok("rgssm.utils.device — get_device, seed_everything, print_environment_summary")

        return True

    except ImportError as e:
        fail(f"Import failed: {e}")
        traceback.print_exc()
        return False


# ── Check 4: config loading ──────────────────────────────────────────────────

def check_config() -> bool:
    """Load the default config and validate it."""
    header("Check 4: Configuration")

    try:
        from rgssm.utils.config import load_config, config_to_dataclass

        cfg = load_config("default")
        ok(f"Loaded default.yaml — {len(cfg)} top-level keys")

        typed_cfg = config_to_dataclass(cfg)
        ok(f"Converted to RGSSMConfig dataclass")
        ok(f"  model.d_model = {typed_cfg.model.d_model}")
        ok(f"  model.stage = {typed_cfg.model.stage}")
        ok(f"  training.lr = {typed_cfg.training.lr}")

        # Test CLI-style override
        cfg_override = load_config("default", overrides=["model.d_model=512", "model.stage=B"])
        assert cfg_override.model.d_model == 512
        assert cfg_override.model.stage == "B"
        ok("CLI overrides work: model.d_model=512, model.stage=B")

        return True

    except Exception as e:
        fail(f"Config check failed: {e}")
        traceback.print_exc()
        return False


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    print(f"\n{BOLD}RGSSM — Phase 0 Sanity Check{RESET}")
    print(f"{'=' * 60}")

    results = {}
    results["penman"] = check_penman()
    results["mamba"] = check_mamba()
    results["import"] = check_rgssm_import()
    results["config"] = check_config()

    # Summary
    header("Summary")
    all_pass = True
    for name, result in results.items():
        if result is True:
            ok(f"{name}: PASS")
        elif result is None:
            skip(f"{name}: SKIPPED (not critical)")
        else:
            fail(f"{name}: FAIL")
            all_pass = False

    print()
    if all_pass:
        print(f"{GREEN}{BOLD}Phase 0 exit criteria met! Ready to proceed to Phase 1 & 2.{RESET}")
        return 0
    else:
        print(f"{RED}{BOLD}Some checks failed. Fix the issues above before proceeding.{RESET}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
