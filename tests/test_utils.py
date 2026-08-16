"""Tests for the utility modules (Phase 0)."""

from __future__ import annotations


def test_config_load():
    """Default config loads and converts to dataclass."""
    from rgssm.utils.config import load_config, config_to_dataclass

    cfg = load_config("default")
    assert cfg.model.d_model == 768
    assert cfg.model.stage == "A"

    typed = config_to_dataclass(cfg)
    assert typed.model.d_model == 768
    assert typed.training.lr == 5e-4


def test_config_overrides():
    """CLI-style overrides apply correctly."""
    from rgssm.utils.config import load_config

    cfg = load_config("default", overrides=["model.d_model=256", "model.stage=C"])
    assert cfg.model.d_model == 256
    assert cfg.model.stage == "C"


def test_logger():
    """Logger returns a named logger without errors."""
    from rgssm.utils.logging import get_logger

    logger = get_logger("test")
    assert logger.name == "test"
    logger.info("test message")  # should not raise


def test_seed_everything():
    """Seeding produces deterministic torch tensors."""
    import torch
    from rgssm.utils.device import seed_everything

    seed_everything(123)
    a = torch.randn(5)
    seed_everything(123)
    b = torch.randn(5)

    assert torch.allclose(a, b), "Seeding did not produce deterministic results"


def test_get_device():
    """get_device returns a valid torch.device."""
    import torch
    from rgssm.utils.device import get_device

    device = get_device()
    assert isinstance(device, torch.device)


def test_penman_parse():
    """penman can parse and round-trip a simple AMR graph."""
    import penman

    amr = "(w / want-01 :ARG0 (b / boy) :ARG1 (g / go-02 :ARG0 b))"
    graph = penman.decode(amr)

    assert graph.top == "w"
    instances = [t for t in graph.triples if t[1] == ":instance"]
    assert len(instances) == 3  # want-01, boy, go-02

    # Round-trip
    encoded = penman.encode(graph)
    graph2 = penman.decode(encoded)
    assert graph2.top == graph.top
