"""
Tests for training infrastructure: collation, vocabularies, corruption, and trainer.

Tests verify:
  1. ConceptVocab builds from graphs, encodes/decodes, handles special tokens
  2. RelationVocab builds from graphs, encodes AMR relations
  3. Collation produces correct shapes, padding, and masking
  4. Denoising corruption masks the right proportion of tokens
  5. Trainer runs a single step, loss decreases, checkpoint round-trip works
  6. MetricTracker computes correct running averages
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch

from rgssm.data.amr_parser import SAMPLE_AMR_GRAPHS, load_sample_graphs
from rgssm.data.collate import (
    MASK_IDX,
    PAD_IDX,
    UNK_IDX,
    ConceptVocab,
    RelationVocab,
    apply_denoising_corruption,
    collate_amr_batch,
)
from rgssm.data.dataset import AMRDataset


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_graphs():
    return load_sample_graphs()


@pytest.fixture
def concept_vocab(sample_graphs):
    return ConceptVocab.from_graphs(sample_graphs)


@pytest.fixture
def relation_vocab(sample_graphs):
    return RelationVocab.from_graphs(sample_graphs)


@pytest.fixture
def sample_dataset(sample_graphs):
    return AMRDataset(sample_graphs)


# ── Test: ConceptVocab ──────────────────────────────────────────────────────

class TestConceptVocab:
    """Tests for concept vocabulary."""

    def test_special_tokens(self, concept_vocab):
        """Special tokens have fixed indices."""
        assert concept_vocab.encode("<pad>") == PAD_IDX
        assert concept_vocab.encode("<unk>") == UNK_IDX
        assert concept_vocab.encode("<mask>") == MASK_IDX

    def test_decode_special_tokens(self, concept_vocab):
        assert concept_vocab.decode(PAD_IDX) == "<pad>"
        assert concept_vocab.decode(UNK_IDX) == "<unk>"
        assert concept_vocab.decode(MASK_IDX) == "<mask>"

    def test_known_concepts(self, concept_vocab, sample_graphs):
        """Concepts from the sample graphs should be in the vocab."""
        for graph in sample_graphs:
            for node in graph.nodes.values():
                assert node.concept in concept_vocab, (
                    f"Concept {node.concept!r} not in vocab"
                )

    def test_encode_decode_roundtrip(self, concept_vocab):
        """Encoding then decoding returns the original concept."""
        for concept in ["want-01", "boy", "go-02"]:
            if concept in concept_vocab:
                idx = concept_vocab.encode(concept)
                assert concept_vocab.decode(idx) == concept

    def test_unknown_concept(self, concept_vocab):
        """Unknown concept maps to UNK."""
        assert concept_vocab.encode("nonexistent-99") == UNK_IDX

    def test_vocab_size(self, concept_vocab, sample_graphs):
        """Vocab size = special tokens + unique concepts."""
        all_concepts = set()
        for g in sample_graphs:
            for n in g.nodes.values():
                all_concepts.add(n.concept)
        assert len(concept_vocab) == len(all_concepts) + 3  # +3 special tokens

    def test_from_empty_graphs(self):
        """Building from empty list gives only special tokens."""
        vocab = ConceptVocab.from_graphs([])
        assert len(vocab) == 3  # pad, unk, mask

    def test_min_freq(self, sample_graphs):
        """min_freq filters out rare concepts."""
        vocab_all = ConceptVocab.from_graphs(sample_graphs, min_freq=1)
        vocab_freq = ConceptVocab.from_graphs(sample_graphs, min_freq=100)
        assert len(vocab_freq) <= len(vocab_all)


# ── Test: RelationVocab ─────────────────────────────────────────────────────

class TestRelationVocab:
    """Tests for relation vocabulary."""

    def test_has_common_relations(self, relation_vocab):
        """Common AMR relations should be in the vocab."""
        assert relation_vocab.encode(":ARG0") != 1  # not UNK
        assert relation_vocab.encode(":ARG1") != 1

    def test_unknown_relation(self, relation_vocab):
        """Unknown relation maps to UNK (index 1)."""
        assert relation_vocab.encode(":nonexistent") == 1

    def test_vocab_size(self, relation_vocab):
        """Should have pad + unk + actual relations."""
        assert len(relation_vocab) >= 4  # at least pad, unk, :ARG0, :ARG1


# ── Test: Collation ─────────────────────────────────────────────────────────

class TestCollation:
    """Tests for batch collation."""

    def test_collated_shapes(self, sample_dataset, concept_vocab, relation_vocab):
        """Collated batch has correct shapes."""
        samples = [sample_dataset[i] for i in range(len(sample_dataset))]
        batch = collate_amr_batch(samples, concept_vocab, relation_vocab)

        B = len(samples)
        N_max = max(s.graph.num_nodes for s in samples)

        assert batch["concept_ids"].shape == (B, N_max)
        assert batch["padding_mask"].shape == (B, N_max)
        assert batch["reentrant_mask"].shape == (B, N_max)
        assert batch["target_ids"].shape == (B, N_max)

    def test_padding_mask_correct(self, sample_dataset, concept_vocab, relation_vocab):
        """Padding mask is True for valid nodes, False for padding."""
        samples = [sample_dataset[i] for i in range(len(sample_dataset))]
        batch = collate_amr_batch(samples, concept_vocab, relation_vocab)

        for i, sample in enumerate(samples):
            n = sample.graph.num_nodes
            # Valid positions
            assert batch["padding_mask"][i, :n].all()
            # Padding positions (if any)
            N_max = batch["padding_mask"].shape[1]
            if n < N_max:
                assert not batch["padding_mask"][i, n:].any()

    def test_concept_ids_nonzero_for_valid(self, sample_dataset, concept_vocab, relation_vocab):
        """Valid node positions should have non-zero concept IDs."""
        samples = [sample_dataset[i] for i in range(len(sample_dataset))]
        batch = collate_amr_batch(samples, concept_vocab, relation_vocab)

        for i, sample in enumerate(samples):
            n = sample.graph.num_nodes
            # At least some valid positions have non-zero IDs
            valid_ids = batch["concept_ids"][i, :n]
            assert (valid_ids > 0).any()

    def test_target_ids_match_concept_ids(self, sample_dataset, concept_vocab, relation_vocab):
        """Before corruption, target_ids should match concept_ids."""
        samples = [sample_dataset[i] for i in range(len(sample_dataset))]
        batch = collate_amr_batch(samples, concept_vocab, relation_vocab)
        assert torch.equal(batch["concept_ids"], batch["target_ids"])


# ── Test: Denoising Corruption ──────────────────────────────────────────────

class TestDenoisingCorruption:
    """Tests for denoising corruption."""

    def test_output_shapes(self):
        """Corrupted IDs and mask have correct shapes."""
        B, N = 4, 16
        ids = torch.randint(3, 50, (B, N))
        mask = torch.ones(B, N, dtype=torch.bool)

        corrupted, corruption_mask = apply_denoising_corruption(ids, mask)
        assert corrupted.shape == (B, N)
        assert corruption_mask.shape == (B, N)

    def test_corruption_rate(self):
        """Approximately 15% of eligible tokens are selected."""
        B, N = 10, 200
        ids = torch.randint(3, 50, (B, N))  # all > MASK_IDX, all eligible
        mask = torch.ones(B, N, dtype=torch.bool)

        _, corruption_mask = apply_denoising_corruption(
            ids, mask, mask_prob=0.15,
        )

        rate = corruption_mask.float().mean().item()
        # Allow wide tolerance for small samples
        assert 0.05 < rate < 0.30, f"Corruption rate {rate:.3f} outside expected range"

    def test_pad_positions_not_corrupted(self):
        """Padding positions should never be corrupted."""
        B, N = 2, 10
        ids = torch.randint(3, 50, (B, N))
        mask = torch.zeros(B, N, dtype=torch.bool)
        mask[:, :5] = True  # only first 5 valid

        corrupted, corruption_mask = apply_denoising_corruption(ids, mask)
        # Padding positions (5:) should never be selected
        assert not corruption_mask[:, 5:].any()

    def test_special_tokens_not_corrupted(self):
        """Tokens with IDs <= MASK_IDX should not be corrupted."""
        B, N = 2, 10
        ids = torch.zeros(B, N, dtype=torch.long)  # all are pad (0)
        mask = torch.ones(B, N, dtype=torch.bool)

        _, corruption_mask = apply_denoising_corruption(ids, mask)
        assert not corruption_mask.any()

    def test_uncorrupted_positions_unchanged(self):
        """Positions NOT selected for corruption keep original values."""
        B, N = 4, 20
        ids = torch.randint(3, 50, (B, N))
        mask = torch.ones(B, N, dtype=torch.bool)

        corrupted, corruption_mask = apply_denoising_corruption(ids, mask)

        unchanged = ~corruption_mask
        assert torch.equal(corrupted[unchanged], ids[unchanged])


# ── Test: MetricTracker ─────────────────────────────────────────────────────

class TestMetricTracker:
    """Tests for metric tracking."""

    def test_basic_average(self):
        from rgssm.training.metrics import MetricTracker

        tracker = MetricTracker()
        tracker.update({"loss": 2.0})
        tracker.update({"loss": 4.0})

        result = tracker.compute()
        assert abs(result["loss"] - 3.0) < 1e-6

    def test_weighted_average(self):
        from rgssm.training.metrics import MetricTracker

        tracker = MetricTracker()
        tracker.update({"loss": 1.0}, n=3)
        tracker.update({"loss": 4.0}, n=1)

        result = tracker.compute()
        # Weighted: (1*3 + 4*1) / (3+1) = 7/4 = 1.75
        assert abs(result["loss"] - 1.75) < 1e-6

    def test_reset(self):
        from rgssm.training.metrics import MetricTracker

        tracker = MetricTracker()
        tracker.update({"loss": 5.0})
        tracker.reset()
        result = tracker.compute()
        assert len(result) == 0

    def test_multiple_metrics(self):
        from rgssm.training.metrics import MetricTracker

        tracker = MetricTracker()
        tracker.update({"loss": 1.0, "accuracy": 0.5})
        tracker.update({"loss": 3.0, "accuracy": 0.7})

        result = tracker.compute()
        assert abs(result["loss"] - 2.0) < 1e-6
        assert abs(result["accuracy"] - 0.6) < 1e-6


# ── Test: Trainer ───────────────────────────────────────────────────────────

@pytest.fixture
def small_setup(sample_graphs):
    """Build a minimal training setup for testing."""
    from rgssm.models.backbone import build_rgssm

    concept_vocab = ConceptVocab.from_graphs(sample_graphs)
    relation_vocab = RelationVocab.from_graphs(sample_graphs)
    dataset = AMRDataset(sample_graphs)

    model = build_rgssm(
        stage="A",
        task="denoising",
        vocab_size=len(concept_vocab),
        d_model=32,
        n_layers=1,
        d_state=4,
        d_conv=4,
        expand=2,
        dropout=0.0,
        use_cuda_mamba=False,
        num_relations=len(relation_vocab),
    )

    return model, dataset, concept_vocab, relation_vocab


class TestTrainer:
    """Tests for the training loop."""

    def test_single_train_step(self, small_setup):
        """A single training step runs without error."""
        from rgssm.training.trainer import build_optimizer, train_step

        model, dataset, concept_vocab, relation_vocab = small_setup

        samples = [dataset[i] for i in range(len(dataset))]
        batch = collate_amr_batch(samples, concept_vocab, relation_vocab)

        # Apply corruption
        corrupted, corruption_mask = apply_denoising_corruption(
            batch["concept_ids"], batch["padding_mask"],
            mask_idx=concept_vocab.mask_idx,
            vocab_size=len(concept_vocab),
        )
        batch["concept_ids"] = corrupted
        batch["corruption_mask"] = corruption_mask

        optimizer = build_optimizer(model, lr=1e-3)
        optimizer.zero_grad()

        metrics = train_step(model, batch, optimizer)
        assert "loss" in metrics
        assert "accuracy" in metrics
        assert metrics["loss"] > 0

    def test_loss_decreases(self, small_setup):
        """Loss should decrease over multiple steps."""
        from rgssm.training.trainer import build_optimizer, train_step

        model, dataset, concept_vocab, relation_vocab = small_setup

        samples = [dataset[i] for i in range(len(dataset))]
        batch = collate_amr_batch(samples, concept_vocab, relation_vocab)

        corrupted, corruption_mask = apply_denoising_corruption(
            batch["concept_ids"], batch["padding_mask"],
            mask_idx=concept_vocab.mask_idx,
            vocab_size=len(concept_vocab),
            mask_prob=0.5,  # higher mask rate for stronger signal
        )
        batch["concept_ids"] = corrupted
        batch["corruption_mask"] = corruption_mask

        optimizer = build_optimizer(model, lr=5e-3)
        optimizer.zero_grad()

        losses = []
        for step in range(25):
            # Create clean copy of batch dict for each step
            step_batch = {k: v.clone() for k, v in batch.items()}
            metrics = train_step(model, step_batch, optimizer, grad_clip=1.0, step_idx=step)
            losses.append(metrics["loss"])

        # Loss should decrease from start to end
        assert min(losses[-5:]) < losses[0], (
            f"Loss did not decrease: initial={losses[0]:.4f}, best_recent={min(losses[-5:]):.4f}"
        )

    def test_checkpoint_roundtrip(self, small_setup):
        """Save and load checkpoint produces identical model state."""
        from rgssm.training.trainer import RGSSMTrainer

        model, dataset, concept_vocab, relation_vocab = small_setup

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = RGSSMTrainer(
                model=model,
                train_dataset=dataset,
                val_dataset=None,
                concept_vocab=concept_vocab,
                relation_vocab=relation_vocab,
                checkpoint_dir=tmpdir,
                log_dir=tmpdir,
                max_steps=1,
                device=torch.device("cpu"),
            )

            # Save checkpoint
            ckpt_path = trainer.save_checkpoint("test.pt")
            assert Path(ckpt_path).exists()

            # Get current state
            original_state = {k: v.clone() for k, v in model.state_dict().items()}

            # Modify model weights
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(1.0)

            # Verify weights changed
            modified_state = model.state_dict()
            assert not all(
                torch.equal(original_state[k], modified_state[k])
                for k in original_state
            )

            # Load checkpoint
            trainer.load_checkpoint(str(ckpt_path))

            # Verify weights restored
            restored_state = model.state_dict()
            for k in original_state:
                assert torch.equal(original_state[k], restored_state[k]), (
                    f"Weight {k} not restored correctly"
                )

    def test_build_optimizer(self, small_setup):
        """Optimizer construction works and has parameter groups."""
        from rgssm.training.trainer import build_optimizer

        model = small_setup[0]
        optimizer = build_optimizer(model, lr=1e-3, weight_decay=0.01)
        assert len(optimizer.param_groups) == 2  # decay + no_decay

    def test_build_scheduler(self, small_setup):
        """Scheduler construction and warmup behavior."""
        from rgssm.training.trainer import build_optimizer, build_scheduler

        model = small_setup[0]
        optimizer = build_optimizer(model, lr=1e-3)
        scheduler = build_scheduler(optimizer, warmup_steps=10, max_steps=100)

        # Initial LR should be 0 (warmup starts at 0)
        lrs = []
        for step in range(15):
            lrs.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()

        # LR should increase during warmup
        assert lrs[5] > lrs[0]
        # LR should be near peak at end of warmup
        assert lrs[10] > lrs[5]


# ── Test: Mixed Precision (AMP FP16 / BF16) ──────────────────────────────────

class TestMixedPrecisionAMP:
    """Tests for Automatic Mixed Precision (AMP) integration with GradScaler."""

    def test_amp_train_step_fp16(self, small_setup):
        """train_step runs under AMP FP16 with GradScaler."""
        from rgssm.training.trainer import build_optimizer, train_step

        model, dataset, concept_vocab, relation_vocab = small_setup
        samples = [dataset[0], dataset[1]]
        batch = collate_amr_batch(samples, concept_vocab, relation_vocab)

        corrupted, corruption_mask = apply_denoising_corruption(
            batch["concept_ids"], batch["padding_mask"],
            mask_idx=concept_vocab.mask_idx,
            vocab_size=len(concept_vocab),
        )
        batch["concept_ids"] = corrupted
        batch["corruption_mask"] = corruption_mask

        device = next(model.parameters()).device
        optimizer = build_optimizer(model, lr=1e-3)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

        metrics = train_step(
            model=model,
            batch=batch,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=True,
            amp_dtype=torch.float16,
            step_idx=0,
        )

        assert "loss" in metrics
        assert "accuracy" in metrics
        assert metrics["loss"] > 0

    def test_amp_train_step_bf16(self, small_setup):
        """train_step runs under AMP BF16."""
        from rgssm.training.trainer import build_optimizer, train_step

        model, dataset, concept_vocab, relation_vocab = small_setup
        samples = [dataset[0], dataset[1]]
        batch = collate_amr_batch(samples, concept_vocab, relation_vocab)

        corrupted, corruption_mask = apply_denoising_corruption(
            batch["concept_ids"], batch["padding_mask"],
            mask_idx=concept_vocab.mask_idx,
            vocab_size=len(concept_vocab),
        )
        batch["concept_ids"] = corrupted
        batch["corruption_mask"] = corruption_mask

        optimizer = build_optimizer(model, lr=1e-3)

        metrics = train_step(
            model=model,
            batch=batch,
            optimizer=optimizer,
            scaler=None,
            use_amp=True,
            amp_dtype=torch.bfloat16,
            step_idx=0,
        )

        assert "loss" in metrics
        assert "accuracy" in metrics
        assert metrics["loss"] > 0

    def test_amp_eval_step(self, small_setup):
        """eval_step runs under AMP autocast."""
        from rgssm.training.trainer import eval_step

        model, dataset, concept_vocab, relation_vocab = small_setup
        samples = [dataset[0], dataset[1]]
        batch = collate_amr_batch(samples, concept_vocab, relation_vocab)

        corrupted, corruption_mask = apply_denoising_corruption(
            batch["concept_ids"], batch["padding_mask"],
            mask_idx=concept_vocab.mask_idx,
            vocab_size=len(concept_vocab),
        )
        batch["concept_ids"] = corrupted
        batch["corruption_mask"] = corruption_mask

        metrics = eval_step(
            model=model,
            batch=batch,
            use_amp=True,
            amp_dtype=torch.float16,
        )

        assert "loss" in metrics
        assert "accuracy" in metrics

    def test_trainer_with_amp(self, small_setup, tmp_path):
        """RGSSMTrainer runs with AMP enabled."""
        from rgssm.training.trainer import RGSSMTrainer

        model, dataset, concept_vocab, relation_vocab = small_setup

        trainer = RGSSMTrainer(
            model=model,
            train_dataset=dataset,
            val_dataset=dataset,
            concept_vocab=concept_vocab,
            relation_vocab=relation_vocab,
            lr=1e-3,
            max_steps=5,
            batch_size=2,
            eval_every=2,
            save_every=5,
            use_amp=True,
            amp_dtype="fp16",
            checkpoint_dir=str(tmp_path / "checkpoints"),
            log_dir=str(tmp_path / "logs"),
        )

        metrics = trainer.train()
        assert "loss" in metrics
        assert trainer.global_step == 5
        assert (tmp_path / "checkpoints" / "final.pt").exists()
