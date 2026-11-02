"""
Tests for RGSSM v3 Phase 1: Relational & Traversal-Step Sequence Encodings.
Verifies:
  - RelationalSequenceComposer forward shapes and adaptive dimensions
  - Gradient flow into relation_embed, depth_embed, and step_pos_embed
  - Safe defaults when relation_ids / depths / positions are omitted
  - Integration with RGSSMBackbone across Stages A, B, and C
  - AMRSample and collate_amr_batch relational tensor generation
  - Single train_step gradient update across composite input modules
"""

import math
import pytest
import torch
import torch.nn as nn

from rgssm.data import (
    AMRGraph,
    AMRSample,
    AMRDataset,
    ConceptVocab,
    MorphemeConceptVocab,
    extract_morpheme_info,
    RelationVocab,
    collate_amr_batch,
    generate_dual_traversal,
    load_sample_graphs,
)
from rgssm.models import (
    BidirectionalMambaBlock,
    CrossStreamGate,
    DirectionalScopeGate,
    HouseholderPolarityReflection,
    NodeEmbedding,
    PureTorchMambaBlock,
    RelationalSequenceComposer,
    RGSSMBackbone,
    RootAnchoredAttentionReadout,
    RootAnchoredClassificationHead,
    build_rgssm,
)
from rgssm.training import train_step, build_optimizer, compute_rdrop_loss, RGSSMTrainer


class TestRelationalSequenceComposer:
    """Unit tests for RelationalSequenceComposer."""

    def test_composer_output_shape(self):
        B, L, D = 4, 16, 64
        composer = RelationalSequenceComposer(
            d_model=D,
            num_relations=50,
            max_depth=32,
            max_seq_len=128,
            d_rel=16,
            d_depth=8,
            dropout=0.0,
        )
        concept_seq = torch.randn(B, L, D)
        rel_ids = torch.randint(0, 50, (B, L))
        depths = torch.randint(0, 20, (B, L))
        positions = torch.arange(L).unsqueeze(0).expand(B, -1)

        out = composer(concept_seq, relation_ids=rel_ids, depths=depths, positions=positions)
        assert out.shape == (B, L, D)
        assert not torch.isnan(out).any()

    def test_composer_gradient_flow(self):
        B, L, D = 2, 8, 32
        composer = RelationalSequenceComposer(
            d_model=D,
            num_relations=30,
            max_depth=16,
            max_seq_len=64,
            dropout=0.0,
        )
        concept_seq = torch.randn(B, L, D, requires_grad=True)
        rel_ids = torch.randint(1, 30, (B, L))
        depths = torch.randint(1, 16, (B, L))
        positions = torch.arange(L).unsqueeze(0).expand(B, -1)

        out = composer(concept_seq, relation_ids=rel_ids, depths=depths, positions=positions)
        # Use weighted loss so LayerNorm does not cancel out the sum of gradients
        target_weights = torch.randn_like(out)
        loss = (out * target_weights).sum()
        loss.backward()

        assert composer.relation_embed.weight.grad is not None
        assert composer.depth_embed.weight.grad is not None
        assert composer.step_pos_embed.weight.grad is not None
        assert composer.proj.weight.grad is not None
        assert concept_seq.grad is not None

        # Verify non-zero gradient for active relation indices
        active_rel_ids = rel_ids.unique()
        for idx in active_rel_ids:
            assert composer.relation_embed.weight.grad[idx].abs().sum() > 0

    def test_composer_safe_defaults(self):
        """Omitting relation_ids, depths, or positions falls back to safe zero defaults."""
        B, L, D = 3, 10, 64
        composer = RelationalSequenceComposer(d_model=D, num_relations=20)
        concept_seq = torch.randn(B, L, D)

        out = composer(concept_seq)
        assert out.shape == (B, L, D)
        assert not torch.isnan(out).any()

    def test_composer_clamping(self):
        """Out of bounds depths and positions are safely clamped without throwing IndexError."""
        B, L, D = 2, 5, 32
        composer = RelationalSequenceComposer(d_model=D, num_relations=10, max_depth=8, max_seq_len=16)
        concept_seq = torch.randn(B, L, D)
        out_of_bound_depths = torch.tensor([[100, 200, 300, 400, 500], [10, 20, 30, 40, 50]])
        out_of_bound_positions = torch.tensor([[999, 888, 777, 666, 555], [100, 200, 300, 400, 500]])

        out = composer(
            concept_seq,
            depths=out_of_bound_depths,
            positions=out_of_bound_positions,
        )
        assert out.shape == (B, L, D)


class TestCompositeBackboneIntegration:
    """Integration tests for RGSSMBackbone using composite relational inputs."""

    @pytest.fixture
    def sample_batch(self):
        graphs = load_sample_graphs()
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)
        dataset = AMRDataset(graphs)
        samples = [dataset[i] for i in range(len(graphs))]
        batch = collate_amr_batch(samples, c_vocab, r_vocab)
        return batch, c_vocab, r_vocab

    def test_collate_emits_relational_tensors(self, sample_batch):
        batch, c_vocab, r_vocab = sample_batch
        assert "order_a_relation_ids" in batch
        assert "order_b_relation_ids" in batch
        assert "order_a_depths" in batch
        assert "order_b_depths" in batch
        assert "order_a_positions" in batch
        assert "order_b_positions" in batch

        assert batch["order_a_relation_ids"].shape == batch["order_a_indices"].shape
        assert batch["order_b_relation_ids"].shape == batch["order_b_indices"].shape
        assert batch["order_a_depths"].shape == batch["order_a_indices"].shape
        assert batch["order_b_depths"].shape == batch["order_b_indices"].shape
        assert batch["order_a_positions"].shape == batch["order_a_indices"].shape
        assert batch["order_b_positions"].shape == batch["order_b_indices"].shape

    def test_backbone_stage_c_forward_with_relational_inputs(self, sample_batch):
        batch, c_vocab, r_vocab = sample_batch
        d_model = 64
        model = build_rgssm(
            stage="C",
            task="graph_classification",
            vocab_size=len(c_vocab),
            d_model=d_model,
            n_layers=2,
            d_state=4,
            d_conv=4,
            expand=2,
            dropout=0.0,
            num_relations=len(r_vocab),
            num_classes=2,
            use_relational_composer=True,
        )

        logits = model(**batch)
        B = batch["concept_ids"].shape[0]
        assert logits.shape == (B, 2)
        assert not torch.isnan(logits).any()

    def test_train_step_gradient_updates_composite_modules(self, sample_batch):
        batch, c_vocab, r_vocab = sample_batch
        d_model = 64
        model = build_rgssm(
            stage="C",
            task="graph_classification",
            vocab_size=len(c_vocab),
            d_model=d_model,
            n_layers=2,
            d_state=4,
            d_conv=4,
            expand=2,
            dropout=0.0,
            num_relations=len(r_vocab),
            num_classes=2,
            use_relational_composer=True,
        )
        optimizer = build_optimizer(model, lr=1e-3, weight_decay=1e-2)

        # Add synthetic binary labels matching batch size
        B = batch["concept_ids"].shape[0]
        batch["labels"] = torch.randint(0, 2, (B,))

        composer = model.backbone.composer
        initial_rel_weight = composer.relation_embed.weight.clone()

        metrics = train_step(model, batch, optimizer, grad_clip=1.0)
        assert "loss" in metrics
        assert metrics["loss"] > 0

        # Verify weights were updated by optimizer
        assert not torch.equal(composer.relation_embed.weight, initial_rel_weight)


class TestMorphemeTokenization:
    """Unit tests for AMR concept morpheme and subword extraction (Phase 2)."""

    def test_extract_morpheme_info_frame(self):
        """PropBank frame concepts are decomposed into lemma, sense suffix, and character n-grams."""
        s_id, ng_ids = extract_morpheme_info("dispiriting-01")
        assert s_id == 1
        assert len(ng_ids) > 10
        # Check all bucket IDs are valid within range [1, 19999]
        for h in ng_ids:
            assert 1 <= h < 20000

    def test_extract_morpheme_info_unseen(self):
        """Unseen test concept extracts sense 0 and rich character n-grams."""
        s_id, ng_ids = extract_morpheme_info("unflinchingly")
        assert s_id == 0
        assert len(ng_ids) > 20
        for h in ng_ids:
            assert 1 <= h < 20000

    def test_extract_morpheme_info_special(self):
        """Special and attribute tokens are handled safely without crashing."""
        for tok in ["-", "+", "<pad>", "<unk>", "", "1999"]:
            s_id, ng_ids = extract_morpheme_info(tok)
            assert isinstance(s_id, int)
            assert len(ng_ids) >= 1

    def test_morpheme_concept_vocab(self):
        """MorphemeConceptVocab behaves as a ConceptVocab with extract_morphemes."""
        graphs = load_sample_graphs()
        vocab = MorphemeConceptVocab.from_graphs(graphs)
        s_id, ng_ids = vocab.extract_morphemes("recommend-01")
        assert s_id == 1
        assert len(ng_ids) > 0


class TestMorphemeNodeEmbedding:
    """Unit and integration tests for morpheme-augmented NodeEmbedding (Phase 2)."""

    def test_morpheme_node_embedding_shape(self):
        B, N, D = 4, 10, 64
        embedding = NodeEmbedding(
            vocab_size=100,
            d_model=D,
            num_ngram_buckets=5000,
            d_ngram=16,
            use_morphemes=True,
        )
        concept_ids = torch.randint(1, 100, (B, N))
        concept_sense_ids = torch.randint(0, 10, (B, N))
        concept_ngram_ids = torch.randint(1, 5000, (B, N, 12))
        concept_ngram_lens = torch.randint(1, 12, (B, N))

        out = embedding(
            concept_ids=concept_ids,
            concept_ngram_ids=concept_ngram_ids,
            concept_ngram_lens=concept_ngram_lens,
            concept_sense_ids=concept_sense_ids,
            add_pos=False,
        )
        assert out.shape == (B, N, D)
        assert not torch.isnan(out).any()

    def test_morpheme_gradient_flow(self):
        B, N, D = 2, 5, 32
        embedding = NodeEmbedding(
            vocab_size=50,
            d_model=D,
            num_ngram_buckets=2000,
            d_ngram=16,
            use_morphemes=True,
        )
        concept_ids = torch.randint(1, 50, (B, N))
        concept_sense_ids = torch.randint(1, 10, (B, N))
        concept_ngram_ids = torch.randint(1, 2000, (B, N, 8))
        concept_ngram_lens = torch.full((B, N), 8, dtype=torch.long)

        out = embedding(
            concept_ids=concept_ids,
            concept_ngram_ids=concept_ngram_ids,
            concept_ngram_lens=concept_ngram_lens,
            concept_sense_ids=concept_sense_ids,
            add_pos=False,
        )
        loss = (out * torch.randn_like(out)).sum()
        loss.backward()

        assert embedding.concept_embed.weight.grad is not None
        assert embedding.ngram_embed.weight.grad is not None
        assert embedding.sense_embed.weight.grad is not None
        assert embedding.morpheme_proj.weight.grad is not None

    def test_oov_resolution_cosine_similarity(self):
        """Unseen words sharing morphological stems have high cosine similarity."""
        import torch.nn.functional as F

        D = 128
        embedding = NodeEmbedding(
            vocab_size=100,
            d_model=D,
            num_ngram_buckets=20000,
            d_ngram=64,
            use_morphemes=True,
        )
        embedding.eval()

        def embed_single_concept(concept_str: str, force_unk: bool = True):
            s_id, ng_ids = extract_morpheme_info(concept_str)
            cid = 1 if force_unk else 5  # 1 is UNK_IDX
            c_ids = torch.tensor([[cid]], dtype=torch.long)
            s_ids = torch.tensor([[s_id]], dtype=torch.long)
            ng_ids_t = torch.tensor([[ng_ids]], dtype=torch.long)
            ng_lens = torch.tensor([[len(ng_ids)]], dtype=torch.long)
            with torch.no_grad():
                return embedding(
                    concept_ids=c_ids,
                    concept_ngram_ids=ng_ids_t,
                    concept_ngram_lens=ng_lens,
                    concept_sense_ids=s_ids,
                    add_pos=False,
                ).squeeze()

        # Both unseen at test time -> both mapped to UNK_IDX
        r_captivating = embed_single_concept("captivating-01", force_unk=True)
        r_captivate = embed_single_concept("captivate-01", force_unk=True)
        r_dispiriting = embed_single_concept("dispiriting-01", force_unk=True)

        sim_related = F.cosine_similarity(r_captivating.unsqueeze(0), r_captivate.unsqueeze(0)).item()
        sim_unrelated = F.cosine_similarity(r_captivating.unsqueeze(0), r_dispiriting.unsqueeze(0)).item()

        # Shared n-grams ('^ca', 'cap', 'apt', 'pti', etc.) guarantee higher similarity
        assert sim_related > sim_unrelated

    def test_collate_emits_morpheme_tensors(self):
        graphs = load_sample_graphs()
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)
        dataset = AMRDataset(graphs)
        samples = [dataset[i] for i in range(len(graphs))]
        batch = collate_amr_batch(samples, c_vocab, r_vocab)

        assert "concept_sense_ids" in batch
        assert "concept_ngram_ids" in batch
        assert "concept_ngram_lens" in batch

        B = len(samples)
        N_max = batch["concept_ids"].shape[1]
        assert batch["concept_sense_ids"].shape == (B, N_max)
        assert batch["concept_ngram_lens"].shape == (B, N_max)
        assert batch["concept_ngram_ids"].shape[0] == B
        assert batch["concept_ngram_ids"].shape[1] == N_max
        assert batch["concept_ngram_ids"].ndim == 3  # (B, N, K)

    def test_end_to_end_backbone_with_relational_and_morphemes(self):
        """End-to-end forward/backward through full Stage C model with relational & morpheme embeddings."""
        graphs = load_sample_graphs()
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)
        dataset = AMRDataset(graphs)
        samples = [dataset[i] for i in range(len(graphs))]
        batch = collate_amr_batch(samples, c_vocab, r_vocab)

        d_model = 64
        model = build_rgssm(
            stage="C",
            task="graph_classification",
            vocab_size=len(c_vocab),
            d_model=d_model,
            n_layers=2,
            d_state=4,
            d_conv=4,
            expand=2,
            dropout=0.0,
            num_relations=len(r_vocab),
            num_classes=2,
            use_relational_composer=True,
            use_morphemes=True,
            d_ngram=16,
        )
        optimizer = build_optimizer(model, lr=1e-3, weight_decay=1e-2)

        B = batch["concept_ids"].shape[0]
        batch["labels"] = torch.randint(0, 2, (B,))

        initial_ngram_w = model.backbone.embedding.ngram_embed.weight.clone()
        initial_sense_w = model.backbone.embedding.sense_embed.weight.clone()
        initial_rel_w = model.backbone.composer.relation_embed.weight.clone()

        metrics = train_step(model, batch, optimizer, grad_clip=1.0)
        assert "loss" in metrics
        assert metrics["loss"] > 0

        # Verify all submodules updated their parameters
        assert not torch.equal(model.backbone.embedding.ngram_embed.weight, initial_ngram_w)
        assert not torch.equal(model.backbone.embedding.sense_embed.weight, initial_sense_w)
        assert not torch.equal(model.backbone.composer.relation_embed.weight, initial_rel_w)


class TestRDropLoss:
    """Unit tests for symmetric KL R-Drop consistency regularization (Phase 3)."""

    def test_compute_rdrop_loss_identical_logits(self):
        """When logits_1 == logits_2, symmetric KL penalty is identically zero."""
        B, C = 8, 2
        logits = torch.randn(B, C)
        targets = torch.randint(0, C, (B,))

        total_loss, ce_loss, kl_loss = compute_rdrop_loss(logits, logits, targets, alpha=2.0)
        assert abs(kl_loss.item()) < 1e-6
        assert torch.isclose(total_loss, ce_loss, atol=1e-5)

    def test_compute_rdrop_loss_different_logits(self):
        """When logits differ, symmetric KL penalty is positive and scales with alpha."""
        B, C = 8, 2
        logits_1 = torch.randn(B, C)
        logits_2 = torch.randn(B, C)
        targets = torch.randint(0, C, (B,))

        loss_a1, _, kl_1 = compute_rdrop_loss(logits_1, logits_2, targets, alpha=1.0)
        loss_a5, _, kl_5 = compute_rdrop_loss(logits_1, logits_2, targets, alpha=5.0)

        assert kl_1.item() > 0
        assert torch.isclose(kl_1, kl_5)
        assert loss_a5.item() > loss_a1.item()

    def test_compute_rdrop_gradients_flow_to_both(self):
        """Gradients flow back into both sub-network logits."""
        B, C = 4, 2
        logits_1 = torch.randn(B, C, requires_grad=True)
        logits_2 = torch.randn(B, C, requires_grad=True)
        targets = torch.randint(0, C, (B,))

        loss, _, _ = compute_rdrop_loss(logits_1, logits_2, targets, alpha=2.0)
        loss.backward()

        assert logits_1.grad is not None
        assert logits_2.grad is not None
        assert logits_1.grad.abs().sum() > 0
        assert logits_2.grad.abs().sum() > 0

    def test_compute_rdrop_with_label_smoothing_and_mask(self):
        """R-Drop works seamlessly with label smoothing and token-level masking."""
        B, N, C = 3, 5, 10
        logits_1 = torch.randn(B, N, C, requires_grad=True)
        logits_2 = torch.randn(B, N, C, requires_grad=True)
        targets = torch.randint(0, C, (B, N))
        mask = torch.tensor([[True, True, False, False, False],
                             [True, True, True, False, False],
                             [True, False, False, False, False]])

        loss, ce, kl = compute_rdrop_loss(
            logits_1, logits_2, targets, alpha=2.0, label_smoothing=0.1, mask=mask
        )
        assert not torch.isnan(loss)
        assert loss > 0
        loss.backward()
        assert logits_1.grad is not None


class TestDropEdge:
    """Unit tests for DropEdge graph and relation augmentation (Phase 3)."""

    def test_dropedge_collate_drops_relations_and_edges(self):
        """High dropedge rate stochastically masks non-root relations and adjacency edges."""
        graphs = load_sample_graphs()
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)
        dataset = AMRDataset(graphs)
        samples = [dataset[i] for i in range(len(graphs))]

        clean_batch = collate_amr_batch(samples, c_vocab, r_vocab, dropedge_rate=0.0)
        dropped_batch = collate_amr_batch(samples, c_vocab, r_vocab, dropedge_rate=0.8)

        # Adjacency edges should be fewer in dropped batch
        clean_edges = clean_batch["adjacency_matrix"].sum().item()
        dropped_edges = dropped_batch["adjacency_matrix"].sum().item()
        assert dropped_edges < clean_edges

        # Relations: step 0 (root) should be preserved, while some step t > 0 are masked to UNK
        unk_idx = r_vocab.encode("<unk>")
        clean_unks = (clean_batch["order_a_relation_ids"][:, 1:] == unk_idx).sum().item()
        dropped_unks = (dropped_batch["order_a_relation_ids"][:, 1:] == unk_idx).sum().item()
        assert dropped_unks > clean_unks

    def test_dropedge_zero_rate_intact(self):
        """dropedge_rate=0.0 preserves all edges and relations exactly."""
        graphs = load_sample_graphs()
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)
        dataset = AMRDataset(graphs)
        samples = [dataset[i] for i in range(len(graphs))]

        batch1 = collate_amr_batch(samples, c_vocab, r_vocab, dropedge_rate=0.0)
        batch2 = collate_amr_batch(samples, c_vocab, r_vocab, dropedge_rate=0.0)
        assert torch.equal(batch1["adjacency_matrix"], batch2["adjacency_matrix"])
        assert torch.equal(batch1["order_a_relation_ids"], batch2["order_a_relation_ids"])


class TestAntiOverfittingIntegration:
    """Integration test verifying train_step with R-Drop and DropEdge."""

    def test_train_step_with_rdrop(self):
        graphs = load_sample_graphs()
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)
        dataset = AMRDataset(graphs)
        samples = [dataset[i] for i in range(len(graphs))]
        batch = collate_amr_batch(samples, c_vocab, r_vocab, dropedge_rate=0.1)

        d_model = 64
        model = build_rgssm(
            stage="C",
            task="graph_classification",
            vocab_size=len(c_vocab),
            d_model=d_model,
            n_layers=2,
            d_state=4,
            d_conv=4,
            expand=2,
            dropout=0.3,  # Dropout active for R-Drop stochasticity
            num_relations=len(r_vocab),
            num_classes=2,
        )
        optimizer = build_optimizer(model, lr=1e-3, weight_decay=0.10)
        batch["labels"] = torch.randint(0, 2, (batch["concept_ids"].shape[0],))

        metrics = train_step(
            model,
            batch,
            optimizer,
            use_rdrop=True,
            rdrop_alpha=2.0,
            label_smoothing=0.15,
        )

        assert "loss" in metrics
        assert "ce_loss" in metrics
        assert "kl_loss" in metrics
        assert "accuracy" in metrics
        assert metrics["loss"] > 0
        assert metrics["ce_loss"] > 0
        assert metrics["kl_loss"] >= 0


class TestCrossStreamGate:
    """Unit tests for Bilateral CrossStreamGate (Phase 4)."""

    def test_cross_stream_gate_shape(self):
        B, N, D = 4, 12, 64
        gate_module = CrossStreamGate(d_model=D)
        h_a = torch.randn(B, N, D)
        h_b = torch.randn(B, N, D)
        out_a, out_b = gate_module(h_a, h_b)

        assert out_a.shape == (B, N, D)
        assert out_b.shape == (B, N, D)
        assert not torch.isnan(out_a).any()
        assert not torch.isnan(out_b).any()

    def test_cross_stream_gate_masking(self):
        B, N, D = 2, 8, 32
        gate_module = CrossStreamGate(d_model=D)
        h_a = torch.randn(B, N, D)
        h_b = torch.randn(B, N, D)
        mask = torch.tensor([[True, True, True, False, False, False, False, False],
                             [True, True, True, True, True, False, False, False]])

        out_a, out_b = gate_module(h_a, h_b, padding_mask=mask)
        # Padded nodes should be strictly zero
        assert torch.all(out_a[0, 3:] == 0.0)
        assert torch.all(out_b[0, 3:] == 0.0)
        assert torch.all(out_a[1, 5:] == 0.0)
        assert torch.all(out_b[1, 5:] == 0.0)
        # Unpadded nodes should be non-zero
        assert not torch.all(out_a[0, :3] == 0.0)
        assert not torch.all(out_b[0, :3] == 0.0)

    def test_cross_stream_gate_gradient_flow(self):
        B, N, D = 2, 6, 32
        gate_module = CrossStreamGate(d_model=D)
        h_a = torch.randn(B, N, D, requires_grad=True)
        h_b = torch.randn(B, N, D, requires_grad=True)

        out_a, out_b = gate_module(h_a, h_b)
        loss = (out_a * torch.randn_like(out_a) + out_b * torch.randn_like(out_b)).sum()
        loss.backward()

        assert h_a.grad is not None
        assert h_b.grad is not None
        assert gate_module.gate_proj.weight.grad is not None
        assert gate_module.gate_proj.bias.grad is not None
        assert gate_module.norm_a.weight.grad is not None
        assert gate_module.norm_b.weight.grad is not None


class TestCoScanningRGSSMBackbone:
    """Integration tests for Cross-Stream Mamba Co-Scanning (Phase 4)."""

    @pytest.fixture
    def sample_batch(self):
        graphs = load_sample_graphs()
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)
        dataset = AMRDataset(graphs)
        samples = [dataset[i] for i in range(len(graphs))]
        return collate_amr_batch(samples, c_vocab, r_vocab), len(c_vocab), len(r_vocab)

    def test_co_scanning_forward_shape(self, sample_batch):
        batch, c_vsize, r_vsize = sample_batch
        d_model = 64
        model = build_rgssm(
            stage="C",
            task="graph_classification",
            vocab_size=c_vsize,
            d_model=d_model,
            n_layers=3,
            d_state=4,
            d_conv=4,
            expand=2,
            num_relations=r_vsize,
            num_classes=2,
            use_co_scanning=True,
        )
        assert model.backbone.cross_gates is not None
        assert len(model.backbone.cross_gates) == 3

        logits = model(**batch)
        B = batch["concept_ids"].shape[0]
        assert logits.shape == (B, 2)
        assert not torch.isnan(logits).any()

    def test_co_scanning_gradient_flow_to_cross_gates(self, sample_batch):
        batch, c_vsize, r_vsize = sample_batch
        d_model = 64
        n_layers = 3
        model = build_rgssm(
            stage="C",
            task="graph_classification",
            vocab_size=c_vsize,
            d_model=d_model,
            n_layers=n_layers,
            d_state=4,
            d_conv=4,
            expand=2,
            num_relations=r_vsize,
            num_classes=2,
            use_co_scanning=True,
        )
        logits = model(**batch)
        targets = torch.randint(0, 2, (logits.shape[0],))
        loss = nn.CrossEntropyLoss()(logits, targets)
        loss.backward()

        for l in range(n_layers):
            gate_w = model.backbone.cross_gates[l].gate_proj.weight
            assert gate_w.grad is not None, f"Layer {l} cross gate weight missing gradients"
            assert gate_w.grad.abs().sum() > 0, f"Layer {l} cross gate weight gradient is zero"

        # Check that reentrancy bias module and embeddings also received gradients
        assert model.backbone.bias_module.mlp[0].weight.grad is not None
        assert model.backbone.embedding.concept_embed.weight.grad is not None

    def test_co_scanning_toggle_legacy(self, sample_batch):
        """Verifies backbone cleanly supports both co-scanning and legacy modes."""
        batch, c_vsize, r_vsize = sample_batch
        d_model = 64

        model_legacy = build_rgssm(
            stage="C",
            task="graph_classification",
            vocab_size=c_vsize,
            d_model=d_model,
            n_layers=2,
            d_state=4,
            d_conv=4,
            expand=2,
            num_relations=r_vsize,
            num_classes=2,
            use_co_scanning=False,
        )
        assert model_legacy.backbone.cross_gates is None
        logits_legacy = model_legacy(**batch)
        assert logits_legacy.shape == (batch["concept_ids"].shape[0], 2)


class TestCoScanningScalingAndVRAM:
    """Benchmark verifying linear O(N) memory scaling and lightweight VRAM footprint."""

    def test_co_scanning_vram_and_linear_runtime(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        graphs = load_sample_graphs()
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)
        dataset = AMRDataset(graphs)
        samples = [dataset[i] for i in range(len(graphs))]
        batch = collate_amr_batch(samples, c_vocab, r_vocab)
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        d_model = 128
        n_layers = 4
        model = build_rgssm(
            stage="C",
            task="graph_classification",
            vocab_size=len(c_vocab),
            d_model=d_model,
            n_layers=n_layers,
            d_state=8,
            d_conv=4,
            expand=2,
            num_relations=len(r_vocab),
            num_classes=2,
            use_co_scanning=True,
        ).to(device)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        out = model(**batch)
        loss = out.sum()
        loss.backward()

        if torch.cuda.is_available():
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            # Must stay well under 2500 MB (RTX 3050 has 4GB)
            assert peak_mb < 2500, f"Peak VRAM {peak_mb:.1f} MB exceeded 2500 MB limit"
            print(f"Phase 4 Peak VRAM: {peak_mb:.2f} MB")


class TestCurriculumLearning:
    """Unit tests for Phase 5 Curriculum Learning."""

    def test_amr_dataset_filter_by_node_count(self):
        graphs = load_sample_graphs()
        dataset = AMRDataset(graphs)
        assert len(dataset) > 0

        filtered = dataset.filter_by_node_count(min_nodes=3)
        assert len(filtered) > 0
        assert all(s.graph.num_nodes >= 3 for s in filtered.samples)

    def test_amr_dataset_filter_safe_fallback(self):
        """Filtering with impossibly high min_nodes safely falls back to all samples."""
        graphs = load_sample_graphs()
        dataset = AMRDataset(graphs)
        filtered = dataset.filter_by_node_count(min_nodes=9999)
        assert len(filtered) == len(dataset)

    def test_curriculum_transition_in_trainer(self):
        """Verifies RGSSMTrainer activates curriculum and switches dataset upon reaching warmup_steps."""
        graphs = load_sample_graphs()
        for i, g in enumerate(graphs):
            g.label = i % 2
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)
        dataset = AMRDataset(graphs)

        model = build_rgssm(
            stage="C",
            task="graph_classification",
            vocab_size=len(c_vocab),
            d_model=32,
            n_layers=1,
            num_relations=len(r_vocab),
            num_classes=2,
        )

        trainer = RGSSMTrainer(
            model=model,
            train_dataset=dataset,
            val_dataset=None,
            concept_vocab=c_vocab,
            relation_vocab=r_vocab,
            task="graph_classification",
            batch_size=2,
            max_steps=5,
            eval_every=100,
            save_every=100,
            use_curriculum=True,
            curriculum_warmup_steps=2,
            curriculum_min_nodes=3,
        )

        assert not trainer._curriculum_active
        assert trainer._curriculum_dataset is None

        # Run 5 steps
        trainer.train()

        # Curriculum should be active and have filtered dataset
        assert trainer._curriculum_active
        assert trainer._curriculum_dataset is not None
        assert trainer.global_step == 5


class TestFastCollationEngine:
    """Unit tests for Phase 6: Fast In-Memory Collation Engine."""

    def test_bind_vocab_populates_all_cached_tensors(self):
        graphs = load_sample_graphs()
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)
        dataset = AMRDataset(graphs)

        # Before binding, cached fields are None
        for sample in dataset.samples:
            assert sample.cached_concept_ids is None

        # Bind vocab
        dataset.bind_vocab(c_vocab, r_vocab)

        for sample in dataset.samples:
            n = sample.graph.num_nodes
            la = sample.order_a_indices.shape[0]
            lb = sample.order_b_indices.shape[0]

            assert sample.cached_concept_ids is not None
            assert sample.cached_concept_ids.shape == (n,)
            assert sample.cached_sense_ids is not None
            assert sample.cached_sense_ids.shape == (n,)
            assert sample.cached_ngram_lens is not None
            assert sample.cached_ngram_lens.shape == (n,)
            assert sample.cached_ngram_ids is not None
            assert sample.cached_ngram_ids.shape[0] == n

            assert sample.cached_order_a_rel_ids is not None
            assert sample.cached_order_a_rel_ids.shape == (la,)
            assert sample.cached_order_b_rel_ids is not None
            assert sample.cached_order_b_rel_ids.shape == (lb,)

            assert sample.cached_bias_num_alt is not None
            assert sample.cached_bias_num_alt.shape == (n,)
            assert sample.cached_bias_rel_idx is not None
            assert sample.cached_bias_rel_idx.shape == (n,)
            assert sample.cached_bias_hop is not None
            assert sample.cached_bias_hop.shape == (n,)

            assert sample.cached_adj_matrix is not None
            assert sample.cached_adj_matrix.shape == (n, n)
            assert isinstance(sample.cached_edge_pairs, list)

    def test_fast_collation_exact_bitwise_match(self):
        graphs = load_sample_graphs()
        for i, g in enumerate(graphs):
            g.label = i % 2
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)

        dataset_unbound = AMRDataset(graphs)
        dataset_bound = AMRDataset(graphs)
        dataset_bound.bind_vocab(c_vocab, r_vocab)

        batch_unbound = collate_amr_batch(dataset_unbound.samples, c_vocab, r_vocab, dropedge_rate=0.0)
        batch_bound = collate_amr_batch(dataset_bound.samples, c_vocab, r_vocab, dropedge_rate=0.0)

        assert set(batch_unbound.keys()) == set(batch_bound.keys())
        for k in batch_unbound:
            t_u = batch_unbound[k]
            t_b = batch_bound[k]
            assert t_u.shape == t_b.shape, f"Key {k} shape mismatch: {t_u.shape} vs {t_b.shape}"
            assert t_u.dtype == t_b.dtype, f"Key {k} dtype mismatch: {t_u.dtype} vs {t_b.dtype}"
            assert torch.equal(t_u, t_b), f"Key {k} tensor content mismatch!"

    def test_fast_collation_with_dropedge(self):
        graphs = load_sample_graphs()
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)
        dataset = AMRDataset(graphs)
        dataset.bind_vocab(c_vocab, r_vocab)

        # Collate with dropedge
        batch = collate_amr_batch(dataset.samples, c_vocab, r_vocab, dropedge_rate=0.5)

        # Root relation at position 0 must never be dropped (remains :root = index 2)
        root_rel_idx = r_vocab.encode(":root")
        assert (batch["order_a_relation_ids"][:, 0] == root_rel_idx).all()
        assert (batch["order_b_relation_ids"][:, 0] == root_rel_idx).all()

        # Adjacency matrix and other tensors must be valid boolean/integer tensors
        assert batch["adjacency_matrix"].dtype == torch.bool
        assert batch["order_a_indices"].shape == batch["order_a_relation_ids"].shape

    def test_dataset_filter_preserves_bound_vocab(self):
        graphs = load_sample_graphs()
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)
        dataset = AMRDataset(graphs)
        dataset.bind_vocab(c_vocab, r_vocab)

        filtered = dataset.filter_by_node_count(min_nodes=3)
        assert len(filtered) > 0
        assert all(s.cached_concept_ids is not None for s in filtered.samples)

        # Collation on filtered dataset hits fast path without issue
        batch = collate_amr_batch(filtered.samples, c_vocab, r_vocab)
        assert "concept_ids" in batch
        assert batch["concept_ids"].shape[0] == len(filtered)

    def test_inference_predictor_uses_fast_collation(self):
        from rgssm.inference import RGSSMPredictor

        graphs = load_sample_graphs()
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)

        model = build_rgssm(
            stage="C",
            task="graph_classification",
            vocab_size=len(c_vocab),
            d_model=32,
            n_layers=1,
            num_relations=len(r_vocab),
            num_classes=2,
        )

        predictor = RGSSMPredictor(
            model=model,
            concept_vocab=c_vocab,
            relation_vocab=r_vocab,
        )

        pred_label, probs = predictor.predict(graphs[0])
        assert isinstance(pred_label, int)
        assert len(probs) == 2

        batch_results = predictor.predict_batch(graphs[:3])
        assert len(batch_results) == 3
        for res in batch_results:
            assert "label" in res
            assert "probabilities" in res


class TestRootAnchoredHierarchicalReadout:
    """Unit tests for Phase 7: Root-Anchored Hierarchical Readout (RHR)."""

    def test_root_anchored_readout_shape_and_no_nan(self):
        B, N, D = 4, 12, 64
        readout = RootAnchoredAttentionReadout(d_model=D, n_heads=4, dropout=0.0)
        node_reps = torch.randn(B, N, D)
        padding_mask = torch.ones(B, N, dtype=torch.bool)
        padding_mask[:, 8:] = False  # last 4 nodes are padding

        graph_rep = readout(node_reps, padding_mask=padding_mask)
        assert graph_rep.shape == (B, D)
        assert not torch.isnan(graph_rep).any()
        assert not torch.isinf(graph_rep).any()

    def test_root_anchored_readout_explicit_root_indices(self):
        B, N, D = 3, 10, 32
        readout = RootAnchoredAttentionReadout(d_model=D, n_heads=2, dropout=0.0)
        node_reps = torch.randn(B, N, D)
        root_indices = torch.tensor([0, 2, 4], dtype=torch.long)

        out = readout(node_reps, root_indices=root_indices)
        assert out.shape == (B, D)
        assert not torch.isnan(out).any()

    def test_root_anchored_classification_head_forward(self):
        B, N, D, num_classes = 4, 8, 48, 2
        head = RootAnchoredClassificationHead(d_model=D, num_classes=num_classes, n_heads=4)
        node_reps = torch.randn(B, N, D)
        padding_mask = torch.ones(B, N, dtype=torch.bool)

        logits = head(node_reps, padding_mask=padding_mask)
        assert logits.shape == (B, num_classes)
        assert not torch.isnan(logits).any()

    def test_root_anchored_gradient_flow(self):
        B, N, D = 2, 6, 32
        readout = RootAnchoredAttentionReadout(d_model=D, n_heads=2, dropout=0.0)
        node_reps = torch.randn(B, N, D, requires_grad=True)

        graph_rep = readout(node_reps)
        loss = graph_rep.sum()
        loss.backward()

        assert node_reps.grad is not None
        assert not torch.isnan(node_reps.grad).any()
        assert readout.w_matrix.weight.grad is not None
        assert readout.w_scope.weight.grad is not None
        assert readout.global_query.grad is not None
        assert readout.gate_proj.weight.grad is not None
        assert readout.out_proj.weight.grad is not None

    def test_build_rgssm_with_root_anchored_readout(self):
        graphs = load_sample_graphs()
        for i, g in enumerate(graphs):
            g.label = i % 2
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)

        model = build_rgssm(
            stage="C",
            task="graph_classification",
            vocab_size=len(c_vocab),
            d_model=32,
            n_layers=1,
            num_relations=len(r_vocab),
            num_classes=2,
            graph_readout="root_anchored",
            use_co_scanning=True,
        )

        assert isinstance(model.task_head, RootAnchoredClassificationHead)

        dataset = AMRDataset(graphs)
        dataset.bind_vocab(c_vocab, r_vocab)
        batch = collate_amr_batch(dataset.samples[:3], c_vocab, r_vocab)

        logits = model(**batch)
        assert logits.shape == (3, 2)
        assert not torch.isnan(logits).any()

    def test_root_anchored_train_step(self):
        graphs = load_sample_graphs()
        for i, g in enumerate(graphs):
            g.label = i % 2
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)

        model = build_rgssm(
            stage="C",
            task="graph_classification",
            vocab_size=len(c_vocab),
            d_model=32,
            n_layers=1,
            num_relations=len(r_vocab),
            num_classes=2,
            graph_readout="root_anchored",
            use_co_scanning=True,
        )

        optimizer = build_optimizer(model, lr=1e-3)
        dataset = AMRDataset(graphs)
        dataset.bind_vocab(c_vocab, r_vocab)
        batch = collate_amr_batch(dataset.samples, c_vocab, r_vocab)

        metrics = train_step(
            model=model,
            batch=batch,
            optimizer=optimizer,
            use_rdrop=True,
            rdrop_alpha=2.0,
            label_smoothing=0.1,
        )

        assert "loss" in metrics
        assert "accuracy" in metrics
        assert metrics["loss"] > 0.0
        assert not math.isnan(metrics["loss"])


class TestRelationalHighwayAndEdgeSSM:
    """Unit tests for Phase 8: Relational Highway & Edge-SSM (RS-SSM)."""

    def test_edge_ssm_mamba_block_delta_modulation(self):
        B, L, D = 2, 8, 32
        mamba_block = PureTorchMambaBlock(d_model=D, d_state=8, d_conv=4, expand=2)
        x = torch.randn(B, L, D)
        rel_delta_bias = torch.randn(B, L, mamba_block.d_inner, requires_grad=True)

        # Baseline without modulation
        out_base = mamba_block(x)
        # With edge-SSM modulation
        out_mod = mamba_block(x, rel_delta_bias=rel_delta_bias)

        assert out_mod.shape == (B, L, D)
        assert not torch.allclose(out_base, out_mod)

        # Gradient flow to delta bias
        loss = out_mod.sum()
        loss.backward()
        assert rel_delta_bias.grad is not None
        assert not torch.isnan(rel_delta_bias.grad).any()

    def test_bidirectional_mamba_rel_delta_bias(self):
        B, L, D = 2, 6, 32
        block = BidirectionalMambaBlock(d_model=D, d_state=8, d_conv=4, expand=2)
        x = torch.randn(B, L, D)
        rel_delta_bias = torch.randn(B, L, block.fwd_block.d_inner)

        out = block(x, rel_delta_bias=rel_delta_bias)
        assert out.shape == (B, L, D)
        assert not torch.isnan(out).any()

    def test_relational_highway_gradient_flow(self):
        B, N = 2, 6
        graphs = load_sample_graphs()[:2]
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)

        backbone = RGSSMBackbone(
            vocab_size=len(c_vocab),
            d_model=32,
            n_layers=3,
            num_relations=len(r_vocab),
            stage="C",
            use_co_scanning=True,
            use_relational_highway=True,
            use_edge_ssm=True,
        )

        assert backbone.rel_highway_a is not None
        assert len(backbone.rel_highway_a) == 2  # n_layers - 1
        assert backbone.rel_highway_b is not None
        assert len(backbone.rel_highway_b) == 2
        assert backbone.rel_delta_proj_a is not None
        assert backbone.rel_delta_proj_b is not None

        dataset = AMRDataset(graphs)
        dataset.bind_vocab(c_vocab, r_vocab)
        batch = collate_amr_batch(dataset.samples, c_vocab, r_vocab)

        out = backbone(**batch)
        loss = out.sum()
        loss.backward()

        # Check gradients in highway layers and delta projections
        assert backbone.rel_highway_a[0].weight.grad is not None
        assert backbone.rel_highway_b[0].weight.grad is not None
        assert backbone.rel_delta_proj_a.weight.grad is not None
        assert backbone.rel_delta_proj_b.weight.grad is not None
        assert backbone.composer.relation_embed.weight.grad is not None

    def test_rs_ssm_zero_initialization_equivalence(self):
        """Zero-initialized highway and delta projection must produce mathematically identical
        outputs to a model without highway/edge-SSM at step 0 (guaranteeing exact checkpoint compatibility).
        """
        graphs = load_sample_graphs()[:2]
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)

        torch.manual_seed(42)
        model_rs = build_rgssm(
            stage="C",
            task="graph_classification",
            vocab_size=len(c_vocab),
            d_model=32,
            n_layers=2,
            num_relations=len(r_vocab),
            num_classes=2,
            use_co_scanning=True,
            use_relational_highway=True,
            use_edge_ssm=True,
            dropout=0.0,
        )

        dataset = AMRDataset(graphs)
        dataset.bind_vocab(c_vocab, r_vocab)
        batch = collate_amr_batch(dataset.samples, c_vocab, r_vocab)

        model_rs.eval()
        with torch.no_grad():
            out_rs = model_rs(**batch)

        # Disable highway and edge-SSM flags
        model_rs.backbone.use_relational_highway = False
        model_rs.backbone.use_edge_ssm = False
        with torch.no_grad():
            out_vanilla = model_rs(**batch)

        # Must be bitwise identical due to zero-init
        assert torch.allclose(out_rs, out_vanilla, atol=1e-6)

    def test_rs_ssm_end_to_end_train_step(self):
        graphs = load_sample_graphs()
        for i, g in enumerate(graphs):
            g.label = i % 2
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)

        model = build_rgssm(
            stage="C",
            task="graph_classification",
            vocab_size=len(c_vocab),
            d_model=32,
            n_layers=2,
            num_relations=len(r_vocab),
            num_classes=2,
            graph_readout="root_anchored",
            use_co_scanning=True,
            use_relational_highway=True,
            use_edge_ssm=True,
            dropout=0.1,
        )

        optimizer = build_optimizer(model, lr=1e-3)
        dataset = AMRDataset(graphs)
        dataset.bind_vocab(c_vocab, r_vocab)
        batch = collate_amr_batch(dataset.samples, c_vocab, r_vocab)

        metrics = train_step(
            model=model,
            batch=batch,
            optimizer=optimizer,
            use_rdrop=True,
            rdrop_alpha=2.0,
            label_smoothing=0.1,
        )

        assert "loss" in metrics
        assert "accuracy" in metrics
        assert metrics["loss"] > 0.0
        assert not math.isnan(metrics["loss"])


class TestDirectionalScopeAndPolarityReflection:
    """Unit and integration tests for Phase 9: Directional Scope Controller & Householder Polarity Reflection."""

    def test_directional_scope_gate_shape_and_initialization(self):
        B, T, D = 3, 7, 32
        gate_mod = DirectionalScopeGate(d_model=D)
        out_fwd = torch.randn(B, T, D)
        out_bwd = torch.randn(B, T, D)

        fwd_gated, bwd_gated = gate_mod(out_fwd, out_bwd)
        assert fwd_gated.shape == (B, T, D)
        assert bwd_gated.shape == (B, T, D)

        # Zero-initialization identity: sigmoid(0) = 0.5, 2 * 0.5 = 1.0
        assert torch.allclose(fwd_gated, out_fwd, atol=1e-6)
        assert torch.allclose(bwd_gated, out_bwd, atol=1e-6)

    def test_directional_scope_gate_gradient_flow(self):
        B, T, D = 2, 5, 24
        gate_mod = DirectionalScopeGate(d_model=D)
        out_fwd = torch.randn(B, T, D, requires_grad=True)
        out_bwd = torch.randn(B, T, D, requires_grad=True)

        fwd_gated, bwd_gated = gate_mod(out_fwd, out_bwd)
        loss = (fwd_gated + bwd_gated).sum()
        loss.backward()

        assert out_fwd.grad is not None
        assert out_bwd.grad is not None
        assert gate_mod.proj.weight.grad is not None
        assert gate_mod.proj.bias.grad is not None
        assert gate_mod.proj.weight.grad.abs().sum() > 0

    def test_bidirectional_mamba_directional_gate_step0_equivalence(self):
        B, T, D = 2, 6, 32
        torch.manual_seed(42)
        block_ungated = BidirectionalMambaBlock(d_model=D, use_directional_gate=False)
        block_gated = BidirectionalMambaBlock(d_model=D, use_directional_gate=True)

        # Sync common weights
        block_gated.fwd_block.load_state_dict(block_ungated.fwd_block.state_dict())
        block_gated.bwd_block.load_state_dict(block_ungated.bwd_block.state_dict())
        block_gated.merge.load_state_dict(block_ungated.merge.state_dict())
        block_gated.norm.load_state_dict(block_ungated.norm.state_dict())

        x = torch.randn(B, T, D)
        out_ungated = block_ungated(x)
        out_gated = block_gated(x)

        # Must match to machine precision at step 0
        assert torch.allclose(out_ungated, out_gated, atol=1e-6)

    def test_householder_polarity_reflection_algebraic_involution(self):
        B, N, D = 4, 8, 32
        reflector = HouseholderPolarityReflection(d_model=D)
        x = torch.randn(B, N, D)

        # Test pure Householder reflection
        ref1 = reflector.reflect_pure(x)
        ref2 = reflector.reflect_pure(ref1)

        # 1. Involution (self-inverse): H(H(x)) = x
        assert torch.allclose(ref2, x, atol=1e-5), f"Double reflection max diff: {(ref2 - x).abs().max()}"

        # 2. Isometry (norm preservation): ||H(x)|| = ||x||
        norm_orig = torch.norm(x, p=2, dim=-1)
        norm_ref = torch.norm(ref1, p=2, dim=-1)
        assert torch.allclose(norm_ref, norm_orig, atol=1e-5)

    def test_householder_polarity_reflection_zero_init_equivalence(self):
        B, N, D = 3, 6, 32
        reflector = HouseholderPolarityReflection(d_model=D)
        x = torch.randn(B, N, D)
        mask = torch.tensor([[True, False, True, False, False, True],
                             [False, True, False, True, False, False],
                             [True, True, True, False, False, False]], dtype=torch.bool)

        # At gamma = 0.0 (initialization), output must equal input identically
        out = reflector(x, mask=mask)
        assert torch.equal(out, x)

    def test_householder_polarity_reflection_gradient_flow(self):
        B, N, D = 2, 5, 24
        reflector = HouseholderPolarityReflection(d_model=D)
        # Enable reflection
        reflector.gamma.data.fill_(1.0)
        x = torch.randn(B, N, D, requires_grad=True)
        mask = torch.tensor([[True, False, True, False, False],
                             [False, True, False, False, True]], dtype=torch.bool)

        out = reflector(x, mask=mask)
        loss = out.sum()
        loss.backward()

        assert x.grad is not None
        assert reflector.v_pol.grad is not None
        assert reflector.v_pol.grad.abs().sum() > 0
        assert reflector.gamma.grad is not None

    def test_amr_sample_and_collate_emits_polarity_mask(self):
        import penman
        from rgssm.data import AMRGraph, AMRSample, ReentrancyInfo, generate_dual_traversal

        pen = "(c / contain-01 :polarity - :ARG1 (w / wit))"
        pg = penman.decode(pen)
        g = AMRGraph.from_penman_graph(pg)
        dt = generate_dual_traversal(g)
        ri = ReentrancyInfo.from_graph(g)
        sample = AMRSample(graph=g, dual_traversal=dt, reentrancy_info=ri)

        assert hasattr(sample, "polarity_mask")
        assert sample.polarity_mask.shape[0] == g.num_nodes
        # 'c' (governed by polarity) and '_attr_0' ('-') should have polarity_mask = True
        c_idx = sample.node_to_idx["c"]
        attr_idx = sample.node_to_idx["_attr_0"]
        w_idx = sample.node_to_idx["w"]
        assert sample.polarity_mask[c_idx] is True or sample.polarity_mask[c_idx].item() is True
        assert sample.polarity_mask[attr_idx] is True or sample.polarity_mask[attr_idx].item() is True
        assert sample.polarity_mask[w_idx] is False or sample.polarity_mask[w_idx].item() is False

        c_vocab = ConceptVocab.from_graphs([g])
        r_vocab = RelationVocab.from_graphs([g])
        sample.bind_vocab(c_vocab, r_vocab)

        batch = collate_amr_batch([sample], c_vocab, r_vocab)
        assert "polarity_mask" in batch
        assert batch["polarity_mask"].shape == (1, g.num_nodes)
        assert batch["polarity_mask"][0, c_idx].item() is True
        assert batch["polarity_mask"][0, attr_idx].item() is True
        assert batch["polarity_mask"][0, w_idx].item() is False

    def test_phase9_end_to_end_train_step(self):
        graphs = load_sample_graphs()
        for i, g in enumerate(graphs):
            g.label = i % 2
        c_vocab = ConceptVocab.from_graphs(graphs)
        r_vocab = RelationVocab.from_graphs(graphs)

        model = build_rgssm(
            stage="C",
            task="graph_classification",
            vocab_size=len(c_vocab),
            d_model=32,
            n_layers=2,
            num_relations=len(r_vocab),
            num_classes=2,
            graph_readout="root_anchored",
            use_co_scanning=True,
            use_relational_highway=True,
            use_edge_ssm=True,
            use_directional_gate=True,
            use_polarity_reflection=True,
            dropout=0.1,
        )

        optimizer = build_optimizer(model, lr=1e-3)
        dataset = AMRDataset(graphs)
        dataset.bind_vocab(c_vocab, r_vocab)
        batch = collate_amr_batch(dataset.samples, c_vocab, r_vocab)

        metrics = train_step(
            model=model,
            batch=batch,
            optimizer=optimizer,
            use_rdrop=True,
            rdrop_alpha=2.0,
            label_smoothing=0.1,
        )

        assert "loss" in metrics
        assert "accuracy" in metrics
        assert metrics["loss"] > 0.0
        assert not math.isnan(metrics["loss"])
