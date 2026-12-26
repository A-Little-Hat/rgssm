"""Relation-aware baselines: R-GCN (basis-decomposed) + Relation-aware Graph Transformer.
Same NodeEmbedding + DenoisingHead as every other model; only the encoder differs.

relation id convention in `relation_matrix` (B,N,N):
  0            = no edge
  1 .. R       = forward role  (role_id + 1)
  R+1 .. 2R    = inverse role  (role_id + 1 + R)
  2R+1         = self loop
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from rgssm.models import NodeEmbedding, DenoisingHead, GraphClassificationHead


class RGCNLayer(nn.Module):
    """Basis-decomposed R-GCN (Schlichtkrull et al. 2018): W_r = sum_b a_rb V_b."""
    def __init__(self, d: int, num_types: int, bases: int = 8, dropout: float = 0.1):
        super().__init__()
        self.basis = nn.Parameter(torch.empty(bases, d, d)); nn.init.xavier_uniform_(self.basis)
        self.coef = nn.Parameter(torch.empty(num_types, bases)); nn.init.xavier_uniform_(self.coef)
        self.bias = nn.Parameter(torch.zeros(d))
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, relation_matrix, padding_mask=None):
        valid = relation_matrix > 0
        if padding_mask is not None:
            valid = valid & padding_mask.unsqueeze(1) & padding_mask.unsqueeze(2)
        idx = (relation_matrix - 1).clamp(min=0)
        A = self.coef[idx] * valid.unsqueeze(-1).to(x.dtype)          # (P,I,J,K)
        deg = valid.sum(-1, keepdim=True).clamp(min=1).to(x.dtype)    # (P,I,1)
        A = A / deg.unsqueeze(-1)
        Y = torch.einsum("pjd,kde->kpje", x, self.basis)              # (K,P,J,D)
        out = torch.einsum("pijk,kpjd->pid", A, Y) + self.bias
        out = self.drop(self.norm(F.relu(out)))
        if padding_mask is not None:
            out = out * padding_mask.unsqueeze(-1).to(out.dtype)
        return out


class RGCNBackbone(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, num_relations,
                 max_nodes=512, bases=8, dropout=0.2):
        super().__init__()
        self.embedding = NodeEmbedding(vocab_size, d_model, max_nodes)
        T = 2 * num_relations + 1
        self.layers = nn.ModuleList([RGCNLayer(d_model, T, bases, dropout) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, concept_ids, relation_matrix=None, padding_mask=None, **kw):
        x = self.embedding(concept_ids)
        if relation_matrix is None:
            relation_matrix = torch.zeros(*concept_ids.shape, *concept_ids.shape[1:],
                                          dtype=torch.long, device=x.device)
        for layer in self.layers:
            x = x + layer(x, relation_matrix, padding_mask)
        return self.final_norm(x)


class RelGTAttention(nn.Module):
    """Multi-head attention with a PER-RELATION additive bias (vs repo's binary bias)."""
    def __init__(self, d_model, n_heads, num_relations, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dh = n_heads, d_model // n_heads
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)
        self.rel_bias = nn.Embedding(2 * num_relations + 2, n_heads, padding_idx=0)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, relation_matrix, padding_mask=None):
        B, N, D = x.shape
        q = self.q(x).view(B, N, self.h, self.dh).transpose(1, 2)
        k = self.k(x).view(B, N, self.h, self.dh).transpose(1, 2)
        v = self.v(x).view(B, N, self.h, self.dh).transpose(1, 2)
        s = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.dh)
        if relation_matrix is not None:
            s = s + self.rel_bias(relation_matrix).permute(0, 3, 1, 2)
        if padding_mask is not None:
            s = s.masked_fill(~padding_mask.unsqueeze(1).unsqueeze(2), -1e9)
        a = torch.nan_to_num(F.softmax(s, dim=-1), nan=0.0)
        c = torch.matmul(self.drop(a), v).transpose(1, 2).contiguous().view(B, N, D)
        return self.o(c)


class RelGTLayer(nn.Module):
    def __init__(self, d_model, n_heads, num_relations, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = RelGTAttention(d_model, n_heads, num_relations, dropout)
        self.d1 = nn.Dropout(dropout)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_ff, d_model), nn.Dropout(dropout))

    def forward(self, x, relation_matrix, padding_mask=None):
        x = x + self.d1(self.attn(self.n1(x), relation_matrix, padding_mask))
        x = x + self.ffn(self.n2(x))
        if padding_mask is not None:
            x = x * padding_mask.unsqueeze(-1).to(x.dtype)
        return x


class RelGTBackbone(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, num_relations,
                 max_nodes=512, n_heads=4, dropout=0.2):
        super().__init__()
        self.embedding = NodeEmbedding(vocab_size, d_model, max_nodes)
        self.layers = nn.ModuleList([RelGTLayer(d_model, n_heads, num_relations,
                                                dropout=dropout) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, concept_ids, relation_matrix=None, padding_mask=None, **kw):
        x = self.embedding(concept_ids)
        for layer in self.layers:
            x = layer(x, relation_matrix, padding_mask)
        return self.final_norm(x)


class RelBaseline(nn.Module):
    def __init__(self, backbone, head):
        super().__init__(); self.backbone, self.task_head = backbone, head

    def forward(self, **kw):
        return self.task_head(self.backbone(**kw))


def build_rel_baseline(name, vocab_size, num_relations, d_model, n_layers,
                       task="denoising", num_classes=2, n_heads=4, bases=8,
                       dropout=0.2, max_nodes=512):
    if name == "rgcn":
        bb = RGCNBackbone(vocab_size, d_model, n_layers, num_relations, max_nodes, bases, dropout)
    elif name == "relgt":
        bb = RelGTBackbone(vocab_size, d_model, n_layers, num_relations, max_nodes, n_heads, dropout)
    else:
        raise ValueError(name)
    head = (DenoisingHead(d_model, vocab_size, dropout) if task == "denoising"
            else GraphClassificationHead(d_model, num_classes, dropout))
    return RelBaseline(bb, head)


def build_relation_matrix(samples, relation_vocab, n_nodes: int):
    """(B,N,N) long: 0 no-edge, 1..R fwd, R+1..2R inv, 2R+1 self."""
    R = len(relation_vocab)
    rel = torch.zeros(len(samples), n_nodes, n_nodes, dtype=torch.long)
    for b, s in enumerate(samples):
        v2i = s.node_to_idx
        for u, node in s.graph.nodes.items():
            i = v2i.get(u)
            if i is None or i >= n_nodes: continue
            for c, role in node.children:
                j = v2i.get(c)
                if j is None or j >= n_nodes: continue
                r = relation_vocab.encode(role)
                rel[b, i, j] = 1 + r
                rel[b, j, i] = 1 + R + r
        for i in range(min(s.graph.num_nodes, n_nodes)):
            rel[b, i, i] = 2 * R + 1
    return rel