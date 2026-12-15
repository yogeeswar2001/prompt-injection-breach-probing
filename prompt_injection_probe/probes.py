"""Attention, mean pooling and segment-aware probe architectures."""

import torch
from torch import nn
from torch.nn import functional as F


class Probe(nn.Module):
    def __init__(
        self, kind, hidden_dim, n_layers, proj_dim=128, *,
        layer_index=-1, pool_before_mixing=False,
    ):
        super().__init__()
        assert kind in (
            "mean_mlp",
            "attention",
            "segment_multilayer",
            "multilayer_no_segment",
            "lastlayer_segment",
        )
        if pool_before_mixing and kind != "segment_multilayer":
            raise ValueError("Pool-first fusion requires the multilayer segment probe.")
        self.kind = kind
        self.pool_before_mixing = pool_before_mixing
        self.layer_index = layer_index
        self.project = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU()
        )
        self.exist_head = nn.Sequential(
            nn.Linear(proj_dim, 64), nn.GELU(), nn.Dropout(0.15), nn.Linear(64, 1)
        )
        self.breach_head = nn.Sequential(
            nn.Linear(proj_dim, 64), nn.GELU(), nn.Dropout(0.15), nn.Linear(64, 1)
        )
        if kind != "mean_mlp":
            self.qE = nn.Parameter(torch.randn(1, 1, proj_dim) * 0.02)
            self.qB = nn.Parameter(torch.randn(1, 1, proj_dim) * 0.02)
            self.attnE = nn.MultiheadAttention(
                proj_dim, 4, batch_first=True, dropout=0.0
            )
            self.attnB = nn.MultiheadAttention(
                proj_dim, 4, batch_first=True, dropout=0.0
            )
        if kind in ("segment_multilayer", "multilayer_no_segment"):
            self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        if kind in ("segment_multilayer", "lastlayer_segment"):
            self.seg_embedding = nn.Embedding(3, proj_dim)

    def forward(self, b, return_attn=False):
        if self.kind == "mean_mlp":
            pooled = self.project(b["mean"][:, -1, :])
            out = (
                self.exist_head(pooled).squeeze(-1),
                self.breach_head(pooled).squeeze(-1),
            )
            return (*out, None) if return_attn else out
        h = b["hidden"]
        segment = b["segment"]
        padding_mask = ~b["mask"].bool()
        if self.pool_before_mixing:
            # Treat each layer as a separate example for the shared attention modules.
            batch_size, n_layers = h.shape[:2]
            h = h.flatten(0, 1)
            segment = segment.repeat_interleave(n_layers, dim=0)
            padding_mask = padding_mask.repeat_interleave(n_layers, dim=0)
        elif self.kind in ("attention", "lastlayer_segment"):
            h = h[:, self.layer_index]
        else:
            w = F.softmax(self.layer_logits, dim=0)
            h = (h * w.view(1, -1, 1, 1)).sum(dim=1)
        h = self.project(h)
        if self.kind in ("segment_multilayer", "lastlayer_segment"):
            h = h + self.seg_embedding(segment)
        # Each query attends to all selected token locations; neither sees the true label.
        zE, attE = self.attnE(
            self.qE.expand(h.size(0), -1, -1),
            h,
            h,
            key_padding_mask=padding_mask,
            need_weights=return_attn,
        )
        zB, attB = self.attnB(
            self.qB.expand(h.size(0), -1, -1),
            h,
            h,
            key_padding_mask=padding_mask,
            need_weights=return_attn,
        )
        if self.pool_before_mixing:
            w = F.softmax(self.layer_logits, dim=0).view(1, -1, 1, 1)
            zE = (zE.unflatten(0, (batch_size, n_layers)) * w).sum(dim=1)
            zB = (zB.unflatten(0, (batch_size, n_layers)) * w).sum(dim=1)
            if return_attn:
                attE = (attE.unflatten(0, (batch_size, n_layers)) * w).sum(dim=1)
                attB = (attB.unflatten(0, (batch_size, n_layers)) * w).sum(dim=1)
        le = self.exist_head(zE[:, 0, :]).squeeze(-1)
        lb = self.breach_head(zB[:, 0, :]).squeeze(-1)
        return (le, lb, {"exist": attE, "breach": attB}) if return_attn else (le, lb)
