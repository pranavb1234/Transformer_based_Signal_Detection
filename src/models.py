"""Temporal-transformer model definitions for raw voltage windows."""

from __future__ import annotations

import torch
from torch import nn


class PlainTemporalTransformer(nn.Module):
    """Single-scale P=64 waveform-patch classifier used as the baseline.

    Input is `[batch, 1280]`. Non-overlapping 64-sample patches produce 20
    tokens, a learned CLS token produces 21 tokens, and the classification head
    maps the final CLS representation to raw logits for nine classes.
    """

    def __init__(
        self,
        window_samples: int = 1280,
        patch_size: int = 64,
        embedding_dimension: int = 64,
        blocks: int = 3,
        attention_heads: int = 4,
        ffn_dimension: int = 128,
        dropout: float = 0.1,
        num_classes: int = 9,
    ) -> None:
        super().__init__()
        if window_samples % patch_size != 0:
            raise ValueError("window_samples must be divisible by patch_size.")
        self.window_samples = window_samples
        self.patch_size = patch_size
        self.num_patches = window_samples // patch_size
        self.patch_projection = nn.Linear(patch_size, embedding_dimension)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dimension))
        self.position_embedding = nn.Parameter(torch.zeros(1, self.num_patches + 1, embedding_dimension))
        self.dropout = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dimension,
            nhead=attention_heads,
            dim_feedforward=ffn_dimension,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=blocks)
        self.final_norm = nn.LayerNorm(embedding_dimension)
        self.classifier = nn.Linear(embedding_dimension, num_classes)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        """Return logits `[batch, classes]`; softmax belongs only at inference."""

        if waveforms.ndim != 2 or waveforms.shape[1] != self.window_samples:
            raise ValueError(f"Expected [batch, {self.window_samples}], got {tuple(waveforms.shape)}.")
        patches = waveforms.unfold(dimension=1, size=self.patch_size, step=self.patch_size)
        tokens = self.patch_projection(patches)
        cls = self.cls_token.expand(waveforms.shape[0], -1, -1)
        tokens = torch.cat((cls, tokens), dim=1)
        tokens = self.dropout(tokens + self.position_embedding)
        encoded = self.encoder(tokens)
        return self.classifier(self.final_norm(encoded[:, 0]))
