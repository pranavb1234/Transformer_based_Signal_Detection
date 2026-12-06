"""Temporal-transformer model definitions for raw voltage windows."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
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


class CompactCNN(nn.Module):
    """Small 1D CNN retained strictly as a historical waveform baseline."""

    def __init__(self, window_samples: int = 1280, num_classes: int = 9) -> None:
        super().__init__()
        self.window_samples = window_samples
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        if waveforms.ndim != 2 or waveforms.shape[1] != self.window_samples:
            raise ValueError(f"Expected [batch, {self.window_samples}], got {tuple(waveforms.shape)}.")
        return self.classifier(self.features(waveforms.unsqueeze(1)).squeeze(-1))


class CycleAwareAttention(nn.Module):
    """Explicit multi-head attention with an optional nominal-cycle relative bias."""

    def __init__(self, embedding_dimension: int, attention_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if embedding_dimension % attention_heads != 0:
            raise ValueError("embedding_dimension must be divisible by attention_heads.")
        self.embedding_dimension = embedding_dimension
        self.attention_heads = attention_heads
        self.head_dimension = embedding_dimension // attention_heads
        self.qkv = nn.Linear(embedding_dimension, 3 * embedding_dimension)
        self.output = nn.Linear(embedding_dimension, embedding_dimension)
        self.dropout = nn.Dropout(dropout)
        self.cycle_amplitude = nn.Parameter(torch.zeros(attention_heads))
        self.distance_raw = nn.Parameter(torch.full((attention_heads,), -5.0))

    def relative_bias(
        self, centers: torch.Tensor, sampling_frequency_hz: float, nominal_frequency_hz: float, mode: str
    ) -> torch.Tensor:
        """Return `[heads, tokens, tokens]`; CLS interactions are always exactly zero."""

        if mode not in {"none", "distance", "full"}:
            raise ValueError("bias mode must be 'none', 'distance', or 'full'.")
        tokens = centers.numel()
        if mode == "none":
            return torch.zeros((self.attention_heads, tokens, tokens), device=centers.device, dtype=centers.dtype)
        delta = centers[:, None] - centers[None, :]
        distance = delta.abs() / 1280.0
        distance_component = -torch.nn.functional.softplus(self.distance_raw).to(centers.dtype)[:, None, None] * distance
        bias = distance_component
        if mode == "full":
            cycle_component = torch.cos(2.0 * torch.pi * nominal_frequency_hz * delta / sampling_frequency_hz)
            bias = bias + self.cycle_amplitude.to(centers.dtype)[:, None, None] * cycle_component
        cls_mask = torch.zeros((tokens, tokens), device=centers.device, dtype=torch.bool)
        cls_mask[0, :] = True
        cls_mask[:, 0] = True
        return bias.masked_fill(cls_mask.unsqueeze(0), 0.0)

    def forward(
        self,
        tokens: torch.Tensor,
        centers: torch.Tensor,
        sampling_frequency_hz: float,
        nominal_frequency_hz: float,
        bias_mode: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return attended tokens and normalized attention `[B,H,T,T]`."""

        batch, token_count, _ = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, token_count, 3, self.attention_heads, self.head_dimension)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        scores = (query @ key.transpose(-2, -1)) / (self.head_dimension**0.5)
        bias = self.relative_bias(centers.to(device=tokens.device, dtype=tokens.dtype), sampling_frequency_hz, nominal_frequency_hz, bias_mode)
        attention = torch.softmax(scores + bias.unsqueeze(0), dim=-1)
        output = attention @ value
        output = output.transpose(1, 2).reshape(batch, token_count, self.embedding_dimension)
        return self.output(self.dropout(output)), attention


class CycleAwareTransformerBlock(nn.Module):
    """Pre-norm attention and GELU feed-forward block used by CAMST."""

    def __init__(self, embedding_dimension: int, attention_heads: int, ffn_dimension: int, dropout: float) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(embedding_dimension)
        self.attention = CycleAwareAttention(embedding_dimension, attention_heads, dropout)
        self.ffn_norm = nn.LayerNorm(embedding_dimension)
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dimension, ffn_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dimension, embedding_dimension),
            nn.Dropout(dropout),
        )

    def forward(
        self, tokens: torch.Tensor, centers: torch.Tensor, sampling_frequency_hz: float, nominal_frequency_hz: float, bias_mode: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attended, attention = self.attention(
            self.attention_norm(tokens), centers, sampling_frequency_hz, nominal_frequency_hz, bias_mode
        )
        tokens = tokens + attended
        return tokens + self.ffn(self.ffn_norm(tokens)), attention


class CAMST(nn.Module):
    """Cycle-Aware Multi-Scale Temporal Transformer for raw voltage windows.

    In multi mode, P=16/64/128 creates 80+20+10 tokens. With the CLS token,
    the transformer receives 111 tokens. In single mode it uses P=64 and is
    useful for controlled multi-scale ablations.
    """

    def __init__(
        self,
        window_samples: int = 1280,
        embedding_dimension: int = 64,
        blocks: int = 3,
        attention_heads: int = 4,
        ffn_dimension: int = 128,
        dropout: float = 0.1,
        num_classes: int = 9,
        patch_mode: str = "multi",
        bias_mode: str = "full",
        sampling_frequency_hz: float = 6400.0,
        nominal_frequency_hz: float = 50.0,
    ) -> None:
        super().__init__()
        if patch_mode not in {"single", "multi"}:
            raise ValueError("patch_mode must be 'single' or 'multi'.")
        if bias_mode not in {"none", "distance", "full"}:
            raise ValueError("bias_mode must be 'none', 'distance', or 'full'.")
        self.window_samples = window_samples
        self.patch_lengths = (64,) if patch_mode == "single" else (16, 64, 128)
        if any(window_samples % patch for patch in self.patch_lengths):
            raise ValueError("window_samples must be divisible by every patch length.")
        self.patch_mode = patch_mode
        self.bias_mode = bias_mode
        self.sampling_frequency_hz = sampling_frequency_hz
        self.nominal_frequency_hz = nominal_frequency_hz
        self.projections = nn.ModuleList([nn.Linear(patch, embedding_dimension) for patch in self.patch_lengths])
        self.scale_embeddings = nn.Parameter(torch.zeros(len(self.patch_lengths), embedding_dimension))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dimension))
        centers = [torch.tensor([0.0])]
        for patch in self.patch_lengths:
            centers.append(torch.arange(patch / 2.0 - 0.5, window_samples, patch, dtype=torch.float32))
        self.register_buffer("token_centers", torch.cat(centers), persistent=True)
        self.register_buffer("position_embeddings", self._sinusoidal_positions(self.token_centers, embedding_dimension), persistent=True)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [CycleAwareTransformerBlock(embedding_dimension, attention_heads, ffn_dimension, dropout) for _ in range(blocks)]
        )
        self.final_norm = nn.LayerNorm(embedding_dimension)
        self.classifier = nn.Linear(embedding_dimension, num_classes)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.scale_embeddings, std=0.02)

    @staticmethod
    def _sinusoidal_positions(centers: torch.Tensor, embedding_dimension: int) -> torch.Tensor:
        """Use common absolute sample coordinates for all patch streams and CLS."""

        positions = torch.zeros((centers.numel(), embedding_dimension), dtype=torch.float32)
        dimensions = torch.arange(0, embedding_dimension, 2, dtype=torch.float32)
        angular_rates = 1.0 / (10000.0 ** (dimensions / embedding_dimension))
        arguments = centers[:, None] * angular_rates[None, :]
        positions[:, 0::2] = torch.sin(arguments)
        positions[:, 1::2] = torch.cos(arguments)
        positions[0] = 0.0
        return positions.unsqueeze(0)

    @property
    def num_tokens(self) -> int:
        return int(self.token_centers.numel())

    def embed_tokens(self, waveforms: torch.Tensor) -> torch.Tensor:
        """Build CLS plus scale-tagged patch tokens before cycle-aware blocks."""

        if waveforms.ndim != 2 or waveforms.shape[1] != self.window_samples:
            raise ValueError(f"Expected [batch, {self.window_samples}], got {tuple(waveforms.shape)}.")
        streams = []
        for scale_index, (patch, projection) in enumerate(zip(self.patch_lengths, self.projections, strict=True)):
            patch_tokens = projection(waveforms.unfold(1, patch, patch))
            streams.append(patch_tokens + self.scale_embeddings[scale_index])
        cls = self.cls_token.expand(waveforms.shape[0], -1, -1)
        return self.dropout(torch.cat((cls, *streams), dim=1) + self.position_embeddings.to(waveforms.dtype))

    def forward(self, waveforms: torch.Tensor, return_attention: bool = False) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Return logits, optionally with each block's post-softmax attention map."""

        tokens = self.embed_tokens(waveforms)
        attention_maps: list[torch.Tensor] = []
        for block in self.blocks:
            tokens, attention = block(tokens, self.token_centers, self.sampling_frequency_hz, self.nominal_frequency_hz, self.bias_mode)
            attention_maps.append(attention)
        logits = self.classifier(self.final_norm(tokens[:, 0]))
        return (logits, attention_maps) if return_attention else logits


def plot_relative_bias(output_path: Path, head: int = 0, bias_mode: str = "full") -> None:
    """Save a relative-bias heat map for one initialized CAMST attention head."""

    model = CAMST(bias_mode=bias_mode)
    bias = model.blocks[0].attention.relative_bias(model.token_centers, model.sampling_frequency_hz, model.nominal_frequency_hz, bias_mode)
    if not 0 <= head < bias.shape[0]:
        raise ValueError(f"head must be in [0, {bias.shape[0] - 1}].")
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(bias[head].detach().numpy(), cmap="coolwarm", aspect="auto")
    axis.set(title=f"CAMST relative bias — head {head} ({bias_mode})", xlabel="Key token", ylabel="Query token")
    figure.colorbar(image, ax=axis, label="Additive attention bias")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a CAMST cycle-aware relative-bias diagnostic plot.")
    parser.add_argument("--plot-bias", type=Path, default=Path("reports/cycle_bias_head0.png"))
    parser.add_argument("--head", type=int, default=0)
    parser.add_argument("--bias-mode", choices=("none", "distance", "full"), default="full")
    arguments = parser.parse_args()
    plot_relative_bias(arguments.plot_bias, arguments.head, arguments.bias_mode)
    print(f"Saved relative bias plot to {arguments.plot_bias}")


if __name__ == "__main__":
    main()
