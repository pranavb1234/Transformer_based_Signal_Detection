"""Forward/backward shape checks for the plain temporal-transformer baseline."""

import pytest
import torch

from src.models import CAMST, CompactCNN, PlainTemporalTransformer


def test_plain_transformer_output_shape_and_gradients() -> None:
    model = PlainTemporalTransformer()
    waveforms = torch.randn(4, 1280)
    logits = model(waveforms)
    assert logits.shape == (4, 9)
    logits.sum().backward()
    assert model.patch_projection.weight.grad is not None
    assert model.cls_token.grad is not None
    assert sum(parameter.numel() for parameter in model.parameters()) > 0


def test_plain_transformer_rejects_wrong_input_shape() -> None:
    with pytest.raises(ValueError, match="Expected"):
        PlainTemporalTransformer()(torch.randn(2, 1279))


def test_compact_cnn_output_shape_and_gradients() -> None:
    model = CompactCNN()
    logits = model(torch.randn(4, 1280))
    assert logits.shape == (4, 9)
    logits.sum().backward()
    assert model.features[0].weight.grad is not None


def test_camst_multiscale_shape_attention_and_bias_properties() -> None:
    model = CAMST(dropout=0.0)
    waveforms = torch.randn(2, 1280)
    logits, attention_maps = model(waveforms, return_attention=True)
    assert model.num_tokens == 111
    assert logits.shape == (2, 9)
    assert attention_maps[0].shape == (2, 4, 111, 111)
    torch.testing.assert_close(attention_maps[0].sum(dim=-1), torch.ones_like(attention_maps[0].sum(dim=-1)))
    bias = model.blocks[0].attention.relative_bias(model.token_centers, 6400.0, 50.0, "full")
    torch.testing.assert_close(bias, bias.transpose(-1, -2))
    torch.testing.assert_close(bias[:, 0, :], torch.zeros_like(bias[:, 0, :]))
    torch.testing.assert_close(bias[:, :, 0], torch.zeros_like(bias[:, :, 0]))


def test_camst_bias_parameters_receive_gradients_and_none_disables_bias() -> None:
    model = CAMST(dropout=0.0)
    logits = model(torch.randn(2, 1280))
    logits.sum().backward()
    attention = model.blocks[0].attention
    assert attention.cycle_amplitude.grad is not None
    assert attention.distance_raw.grad is not None
    bias = attention.relative_bias(model.token_centers, 6400.0, 50.0, "none")
    torch.testing.assert_close(bias, torch.zeros_like(bias))
    tokens = model.embed_tokens(torch.randn(2, 1280))
    unbiased_output, _ = attention(tokens, model.token_centers, 6400.0, 50.0, "none")
    with torch.no_grad():
        attention.cycle_amplitude.zero_()
        attention.distance_raw.fill_(-30.0)
    effectively_unbiased_output, _ = attention(tokens, model.token_centers, 6400.0, 50.0, "full")
    torch.testing.assert_close(unbiased_output, effectively_unbiased_output, rtol=1e-5, atol=1e-6)
