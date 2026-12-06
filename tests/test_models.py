"""Forward/backward shape checks for the plain temporal-transformer baseline."""

import pytest
import torch

from src.models import PlainTemporalTransformer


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
