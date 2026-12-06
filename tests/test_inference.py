"""Input validation tests that do not need a checkpoint."""

import numpy as np
import pytest

from src.inference import validate_waveform


def test_validate_waveform_requires_1280_finite_samples() -> None:
    valid = validate_waveform(np.zeros(1280))
    assert valid.dtype == np.float32
    with pytest.raises(ValueError, match="1280"):
        validate_waveform(np.zeros(1279))
    with pytest.raises(ValueError, match="finite"):
        validate_waveform(np.r_[np.zeros(1279), np.nan])
