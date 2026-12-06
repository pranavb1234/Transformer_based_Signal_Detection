"""Feature-shape checks for the historical DWT baseline."""

import numpy as np

from src.baselines import dwt_features


def test_db4_dwt_features_are_finite_and_have_three_values_per_band() -> None:
    features = dwt_features(np.random.default_rng(42).normal(size=(3, 1280)).astype(np.float32))
    assert features.shape == (3, 15)  # A4, D4, D3, D2, D1 × energy/RMS/std.
    assert np.isfinite(features).all()
