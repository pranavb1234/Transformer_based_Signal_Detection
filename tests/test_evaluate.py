"""Metric summary unit test without loading a saved model."""

import numpy as np

from src.evaluate import metric_summary


def test_metric_summary_reports_per_class_and_confusion_shape() -> None:
    summary = metric_summary(np.array([0, 1, 2, 2]), np.array([0, 2, 2, 1]), ["a", "b", "c"])
    assert summary["sample_count"] == 4
    assert set(summary["per_class_f1"]) == {"a", "b", "c"}
    assert np.asarray(summary["confusion_matrix"]).shape == (3, 3)
