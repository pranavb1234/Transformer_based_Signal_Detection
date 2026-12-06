"""Historical DWT+SVM baseline; it is not part of the primary CAMST input path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pywt
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.dataset import load_split


def dwt_features(waveforms: np.ndarray, wavelet: str = "db4", level: int = 4) -> np.ndarray:
    """Extract DWT per-band energy, RMS, and standard deviation for each record."""

    rows: list[list[float]] = []
    for waveform in waveforms:
        coefficients = pywt.wavedec(waveform, wavelet=wavelet, level=level)
        features: list[float] = []
        for band in coefficients:
            energy = float(np.mean(np.square(band, dtype=np.float64)))
            features.extend((energy, float(np.sqrt(energy)), float(np.std(band, dtype=np.float64))))
        rows.append(features)
    return np.asarray(rows, dtype=np.float32)


def classifier_metrics(model: Pipeline, features: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    predictions = model.predict(features)
    classes = list(range(len(np.unique(labels))))
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=classes, average="macro", zero_division=0)),
    }


def train_dwt_svm(dataset_dir: Path, run_dir: Path, c_values: tuple[float, ...] = (0.1, 1.0, 10.0)) -> dict[str, Any]:
    """Fit scaler/SVM on train only and select hyperparameters on validation only."""

    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty run directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    train, validation = load_split(dataset_dir, "train"), load_split(dataset_dir, "validation")
    x_train, x_validation = dwt_features(train.waveforms), dwt_features(validation.waveforms)
    candidates: list[dict[str, Any]] = []
    best_model: Pipeline | None = None
    best_score = -float("inf")
    best_c = 0.0
    for c_value in c_values:
        model = Pipeline((("scaler", StandardScaler()), ("svm", SVC(C=c_value, kernel="rbf", gamma="scale"))))
        model.fit(x_train, train.labels)
        metrics = classifier_metrics(model, x_validation, validation.labels)
        candidates.append({"C": c_value, **metrics})
        if metrics["macro_f1"] > best_score:
            best_score, best_model, best_c = metrics["macro_f1"], model, c_value
    assert best_model is not None
    joblib.dump(best_model, run_dir / "dwt_svm.joblib")
    summary = {
        "feature_method": "db4 DWT, level 4, per-band energy/RMS/std",
        "fit_split": "train",
        "selection_split": "validation",
        "test_split_loaded": False,
        "candidates": candidates,
        "selected_C": best_c,
        "best_validation_macro_f1": best_score,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the DWT+RBF-SVM historical baseline using train/validation only.")
    parser.add_argument("--dataset", type=Path, default=Path("data/smoke"))
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts/dwt_svm_smoke"))
    arguments = parser.parse_args()
    print(json.dumps(train_dwt_svm(arguments.dataset, arguments.run_dir), indent=2))


if __name__ == "__main__":
    main()
