"""Safe checkpoint loading and raw-waveform inference helpers for the dashboard."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.models import CAMST, CompactCNN, PlainTemporalTransformer
from src.signals import WINDOW_SAMPLES, cycle_rms
from src.train import build_model


def validate_waveform(values: np.ndarray) -> np.ndarray:
    """Require exactly one finite 1280-sample per-unit voltage window."""

    waveform = np.asarray(values, dtype=np.float32).reshape(-1)
    if waveform.size != WINDOW_SAMPLES:
        raise ValueError(f"Expected exactly {WINDOW_SAMPLES} voltage samples; received {waveform.size}.")
    if not np.isfinite(waveform).all():
        raise ValueError("Voltage samples must all be finite numbers.")
    return waveform


def load_model(run_dir: Path) -> tuple[torch.nn.Module, list[str], dict[str, Any]]:
    """Load a saved checkpoint; fail clearly rather than making random predictions."""

    checkpoint_path, summary_path = run_dir / "best_checkpoint.pt", run_dir / "summary.json"
    if not checkpoint_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("No trained checkpoint was found. Train a model first, then select its run directory.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(
        checkpoint["config"], summary["architecture"], summary.get("patch_mode", "multi"), summary.get("bias_mode", "full")
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, list(checkpoint["config"]["classes"]), summary


def predict(model: torch.nn.Module, class_names: list[str], values: np.ndarray) -> dict[str, Any]:
    """Return class probabilities, cycle RMS, and measured CPU inference time."""

    waveform = validate_waveform(values)
    tensor = torch.from_numpy(waveform[None, :])
    with torch.no_grad():
        started = time.perf_counter_ns()
        logits = model(tensor)
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        probabilities = torch.softmax(logits, dim=1)[0].numpy()
    prediction = int(np.argmax(probabilities))
    return {
        "predicted_class": class_names[prediction],
        "probabilities": {name: float(score) for name, score in zip(class_names, probabilities, strict=True)},
        "cycle_rms_pu": cycle_rms(waveform),
        "inference_ms": float(elapsed_ms),
    }
