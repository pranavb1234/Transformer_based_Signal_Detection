"""Held-out evaluation and stress testing for already trained torch checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.dataset import load_split
from src.signals import CLASS_NAMES, add_gaussian_noise, generate_clean
from src.train import build_model


def _class_names(dataset_dir: Path) -> list[str]:
    class_map = json.loads((dataset_dir / "class_map.json").read_text(encoding="utf-8"))
    return [name for name, _ in sorted(class_map.items(), key=lambda pair: pair[1])]


def load_checkpoint_model(run_dir: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Restore a torch run using its saved config and architecture summary."""

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(run_dir / "best_checkpoint.pt", map_location=device, weights_only=False)
    model = build_model(
        checkpoint["config"], summary["architecture"], summary.get("patch_mode", "multi"), summary.get("bias_mode", "full")
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, summary


def predict(model: torch.nn.Module, waveforms: np.ndarray, device: torch.device, batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Return hard labels and softmax probabilities without changing model state."""

    predictions: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(waveforms), batch_size):
            tensor = torch.from_numpy(waveforms[start : start + batch_size]).to(device)
            logits = model(tensor)
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
            predictions.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions), np.concatenate(probabilities)


def metric_summary(labels: np.ndarray, predictions: np.ndarray, class_names: list[str]) -> dict[str, Any]:
    """Calculate test-only aggregate, per-class, and confusion metrics."""

    class_ids = list(range(len(class_names)))
    matrix = confusion_matrix(labels, predictions, labels=class_ids)
    per_class = f1_score(labels, predictions, labels=class_ids, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=class_ids, average="macro", zero_division=0)),
        "per_class_f1": {name: float(score) for name, score in zip(class_names, per_class, strict=True)},
        "confusion_matrix": matrix.tolist(),
        "sample_count": int(len(labels)),
    }


def _save_confusion(summary: dict[str, Any], class_names: list[str], output_dir: Path) -> None:
    matrix = np.asarray(summary["confusion_matrix"])
    np.savetxt(output_dir / "confusion_matrix.csv", matrix, fmt="%d", delimiter=",")
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=range(len(class_names)), yticks=range(len(class_names)), xticklabels=class_names, yticklabels=class_names, xlabel="Predicted", ylabel="True")
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right")
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(figure)


def _noise_stress(model: torch.nn.Module, clean_x: np.ndarray, clean_y: np.ndarray, class_names: list[str], device: torch.device) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for snr in ("clean", 40, 30, 20, 10):
        if snr == "clean":
            stressed = clean_x
        else:
            stressed = np.stack(
                [add_gaussian_noise(waveform, float(snr), np.random.default_rng(10_000 + index + int(snr)))[0] for index, waveform in enumerate(clean_x)]
            )
        predictions, _ = predict(model, stressed, device)
        rows.append({"condition": str(snr), **metric_summary(clean_y, predictions, class_names)})
    return rows


def _frequency_stress(model: torch.nn.Module, examples_per_class: int, class_names: list[str], device: torch.device) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for frequency in (49.5, 50.5):
        waveforms, labels = [], []
        for class_id, class_name in enumerate(CLASS_NAMES):
            for index in range(examples_per_class):
                waveforms.append(generate_clean(class_name, np.random.default_rng([55, int(frequency * 10), class_id, index]), (frequency, frequency)).waveform)
                labels.append(class_id)
        predictions, _ = predict(model, np.stack(waveforms), device)
        rows.append({"condition_hz": frequency, **metric_summary(np.asarray(labels), predictions, class_names)})
    return rows


def _latency(model: torch.nn.Module, waveform: np.ndarray, device: torch.device, repetitions: int = 100) -> dict[str, Any]:
    tensor = torch.from_numpy(waveform[None, :]).to(device)
    with torch.no_grad():
        for _ in range(10):
            model(tensor)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings_us = []
        for _ in range(repetitions):
            started = time.perf_counter_ns()
            model(tensor)
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings_us.append((time.perf_counter_ns() - started) / 1000.0)
    return {
        "protocol": "single waveform, 10 warmups, 100 timed forward passes, synchronization enabled on CUDA",
        "device": str(device),
        "hardware": platform.platform(),
        "median_us": float(np.median(timings_us)),
        "p95_us": float(np.percentile(timings_us, 95)),
    }


def _plot_stress(rows: list[dict[str, Any]], labels: list[str], output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(labels, [row["macro_f1"] for row in rows], marker="o", label="macro-F1")
    axis.plot(labels, [row["accuracy"] for row in rows], marker="o", label="accuracy")
    axis.set(xlabel="Condition", ylabel="Score", ylim=(0.0, 1.0))
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def evaluate_run(run_dir: Path, dataset_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Evaluate a frozen checkpoint; it never trains or changes model weights."""

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, run_summary = load_checkpoint_model(run_dir, device)
    test = load_split(dataset_dir, "test")
    class_names = _class_names(dataset_dir)
    predictions, probabilities = predict(model, test.waveforms, device)
    summary = {"run": str(run_dir), "dataset": str(dataset_dir), "frozen_run_summary": run_summary, **metric_summary(test.labels, predictions, class_names)}
    _save_confusion(summary, class_names, output_dir)
    with (output_dir / "per_class_f1.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("class_name", "f1"))
        writer.writeheader()
        writer.writerows({"class_name": name, "f1": score} for name, score in summary["per_class_f1"].items())
    clean_mask = test.variants == "clean"
    noise_rows = _noise_stress(model, test.waveforms[clean_mask], test.labels[clean_mask], class_names, device)
    frequency_rows = _frequency_stress(model, int(clean_mask.sum() // len(class_names)), class_names, device)
    (output_dir / "noise_stress.json").write_text(json.dumps(noise_rows, indent=2), encoding="utf-8")
    (output_dir / "frequency_stress.json").write_text(json.dumps(frequency_rows, indent=2), encoding="utf-8")
    np.savetxt(output_dir / "noise_stress.csv", [[row["accuracy"], row["macro_f1"]] for row in noise_rows], delimiter=",", header="accuracy,macro_f1", comments="")
    np.savetxt(output_dir / "frequency_stress.csv", [[row["condition_hz"], row["accuracy"], row["macro_f1"]] for row in frequency_rows], delimiter=",", header="frequency_hz,accuracy,macro_f1", comments="")
    _plot_stress(noise_rows, [row["condition"] for row in noise_rows], output_dir / "noise_stress.png")
    _plot_stress(frequency_rows, [str(row["condition_hz"]) for row in frequency_rows], output_dir / "frequency_stress.png")
    failures = np.flatnonzero(predictions != test.labels)[:20]
    failure_rows = [
        {"sample_index": int(index), "true_class": class_names[test.labels[index]], "predicted_class": class_names[predictions[index]], "confidence": float(probabilities[index, predictions[index]])}
        for index in failures
    ]
    (output_dir / "failure_examples.json").write_text(json.dumps(failure_rows, indent=2), encoding="utf-8")
    latency = _latency(model, test.waveforms[0], device)
    (output_dir / "latency.json").write_text(json.dumps(latency, indent=2), encoding="utf-8")
    (output_dir / "test_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def aggregate_evaluations(evaluations_dir: Path, output_path: Path) -> dict[str, Any]:
    """Aggregate completed evaluation JSON files by variant; tests stay paired by dataset manifest."""

    records: list[dict[str, Any]] = []
    for metrics_path in evaluations_dir.rglob("test_metrics.json"):
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        frozen = metrics["frozen_run_summary"]
        records.append({"architecture": frozen["architecture"], "patch_mode": frozen["patch_mode"], "bias_mode": frozen["bias_mode"], "seed": frozen["seed"], "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"], "metrics_path": str(metrics_path)})
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault((record["architecture"], record["patch_mode"], record["bias_mode"]), []).append(record)
    ablation = [
        {
            "architecture": key[0], "patch_mode": key[1], "bias_mode": key[2], "runs": len(group),
            "macro_f1_mean": float(np.mean([row["macro_f1"] for row in group])),
            "macro_f1_std": float(np.std([row["macro_f1"] for row in group], ddof=1)) if len(group) > 1 else 0.0,
            "accuracy_mean": float(np.mean([row["accuracy"] for row in group])),
            "accuracy_std": float(np.std([row["accuracy"] for row in group], ddof=1)) if len(group) > 1 else 0.0,
        }
        for key, group in grouped.items()
    ]
    payload = {"seed_runs": records, "ablation_summary": ablation}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with output_path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ablation[0].keys() if ablation else ("architecture",))
        writer.writeheader()
        writer.writerows(ablation)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an already trained model on held-out raw waveforms.")
    parser.add_argument("--run-dir", type=Path, help="Directory containing best_checkpoint.pt and summary.json.")
    parser.add_argument("--dataset", type=Path, default=Path("data/smoke"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation_smoke"))
    parser.add_argument("--aggregate", type=Path, help="Aggregate existing evaluation folders instead of evaluating a checkpoint.")
    arguments = parser.parse_args()
    if arguments.aggregate:
        print(json.dumps(aggregate_evaluations(arguments.aggregate, arguments.output), indent=2))
    elif arguments.run_dir:
        print(json.dumps(evaluate_run(arguments.run_dir, arguments.dataset, arguments.output), indent=2))
    else:
        parser.error("--run-dir is required unless --aggregate is supplied.")


if __name__ == "__main__":
    main()
