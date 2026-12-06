"""Training CLI for the plain temporal-transformer baseline."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from src.dataset import make_dataloaders
from src.models import CAMST, CompactCNN, PlainTemporalTransformer


def set_seed(seed: int) -> None:
    """Set the random states used by this CPU/CUDA-compatible training workflow."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model: nn.Module, loader: DataLoader[Any], device: torch.device, num_classes: int) -> dict[str, float]:
    """Return loss, accuracy, and macro-F1 for a loader without updating weights."""

    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    targets: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for waveforms, labels in loader:
            waveforms, labels = waveforms.to(device), labels.to(device)
            logits = model(waveforms)
            total_loss += float(criterion(logits, labels).item())
            targets.append(labels.cpu().numpy())
            predictions.append(logits.argmax(dim=1).cpu().numpy())
    y_true = np.concatenate(targets)
    y_pred = np.concatenate(predictions)
    return {
        "loss": total_loss / len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(range(num_classes)), average="macro", zero_division=0)),
    }


def train_epoch(model: nn.Module, loader: DataLoader[Any], optimizer: AdamW, device: torch.device) -> dict[str, float]:
    """Perform one training epoch with CrossEntropyLoss on model logits."""

    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    for waveforms, labels in loader:
        waveforms, labels = waveforms.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(waveforms)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * labels.shape[0]
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += int(labels.shape[0])
    return {"loss": total_loss / total, "accuracy": correct / total}


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def build_model(config: dict[str, Any], architecture: str, patch_mode: str, bias_mode: str) -> nn.Module:
    """Build either the single-scale baseline or an ablation-configured CAMST."""

    common = {
        "window_samples": config["signal"]["window_samples"],
        "embedding_dimension": config["model"]["embedding_dimension"],
        "blocks": config["model"]["transformer_blocks"],
        "attention_heads": config["model"]["attention_heads"],
        "ffn_dimension": config["model"]["ffn_dimension"],
        "dropout": config["model"]["dropout"],
        "num_classes": len(config["classes"]),
    }
    if architecture == "plain":
        return PlainTemporalTransformer(patch_size=config["training"]["baseline_patch_size"], **common)
    if architecture == "cnn":
        return CompactCNN(window_samples=config["signal"]["window_samples"], num_classes=len(config["classes"]))
    if architecture == "camst":
        return CAMST(
            patch_mode=patch_mode,
            bias_mode=bias_mode,
            sampling_frequency_hz=config["signal"]["sampling_frequency_hz"],
            nominal_frequency_hz=config["signal"]["nominal_frequency_hz"],
            **common,
        )
    raise ValueError("architecture must be 'plain', 'cnn', or 'camst'.")


def plot_learning_curves(history: list[dict[str, float]], output_path: Path) -> None:
    """Save loss and validation-score plots from actual recorded epoch history."""

    epochs = [int(row["epoch"]) for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["validation_loss"] for row in history], label="validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[0].legend()
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="train accuracy")
    axes[1].plot(epochs, [row["validation_macro_f1"] for row in history], label="validation macro-F1")
    axes[1].set(title="Training and validation", xlabel="Epoch", ylabel="Score", ylim=(0.0, 1.0))
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def train_plain_baseline(
    dataset_dir: Path,
    run_dir: Path,
    config: dict[str, Any],
    seed: int,
    max_epochs: int | None = None,
    architecture: str = "plain",
    patch_mode: str = "multi",
    bias_mode: str = "full",
) -> dict[str, Any]:
    """Train on train, select by validation macro-F1, and never load test data."""

    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty run directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    set_seed(seed)
    training = config["training"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = make_dataloaders(dataset_dir, batch_size=training["batch_size"], splits=("train", "validation"))
    model = build_model(config, architecture, patch_mode, bias_mode).to(device)
    optimizer = AdamW(model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"])
    epochs = max_epochs if max_epochs is not None else training["max_epochs"]
    best_f1, best_epoch, wait = -float("inf"), 0, 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        train_metrics = train_epoch(model, loaders["train"], optimizer, device)
        validation_metrics = evaluate(model, loaders["validation"], device, len(config["classes"]))
        row = {
            "epoch": float(epoch),
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "validation_loss": validation_metrics["loss"],
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_macro_f1": validation_metrics["macro_f1"],
        }
        history.append(row)
        if validation_metrics["macro_f1"] > best_f1:
            best_f1, best_epoch, wait = validation_metrics["macro_f1"], epoch, 0
            torch.save(
                {"model_state_dict": model.state_dict(), "epoch": epoch, "validation_macro_f1": best_f1, "config": config},
                run_dir / "best_checkpoint.pt",
            )
        else:
            wait += 1
            if wait >= training["early_stopping_patience"]:
                break

    summary = {
        "seed": seed,
        "architecture": architecture,
        "patch_mode": patch_mode if architecture == "camst" else "single",
        "bias_mode": bias_mode if architecture == "camst" else "none",
        "device": str(device),
        "parameter_count": parameter_count(model),
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "epochs_completed": len(history),
        "test_split_loaded": False,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_learning_curves(history, run_dir / "learning_curves.png")
    return summary


def tiny_batch_overfit(
    dataset_dir: Path, config: dict[str, Any], seed: int, steps: int = 100, architecture: str = "plain", patch_mode: str = "multi", bias_mode: str = "full"
) -> dict[str, float]:
    """Sanity-check that the model can learn eight training records; no test data is read."""

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = make_dataloaders(dataset_dir, batch_size=8, splits=("train",))["train"]
    waveforms, labels = next(iter(loader))
    waveforms, labels = waveforms.to(device), labels.to(device)
    model = build_model(config, architecture, patch_mode, bias_mode).to(device)
    optimizer = AdamW(model.parameters(), lr=config["training"]["learning_rate"])
    criterion = nn.CrossEntropyLoss()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(waveforms), labels)
        loss.backward()
        optimizer.step()
    final_logits = model(waveforms)
    return {"loss": float(criterion(final_logits, labels).item()), "accuracy": float((final_logits.argmax(1) == labels).float().mean().item())}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the plain temporal-transformer baseline.")
    parser.add_argument("--dataset", type=Path, default=Path("data/smoke"), help="Raw dataset created by src.dataset.")
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts/plain_transformer_smoke"), help="New, empty directory for this run.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"), help="Configuration JSON path.")
    parser.add_argument("--seed", type=int, default=42, help="Training seed.")
    parser.add_argument("--max-epochs", type=int, default=None, help="Optional lower limit for smoke experiments.")
    parser.add_argument("--tiny-overfit", action="store_true", help="Run the eight-sample overfit check only.")
    parser.add_argument("--architecture", choices=("plain", "cnn", "camst"), default="plain", help="Classifier to train.")
    parser.add_argument("--patch-mode", choices=("single", "multi"), default="multi", help="CAMST patch-stream ablation.")
    parser.add_argument("--bias-mode", choices=("none", "distance", "full"), default="full", help="CAMST attention-bias ablation.")
    arguments = parser.parse_args()
    config = json.loads(arguments.config.read_text(encoding="utf-8"))
    if arguments.tiny_overfit:
        print(json.dumps(tiny_batch_overfit(arguments.dataset, config, arguments.seed, architecture=arguments.architecture, patch_mode=arguments.patch_mode, bias_mode=arguments.bias_mode), indent=2))
    else:
        print(json.dumps(train_plain_baseline(arguments.dataset, arguments.run_dir, config, arguments.seed, arguments.max_epochs, arguments.architecture, arguments.patch_mode, arguments.bias_mode), indent=2))


if __name__ == "__main__":
    main()
