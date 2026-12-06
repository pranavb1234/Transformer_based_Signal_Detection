"""Leakage-safe dataset generation for raw power-quality waveforms."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.signals import CLASS_NAMES, WINDOW_SAMPLES, add_gaussian_noise, generate_clean

SPLITS = ("train", "validation", "test")
NOISE_VARIANTS: tuple[str | int, ...] = ("clean", 30, 40)


@dataclass(frozen=True)
class SplitData:
    """Arrays loaded from one persisted dataset split."""

    waveforms: np.ndarray
    labels: np.ndarray
    parent_ids: np.ndarray
    variants: np.ndarray


class WaveformDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch dataset preserving raw amplitude information in float32 tensors."""

    def __init__(self, split_data: SplitData) -> None:
        self.waveforms = torch.from_numpy(split_data.waveforms)
        self.labels = torch.from_numpy(split_data.labels)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.waveforms[index], self.labels[index]


def _seed_sequence(seed: int, class_id: int, parent_index: int, variant_index: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, class_id, parent_index, variant_index]))


def stratified_parent_splits(examples_per_class: int, seed: int) -> dict[str, dict[str, str]]:
    """Assign parent IDs to splits before noise augmentation, stratified by class."""

    if examples_per_class < 7:
        raise ValueError("At least seven parents per class are required for non-empty 70/15/15 splits.")
    assignments: dict[str, dict[str, str]] = {}
    train_count = int(examples_per_class * 0.70)
    validation_count = int(examples_per_class * 0.15)
    test_count = examples_per_class - train_count - validation_count
    if min(train_count, validation_count, test_count) < 1:
        raise ValueError("Split calculation produced an empty split.")

    for class_id, class_name in enumerate(CLASS_NAMES):
        parent_ids = [f"{class_name.lower()}-{index:05d}" for index in range(examples_per_class)]
        shuffled = np.random.default_rng(np.random.SeedSequence([seed, class_id, 99])).permutation(parent_ids)
        for index, parent_id in enumerate(shuffled):
            split = "train" if index < train_count else "validation" if index < train_count + validation_count else "test"
            assignments[str(parent_id)] = {"class_name": class_name, "split": split}
    return assignments


def _split_arrays(records: dict[str, list[Any]]) -> SplitData:
    return SplitData(
        waveforms=np.asarray(records["waveforms"], dtype=np.float32),
        labels=np.asarray(records["labels"], dtype=np.int64),
        parent_ids=np.asarray(records["parent_ids"], dtype="U32"),
        variants=np.asarray(records["variants"], dtype="U8"),
    )


def build_dataset(examples_per_class: int, seed: int) -> tuple[dict[str, SplitData], pd.DataFrame, dict[str, Any]]:
    """Build raw data and metadata in memory without writing or replacing files."""

    assignments = stratified_parent_splits(examples_per_class, seed)
    class_map = {name: index for index, name in enumerate(CLASS_NAMES)}
    records = {split: {"waveforms": [], "labels": [], "parent_ids": [], "variants": []} for split in SPLITS}
    metadata_rows: list[dict[str, Any]] = []

    for class_id, class_name in enumerate(CLASS_NAMES):
        for parent_index in range(examples_per_class):
            parent_id = f"{class_name.lower()}-{parent_index:05d}"
            assignment = assignments[parent_id]
            split = assignment["split"]
            parent = generate_clean(class_name, _seed_sequence(seed, class_id, parent_index, 0))
            for variant_index, variant in enumerate(NOISE_VARIANTS):
                if variant == "clean":
                    waveform = parent.waveform.copy()
                    measured_snr_db: float | None = None
                else:
                    waveform, measured_snr_db = add_gaussian_noise(
                        parent.waveform, float(variant), _seed_sequence(seed, class_id, parent_index, variant_index)
                    )
                records[split]["waveforms"].append(waveform)
                records[split]["labels"].append(class_id)
                records[split]["parent_ids"].append(parent_id)
                records[split]["variants"].append(str(variant))
                metadata_rows.append(
                    {
                        "parent_id": parent_id,
                        "split": split,
                        "class_name": class_name,
                        "class_id": class_id,
                        "noise_variant": variant,
                        "target_snr_db": None if variant == "clean" else float(variant),
                        "measured_snr_db": measured_snr_db,
                        **parent.metadata,
                    }
                )

    split_data = {split: _split_arrays(split_records) for split, split_records in records.items()}
    manifest: dict[str, Any] = {
        "seed": seed,
        "examples_per_class": examples_per_class,
        "waveform_samples": WINDOW_SAMPLES,
        "noise_variants": list(NOISE_VARIANTS),
        "class_map": class_map,
        "parent_assignments": assignments,
        "split_parent_counts": {
            split: sum(assignment["split"] == split for assignment in assignments.values()) for split in SPLITS
        },
        "split_sample_counts": {split: int(len(data.labels)) for split, data in split_data.items()},
    }
    return split_data, pd.DataFrame(metadata_rows), manifest


def write_dataset(output_dir: Path, examples_per_class: int, seed: int) -> dict[str, Any]:
    """Persist a newly built dataset; refuse to overwrite an existing output directory."""

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    split_data, metadata, manifest = build_dataset(examples_per_class, seed)
    for split, data in split_data.items():
        np.savez_compressed(
            output_dir / f"{split}.npz",
            X=data.waveforms,
            y=data.labels,
            parent_ids=data.parent_ids,
            variants=data.variants,
        )
    metadata.to_csv(output_dir / "metadata.csv", index=False)
    (output_dir / "class_map.json").write_text(json.dumps(manifest["class_map"], indent=2), encoding="utf-8")
    (output_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_split(dataset_dir: Path, split: str) -> SplitData:
    """Load one split generated by :func:`write_dataset`."""

    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; choose one of {SPLITS}.")
    with np.load(dataset_dir / f"{split}.npz") as data:
        return SplitData(data["X"], data["y"], data["parent_ids"], data["variants"])


def make_dataloaders(
    dataset_dir: Path, batch_size: int = 64, num_workers: int = 0, splits: Iterable[str] = SPLITS
) -> dict[str, DataLoader[Any]]:
    """Create requested loaders; callers can exclude held-out test data entirely."""

    selected_splits = tuple(splits)
    if not set(selected_splits).issubset(SPLITS):
        raise ValueError(f"splits must be selected from {SPLITS}.")
    return {
        split: DataLoader(WaveformDataset(load_split(dataset_dir, split)), batch_size=batch_size, shuffle=split == "train", num_workers=num_workers)
        for split in selected_splits
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a reproducible leakage-safe raw PQD dataset.")
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke", help="Dataset scale.")
    parser.add_argument("--output", type=Path, default=Path("data/smoke"), help="New output directory; must not already contain files.")
    parser.add_argument("--seed", type=int, default=42, help="Root random seed.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"), help="Configuration JSON path.")
    arguments = parser.parse_args()
    config = json.loads(arguments.config.read_text(encoding="utf-8"))
    examples = config["dataset"][f"{arguments.mode}_examples_per_class"]
    manifest = write_dataset(arguments.output, examples, arguments.seed)
    print(json.dumps({"output": str(arguments.output), **manifest["split_sample_counts"]}, indent=2))


if __name__ == "__main__":
    main()
