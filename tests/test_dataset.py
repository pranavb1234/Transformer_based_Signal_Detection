"""Dataset split and persistence tests using a deliberately small in-memory set."""

import json

import numpy as np

from src.dataset import SPLITS, build_dataset, load_split, make_dataloaders, write_dataset
from src.signals import CLASS_NAMES, WINDOW_SAMPLES


def test_parent_ids_never_overlap_between_splits() -> None:
    split_data, _, _ = build_dataset(examples_per_class=20, seed=42)
    parent_sets = {split: set(data.parent_ids.tolist()) for split, data in split_data.items()}
    assert parent_sets["train"].isdisjoint(parent_sets["validation"])
    assert parent_sets["train"].isdisjoint(parent_sets["test"])
    assert parent_sets["validation"].isdisjoint(parent_sets["test"])


def test_shape_dtype_class_counts_and_noise_variants() -> None:
    split_data, metadata, _ = build_dataset(examples_per_class=20, seed=42)
    expected_parent_counts = {"train": 14, "validation": 3, "test": 3}
    for split in SPLITS:
        data = split_data[split]
        assert data.waveforms.shape == (expected_parent_counts[split] * len(CLASS_NAMES) * 3, WINDOW_SAMPLES)
        assert data.waveforms.dtype == np.float32
        assert data.labels.dtype == np.int64
        assert set(data.variants.tolist()) == {"clean", "30", "40"}
        assert metadata.loc[metadata["split"] == split, "class_name"].nunique() == len(CLASS_NAMES)


def test_in_memory_generation_is_reproducible() -> None:
    first, _, first_manifest = build_dataset(examples_per_class=20, seed=43)
    second, _, second_manifest = build_dataset(examples_per_class=20, seed=43)
    assert first_manifest == second_manifest
    for split in SPLITS:
        np.testing.assert_array_equal(first[split].waveforms, second[split].waveforms)
        np.testing.assert_array_equal(first[split].labels, second[split].labels)


def test_written_format_and_loader(tmp_path) -> None:
    dataset_dir = tmp_path / "smoke"
    manifest = write_dataset(dataset_dir, examples_per_class=20, seed=44)
    assert set(json.loads((dataset_dir / "class_map.json").read_text())) == set(CLASS_NAMES)
    assert manifest["split_parent_counts"] == {"train": 126, "validation": 27, "test": 27}
    loaded = load_split(dataset_dir, "train")
    assert loaded.waveforms.shape[1] == WINDOW_SAMPLES
    batch, labels = next(iter(make_dataloaders(dataset_dir, batch_size=8)["train"]))
    assert tuple(batch.shape) == (8, WINDOW_SAMPLES)
    assert tuple(labels.shape) == (8,)
