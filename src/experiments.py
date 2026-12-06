"""Frozen-config, train/validation-only comparison runner for the four transformer variants."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.train import train_plain_baseline

VARIANTS = (
    {"name": "plain", "architecture": "plain", "patch_mode": "single", "bias_mode": "none"},
    {"name": "camst_multi_none", "architecture": "camst", "patch_mode": "multi", "bias_mode": "none"},
    {"name": "camst_multi_distance", "architecture": "camst", "patch_mode": "multi", "bias_mode": "distance"},
    {"name": "camst_multi_full", "architecture": "camst", "patch_mode": "multi", "bias_mode": "full"},
)


def run_transformer_comparison(
    dataset_dir: Path, output_dir: Path, config: dict[str, Any], seeds: tuple[int, ...], max_epochs: int | None
) -> list[dict[str, Any]]:
    """Run all frozen variants separately; model selection uses validation macro-F1 only."""

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "frozen_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    results: list[dict[str, Any]] = []
    for variant in VARIANTS:
        for seed in seeds:
            run_dir = output_dir / variant["name"] / f"seed_{seed}"
            summary = train_plain_baseline(
                dataset_dir, run_dir, config, seed, max_epochs, variant["architecture"], variant["patch_mode"], variant["bias_mode"]
            )
            results.append({"variant": variant["name"], **summary})
            (output_dir / "comparison_runs.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen four-variant temporal-transformer comparisons.")
    parser.add_argument("--dataset", type=Path, default=Path("data/smoke"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/transformer_comparison_smoke"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=(42, 43, 44))
    parser.add_argument("--max-epochs", type=int, default=None)
    arguments = parser.parse_args()
    config = json.loads(arguments.config.read_text(encoding="utf-8"))
    results = run_transformer_comparison(arguments.dataset, arguments.output, config, tuple(arguments.seeds), arguments.max_epochs)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
