# Project progress

## Checkpoint 0 — Repository and design audit

**Status:** Complete on 2026-12-06.

### Decisions

- Primary data will be generated raw voltage waveforms, not converted images.
- The primary taxonomy is nine mutually exclusive classes: Normal, Sag, Swell, Interruption, Harmonics, Flicker, Oscillatory transient, Sag + harmonics, and Swell + harmonics.
- Existing `Dataset/train` and `Dataset/val` PNGs are retained unchanged for a possible separately reported historical image baseline.

### Compatibility findings

- Existing image data has train/validation folders and nine labels, but has no raw voltage samples, sampling metadata, or event timing available alongside it.
- Its labels include `PeriodicNotch` and `ImpulsiveTransients`; these differ from the primary raw-waveform taxonomy.
- MATLAB scripts and notebooks are preserved for later, non-destructive review.

### Environment

- Python 3.11 was not found on the current PATH during this audit.
- Dependency versions are pinned in `requirements.txt`, but have not been installed or tested.

### Open questions

1. Is CUDA/GPU hardware available for the eventual full three-seed experiments?
2. Should the existing S-Transform image data later be used for a CNN baseline, or merely archived as prior work?

### Next checkpoint

Checkpoint 1 has been implemented but not run because Python 3.11 is unavailable on PATH. It includes the nine-class waveform equations, separate Gaussian noise, clean-example plotting, and tests for shape, finiteness, determinism, event bounds, RMS ordering, harmonic spectral energy, and measured SNR. No training code was added.

## Checkpoint 2 — Dataset and leakage-safe splits

**Status:** Implemented on 2026-12-06; not executed because Python 3.11 is unavailable on PATH.

- `src.dataset` creates raw float32 waveforms, int64 labels, CSV metadata, a class map, and a split manifest.
- Parent IDs are split stratified by class before clean/30/40 dB derivatives are made.
- The writer refuses to overwrite a populated output folder.
- Tests cover parent overlap, class coverage, shapes/dtypes, reproducibility, persisted NPZ format, and PyTorch DataLoader batches.

## Checkpoint 3 — Plain transformer baseline

**Status:** Implemented on 2026-12-06; not executed because Python 3.11 is unavailable on PATH.

- The single-scale model uses 64-sample patches: `[B,1280] → [B,20,64] → [B,21,64] → [B,9]` logits.
- Training uses AdamW, validation macro-F1, patience-7 early stopping, saved best weights, JSON logs, and learning-curve plots.
- Training intentionally constructs only train and validation loaders; the held-out test NPZ is not loaded.
- A tiny eight-record overfit CLI and forward/backward shape tests are included but unrun.

### Next checkpoint after approval

Checkpoint 4: implement the multi-scale CAMST model with configurable cycle-aware attention bias and smoke-only training.
