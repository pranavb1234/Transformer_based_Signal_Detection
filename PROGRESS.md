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

## Checkpoint 4 — Multi-scale and cycle-aware model

**Status:** Implemented on 2026-12-06; not executed because Python 3.11 is unavailable on PATH.

- CAMST uses P=16/64/128 streams, resulting in 80+20+10 patch tokens plus CLS = 111 tokens.
- It implements explicit Q/K/V attention and configurable `none`, `distance`, and `full` bias modes; the latter follows the requested nominal-cycle cosine and locality equation.
- Tests cover token and attention shapes, attention normalization, CLS-bias zeroing, bias symmetry, gradients, and disabled-bias output.
- The training CLI can run smoke-only CAMST variants without loading the test split, and `python -m src.models` writes a relative-bias diagnostic plot.

## Checkpoint 5 — Historical baselines and frozen comparisons

**Status:** Implemented on 2026-12-06; not executed because Python 3.11 is unavailable on PATH.

- A compact 1D CNN baseline is selectable through the shared train/validation workflow.
- The DWT+SVM baseline uses db4 features (per-band energy/RMS/std), train-only scaling, and RBF `C` selection on validation macro-F1.
- `src.experiments` schedules four frozen transformer variants for separate output folders and seeds 42/43/44.
- No metrics, runtime, or training-completion claim has been made; all test data remains unread.

## Checkpoint 6 — Evaluation and ablation

**Status:** Implemented on 2026-12-06; not executed because Python 3.11 is unavailable on PATH and no trained checkpoints exist.

- Evaluation restores frozen torch checkpoints and writes held-out metrics, per-class F1, confusion matrices, failure records, noise/frequency stress outputs, and a documented latency protocol.
- Noise tests reuse only held-out clean parents; 20/10 dB variants are created for evaluation, never training.
- Frequency stress uses newly generated 49.5/50.5 Hz data and is reported separately.
- Aggregation records seed-level completed evaluations without changing models; no actual findings exist yet.

## Checkpoint 7 — Dashboard

**Status:** Implemented on 2026-12-06; not launched because Python 3.11 is unavailable on PATH and no trained checkpoint exists.

- `app.py` provides Simulator, CSV classification, and Experiment results tabs.
- CSV input is restricted to exactly 1280 finite one-row/one-column per-unit samples at 6400 Hz.
- Model loading is cached; missing weights disable inference instead of producing random predictions.
- Results are read from saved evaluation files, not hardcoded.

## Checkpoint 8 — External validation and research analysis

**Status:** Completed as an evidence audit on 2026-12-06. No external dataset was downloaded or evaluated.

- The local MATLAB simulator and PNG image folders were found incompatible with the primary raw 1280-sample protocol for external validation.
- Three public candidates were assessed and rejected for now because of restricted access, sampling/taxonomy mismatch, or incompatible fault labels.
- `reports/research_summary.md` records source links, data-compatibility findings, current implementation status, and limitations without inventing metrics.

## Checkpoint 9 — Final integration and viva preparation

**Status:** Documentation completed on 2026-12-06; runtime integration remains blocked by the missing Python 3.11 interpreter.

- Final reproduction workflow, troubleshooting, architecture explanation, viva guide, and completion checklist are documented.
- Static `git diff --check` has passed throughout implementation.
- The clean-environment workflow, full test suite, dashboard launch, generated plots, and measured results are not complete and are listed explicitly in `reports/final_checklist.md`.

### Next checkpoint after approval

Checkpoint 9: run the documented workflow in a Python 3.11 environment, execute tests, then fix only verified integration defects and prepare final reproduction/viva documentation.
