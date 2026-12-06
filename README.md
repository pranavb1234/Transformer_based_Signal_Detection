# Transformer-based Signal Detection

An understandable, reproducible research prototype for classifying power-quality disturbances directly from sampled voltage waveforms. The primary model will be a 1D, ViT-inspired temporal transformer (CAMST), not an image ViT or a protective-relay controller.

## Current status

Checkpoint 7 dashboard code is implemented, but no training or dashboard launch has run because Python 3.11 is not installed on this computer.

The existing `Dataset/train` and `Dataset/val` folders contain S-Transform PNG images. They are preserved unchanged as possible inputs to a separately reported historical image/CNN baseline; they will **not** be used as raw waveform data for CAMST. The primary experiment will generate and retain raw per-unit voltage waveforms.

## Primary experiment design

- Nominal frequency: 50 Hz
- Sampling rate: 6400 Hz (128 samples/cycle)
- Window: 1280 samples (10 cycles, 0.2 s)
- Labels: Normal, Sag, Swell, Interruption, Harmonics, Flicker, Oscillatory transient, Sag + harmonics, Swell + harmonics
- Splitting policy: parent waveform IDs are split before noise augmentation, so variants of a parent never cross splits.

The existing image classes include `PeriodicNotch` and `ImpulsiveTransients` instead of the two combined-event classes above. This taxonomy difference is intentional and will be documented if an image baseline is implemented.

## Environment setup

Python 3.11 is required. It was not detected on this computer during the initial audit, so install it before continuing.

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Planned commands

These commands will become available as their checkpoints are implemented:

```powershell
python -m src.signals --plot reports/waveform_examples.png
python -m src.dataset --mode smoke --output data/smoke
python -m src.train --dataset data/smoke --run-dir artifacts/plain_transformer_smoke --max-epochs 3
python -m src.train --architecture camst --dataset data/smoke --run-dir artifacts/camst_smoke --max-epochs 3
python -m src.baselines --dataset data/smoke --run-dir artifacts/dwt_svm_smoke
python -m src.evaluate --run-dir artifacts/camst_smoke --dataset data/smoke --output artifacts/camst_evaluation_smoke
python -m src.train --help
python -m src.evaluate --help
streamlit run app.py
pytest
```

## Electrical waveform simulator

`src/signals.py` creates the nine mutually exclusive classes as float32, 1280-sample per-unit instantaneous-voltage waveforms. It preserves amplitude: there is no per-window peak normalization or z-scoring, because that would erase the sag/swell evidence. Cycle RMS is `sqrt(mean(x²))`, with a nominal sinusoidal RMS reference of approximately 0.707 p.u.

Generate the required clean-example figure after installing the environment:

```powershell
python -m src.signals --plot reports/waveform_examples.png
pytest tests/test_signals.py
```

The orange region in the figure marks the event interval where one exists. Flicker is an exception: it is a full-window low-frequency amplitude modulation, so its 0.2-second window may not fully expose slow flicker behaviour.

## Dataset format and splits

Create the smoke dataset with `python -m src.dataset --mode smoke --output data/smoke`. The command refuses to overwrite a non-empty output directory. Each split contains an NPZ file with `X` (`float32`, `[examples, 1280]`), `y` (`int64`), `parent_ids`, and noise `variants`, alongside `metadata.csv`, `class_map.json`, and `split_manifest.json`.

The dataset first assigns every clean parent ID to a 70/15/15 train/validation/test split separately for each class. It then creates clean, 30 dB, and 40 dB noise derivatives within that assigned split. This prevents noise variants of the same parent waveform appearing in more than one split. The measured noise power follows `mean(clean²) / 10^(SNR_dB/10)`.

## Plain-transformer baseline

The baseline input is `[B, 1280]`. It creates twenty non-overlapping 64-sample patches, projects them to `[B, 20, 64]`, prepends a learned CLS token, and adds learned positions to produce `[B, 21, 64]`. Three standard transformer encoder blocks return `[B, 21, 64]`; the final normalized CLS token becomes nine logits `[B, 9]`. Cross-entropy receives these logits directly, while softmax is reserved for inference.

Training loads only `train.npz` and `validation.npz`; it does not load `test.npz`. It selects the best saved checkpoint using validation macro-F1, applies patience-7 early stopping, and saves the run configuration, epoch history, checkpoint, summary, and learning curves. Use `python -m src.train --dataset data/smoke --tiny-overfit` before a smoke run to check whether an eight-record training batch can be memorized.

## CAMST multi-scale model

CAMST uses three non-overlapping raw-waveform streams: 16 samples (80 tokens), 64 samples (20), and 128 samples (10). Separate linear projections and learned scale embeddings are combined with sinusoidal positions based on each patch center in the same sample-coordinate system. A CLS token makes 111 tokens total.

Each of the three pre-norm blocks uses four explicit attention heads with 16-dimensional queries/keys. The configurable relative bias is `none`, `distance`, or `full`; full mode adds the nominal-cycle cosine term and a learned locality penalty. CLS-to-token bias is always zero. This encodes nominal 50 Hz cycle alignment only: it is not phase measurement, frequency estimation, or a physics-constrained loss. One-cycle-separated patches share the cosine component because their center separation differs by 128 samples.

Use these smoke-only ablations after Python setup:

```powershell
python -m src.train --architecture camst --patch-mode multi --bias-mode none --dataset data/smoke --run-dir artifacts/camst_a_smoke --max-epochs 3
python -m src.train --architecture camst --patch-mode multi --bias-mode distance --dataset data/smoke --run-dir artifacts/camst_b_smoke --max-epochs 3
python -m src.train --architecture camst --patch-mode multi --bias-mode full --dataset data/smoke --run-dir artifacts/camst_c_smoke --max-epochs 3
python -m src.models --plot-bias reports/cycle_bias_head0.png --head 0
```

## Historical baselines and frozen comparisons

`--architecture cnn` selects a compact 1D CNN baseline. `python -m src.baselines` runs the historical DWT+RBF-SVM baseline: db4 level-4 coefficients become energy, RMS, and standard-deviation features for every band; the scaler and SVM fit only the training split, while `C ∈ {0.1, 1, 10}` is selected only with validation macro-F1.

Run all four frozen transformer variants separately for seeds 42, 43, and 44 with:

```powershell
python -m src.experiments --dataset data/smoke --output artifacts/transformer_comparison_smoke --max-epochs 3
```

Each run has its own checkpoint, configuration, logs, and output directory. No command loads the test split; held-out testing belongs to the next evaluation checkpoint. CNN/DWT methods are comparison baselines, not mandatory CAMST preprocessing.

## Held-out evaluation

`src.evaluate` restores an existing frozen torch checkpoint and reports held-out test accuracy, macro-F1, per-class F1, a confusion matrix, failure records, and single-window inference latency. It also derives clean/40/30/20/10 dB noise stress tests from the same held-out clean parents and separately generates 49.5 Hz and 50.5 Hz frequency-shift stress data. It does not train, tune, or alter checkpoints.

Use `python -m src.evaluate --aggregate artifacts --output reports/evaluation_runs.json` after evaluating multiple frozen runs to collect the seed-level records for an ablation table. Comparisons are valid only where the same dataset manifest and held-out parents were used.

## Research and external validation

The external-data audit and research limitations are documented in [reports/research_summary.md](reports/research_summary.md). No compatible external raw-waveform dataset has been obtained or evaluated. The local S-Transform images and MATLAB scripts are preserved as historical material and must not be represented as external validation.

## Dashboard

Start the dashboard with `streamlit run app.py`. The simulator displays a generated waveform, prediction, softmax scores, cycle RMS, and CPU inference time. CSV classification accepts only exactly 1280 finite per-unit samples at 6400 Hz. The results tab reads only saved `test_metrics.json` files. If no valid checkpoint exists, inference is disabled with a helpful message—there are never random predictions.

## Reproduction workflow

After installing Python 3.11 and dependencies, run each command only once its output folder is absent or intentionally renamed:

```powershell
python -m src.signals --plot reports/waveform_examples.png
pytest
python -m src.dataset --mode smoke --output data/smoke
python -m src.train --dataset data/smoke --tiny-overfit
python -m src.train --architecture camst --dataset data/smoke --run-dir artifacts/camst_smoke --max-epochs 3
python -m src.evaluate --run-dir artifacts/camst_smoke --dataset data/smoke --output artifacts/camst_evaluation_smoke
streamlit run app.py
```

For final comparisons, use frozen configuration and seeds 42, 43, and 44: `python -m src.experiments --dataset data/smoke --output artifacts/transformer_comparison_smoke`. Evaluate each completed run in a distinct directory before aggregation. See [reports/final_checklist.md](reports/final_checklist.md) for the current verification status and [reports/viva_guide.md](reports/viva_guide.md) for presentation notes.

## Troubleshooting

- **`python` or `py` is not recognized:** install Python 3.11, reopen PowerShell, and create the `.venv` shown above.
- **A command refuses to overwrite a directory:** choose a new `--output` or `--run-dir`; this protects prior experiment artifacts.
- **Dashboard says no checkpoint is found:** train a model first and enter the directory containing `best_checkpoint.pt` and `summary.json`.
- **CSV upload is rejected:** provide exactly 1280 finite per-unit voltage samples at 6400 Hz in one row or one column; no resampling occurs in the app.

## Existing-data audit

| Location | Finding | Compatibility |
|---|---|---|
| `Dataset/train`, `Dataset/val` | Nine folders of PNG S-Transform images | Historical image baseline only |
| `S transform/` | MATLAB `.m` scripts | Preserve; inspect if a baseline is added |
| `DataSplit.ipynb`, `NewCNN2.ipynb` | Existing notebooks | Preserve; audit before reuse |
| Raw CSV/NPY/NPZ/MAT waveform arrays | None found | Generate raw signals for primary study |

## Why a 1D transformer, not an image ViT?

The research question is whether a model can learn directly from sampled voltage trajectories without requiring an S-Transform, wavelet transform, or image conversion. Multi-scale temporal patches retain physical time and amplitude information such as sag, swell, transient timing, and cycle-scale periodicity. Image features can support a separate baseline, but would answer a different question.

## Limits

This is a monitoring prototype. It is not a certified standard, protective relay, or automatic grid controller. Reported metrics will be saved outputs only; no results are implied by this scaffold.
