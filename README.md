# Transformer-based Signal Detection

An understandable, reproducible research prototype for classifying power-quality disturbances directly from sampled voltage waveforms. The primary model will be a 1D, ViT-inspired temporal transformer (CAMST), not an image ViT or a protective-relay controller.

## Current status

Checkpoint 0 is complete: repository setup and data compatibility audit only. No model, dataset generator, or training workflow has been implemented yet.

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
python -m src.dataset --help
python -m src.train --help
python -m src.evaluate --help
streamlit run app.py
pytest
```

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
