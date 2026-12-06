# Viva guide

## One-minute overview

This project classifies one 0.2-second, 50 Hz nominal voltage window from its 1280 raw instantaneous per-unit samples. The primary model is CAMST: a multi-scale temporal transformer. It uses raw 16-, 64-, and 128-sample patches instead of converting the waveform to an S-Transform image. The project also provides a plain transformer, compact 1D CNN, and DWT+SVM only as controlled baselines.

## Architecture

```text
Voltage [B, 1280]
  ├─ P=16  → 80 patches → Linear(16,64)  ┐
  ├─ P=64  → 20 patches → Linear(64,64)  ├─ scale + sinusoidal positions
  └─ P=128 → 10 patches → Linear(128,64) ┘
CLS token + 110 patch tokens = [B, 111, 64]
  → 3 pre-norm transformer blocks, 4 heads, FFN 128
  → LayerNorm(CLS) → Linear(64,9) logits
```

Each attention head receives an additive bias: a nominal-cycle cosine term plus a learned distance penalty. The bias is zero whenever CLS participates. It is a prior for approximate 50 Hz cycle alignment; it does not measure actual phase or frequency.

## Questions and concise answers

**Why raw waveforms instead of S-Transform images?** Raw samples retain amplitude and timing directly, and let the project test whether a temporal transformer can learn without mandatory image conversion. The previous image dataset is retained only as historical material.

**Why not normalize each window?** Peak normalization or z-scoring would remove magnitude evidence needed to distinguish sag, swell, and interruption. Cycle RMS is measured but not used to independently rescale the waveform.

**Why split by parent ID before noise?** A clean parent and its clean/30/40 dB variants are highly related. Keeping them in different splits would leak signal identity and overstate generalization.

**Why validation macro-F1?** It weights all classes equally, rather than allowing frequent or easy classes to dominate model selection. The test split is not used to choose epochs, hyperparameters, or variants.

**What do the ablations answer?** Plain → multi-scale/no-bias tests representation scale; no-bias → distance tests locality; distance → full tests the nominal-cycle term. They must use the same frozen data split and be compared across the same seeds.

**What are the main limitations?** Data is synthetic, the 0.2-second window can underrepresent slow flicker, nominal-frequency bias may degrade under frequency shift, and no external field-data validation or measured results exist yet.

## Demonstration sequence

1. Generate the smoke dataset and show its split manifest.
2. Plot the nine clean waveform classes.
3. Run the eight-record overfit check, then a short smoke run.
4. Show saved checkpoint, learning curves, and validation macro-F1 logs.
5. Evaluate only after freezing the run; show per-class F1, confusion matrix, SNR/frequency stress, and latency files.
6. Launch the dashboard and show simulation, valid CSV inference, and malformed-CSV rejection.

Do not claim an accuracy, latency, external-validation result, or standards certification until the corresponding saved output exists.
