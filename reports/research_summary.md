# Research summary and external-validation audit

## Scope and status

This repository implements a research prototype for nine-class power-quality disturbance (PQD) classification from raw instantaneous voltage windows. It is a monitoring demonstration, not a protective relay, automatic controller, standards-conformance claim, or publication.

As of 2026-12-06, no Python interpreter was available in the project environment. Therefore the simulator, dataset builder, training code, baselines, evaluation tools, and dashboard are implemented but unexecuted. There are no measured accuracy, robustness, latency, ablation, or external-validation results to report.

## Primary data and model protocol

The primary experiment uses generated float32, 1280-sample per-unit voltage windows at 6400 Hz (ten nominal 50 Hz cycles). The nine mutually exclusive labels are Normal, Sag, Swell, Interruption, Harmonics, Flicker, Oscillatory transient, Sag + harmonics, and Swell + harmonics. Clean parent IDs are assigned to train/validation/test before clean, 30 dB, and 40 dB derivatives are created. This avoids leakage from noise variants of one parent across splits.

The primary classifier is CAMST, a one-dimensional multi-scale temporal transformer. It consumes raw voltage values using 16-, 64-, and 128-sample patches; it does not require CNN, DWT, FFT, S-Transform, or image conversion. The nominal-cycle attention term is a positional prior, not a true phase estimator or physics-constrained loss. A plain temporal transformer, compact 1D CNN, and DWT+RBF-SVM are comparison baselines only.

IEEE 1159 describes sag, swell, and interruption in RMS magnitude/duration terms and treats waveform distortion and voltage fluctuation as different categories. The simplified signal ranges in this prototype are experimental choices rather than a standards implementation. [IEEE Std 1159-2009](https://storage.googleapis.com/wzukusers/user-34711910/documents/5ddc04136d89epbFaA5D/IEEE%20Std%201159%202009%20Recommended%20practice%20for%20monitoring.pdf#page=87)

## Existing local material

The preserved `Dataset/train` and `Dataset/val` folders contain nine folders of PNG S-Transform images. They are unsuitable as raw CAMST inputs because pixel images do not establish the original instantaneous samples, units, timing, or sampling rate. Their labels also include `PeriodicNotch` and `ImpulsiveTransients`, rather than the two combined-event labels of the primary study.

`S transform/model_power_quality_disturbances.m` is useful as a historical simulator reference: it explicitly builds normal, sag, swell, interruption, harmonics, transient, combined sag/swell-harmonics, and flicker examples. However, it uses a 0.1 ms interval (10 kHz), 0.4-second windows, fixed illustrative parameters, and no dataset manifest or verified train/test parent grouping. It is therefore not an external validation set. The local S-Transform source distribution includes a BSD-style license notice in `S transform/license.txt`; its authorship/redistribution terms must be preserved if code is reused.

## Public-data compatibility audit

### Candidate 1: Harvard Dataverse — not used

The [Power Quality Disturbances Dataset of Single and Combined Disturbances](https://doi.org/10.7910/DVN/PC44W4) identifies 7,500 signals with 1,000 samples and labels, but the waveform files are marked restricted/request-access. Its published page states a CC0 dataset license, but access, exact units, and a resampling policy would need verification before use. Its 1,000-sample records also do not match the fixed 1,280-sample CAMST contract. No request was made and no data was downloaded; no result is reported.

### Candidate 2: Zenodo composite dataset — not used

The [Composite Power Quality Disturbance Dataset](https://zenodo.org/records/22816322) reports synthetic ten-cycle records sampled at 10 kHz and ten classes. Although its provenance is clearer, both sampling rate and taxonomy differ from this study. It may be appropriate for a separately documented domain-shift experiment after label/unit/file-format review, not for silent substitution into the primary data protocol.

### Candidate 3: raw fault recordings — not compatible with this taxonomy

The [PROTECT-90 dataset](https://zenodo.org/records/21109169) provides raw 6.4 kHz high-voltage fault waveforms. Its sampling rate is attractive, but fault-event labels are not the nine PQD categories used here. It must not be presented as PQD external validation without an independently verified label mapping.

## External-validation conclusion

No compatible external dataset has been obtained or evaluated. In particular, this project has **not** validated CAMST on field data, Simulink exports, or the local image folders. Any future external evaluation must preserve the received records, document provenance/license/units/sampling, apply anti-aliased resampling only when justified, freeze the trained model before testing, and report the external domain shift separately from the primary synthetic held-out test.

## Planned evidence and limitations

When the environment is runnable, the documented sequence is: generate a smoke dataset; run simulator and split tests; perform tiny-batch and smoke training; freeze selected configurations; evaluate held-out parents; then report noise/frequency stress and paired multi-seed ablations. The 0.2-second window may only partially expose slow flicker. Synthetic data cannot establish field generalization, and nominal-cycle bias may degrade under frequency shift. These are study limitations, not post-hoc explanations of results.
