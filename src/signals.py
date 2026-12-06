"""Deterministic synthetic power-quality disturbance waveform generation.

Signals are instantaneous per-unit voltages.  A generated parent is clean apart
from deliberately small measurement nuisances (phase, frequency, DC offset, and
gain); :func:`add_gaussian_noise` creates a distinct noisy derivative.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

ClassName = Literal[
    "Normal",
    "Sag",
    "Swell",
    "Interruption",
    "Harmonics",
    "Flicker",
    "OscillatoryTransient",
    "SagHarmonics",
    "SwellHarmonics",
]

CLASS_NAMES: tuple[ClassName, ...] = (
    "Normal",
    "Sag",
    "Swell",
    "Interruption",
    "Harmonics",
    "Flicker",
    "OscillatoryTransient",
    "SagHarmonics",
    "SwellHarmonics",
)
FS_HZ = 6400
F0_HZ = 50.0
WINDOW_SAMPLES = 1280
SAMPLES_PER_CYCLE = 128
NOMINAL_RMS_PU = 1 / np.sqrt(2)


@dataclass(frozen=True)
class SignalSample:
    """One clean parent waveform and the parameters used to create it."""

    waveform: NDArray[np.float32]
    metadata: dict[str, Any]


def cycle_rms(x: NDArray[np.floating[Any]]) -> float:
    """Return RMS voltage for any supplied window; no amplitude normalization."""

    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def _event_bounds(rng: np.random.Generator) -> tuple[int, int]:
    """Choose a one-to-six-cycle event fully visible inside the 10-cycle window."""

    duration = int(rng.integers(SAMPLES_PER_CYCLE, 6 * SAMPLES_PER_CYCLE + 1))
    start = int(rng.integers(SAMPLES_PER_CYCLE // 2, WINDOW_SAMPLES - duration + 1))
    return start, start + duration


def _base_signal(
    rng: np.random.Generator, frequency_range_hz: tuple[float, float] = (49.8, 50.2)
) -> tuple[NDArray[np.float64], dict[str, float]]:
    """Build common non-label-defining acquisition variation for every class."""

    frequency_hz = float(rng.uniform(*frequency_range_hz))
    phase_rad = float(rng.uniform(0.0, 2.0 * np.pi))
    dc_offset_pu = float(rng.uniform(-0.02, 0.02))
    gain = float(rng.uniform(0.98, 1.02))
    time_s = np.arange(WINDOW_SAMPLES, dtype=np.float64) / FS_HZ
    sine = np.sin(2.0 * np.pi * frequency_hz * time_s + phase_rad)
    return gain * sine + dc_offset_pu, {
        "frequency_hz": frequency_hz,
        "phase_rad": phase_rad,
        "dc_offset_pu": dc_offset_pu,
        "gain": gain,
    }


def _harmonic_waveform(
    time_s: NDArray[np.float64], frequency_hz: float, phase_rad: float, rng: np.random.Generator
) -> tuple[NDArray[np.float64], dict[str, float]]:
    """Generate a fundamental plus independently phased third, fifth, seventh harmonics."""

    waveform = np.sin(2.0 * np.pi * frequency_hz * time_s + phase_rad)
    parameters: dict[str, float] = {}
    for order in (3, 5, 7):
        amplitude = float(rng.uniform(0.02, 0.15))
        harmonic_phase = float(rng.uniform(0.0, 2.0 * np.pi))
        waveform += amplitude * np.sin(2.0 * np.pi * order * frequency_hz * time_s + harmonic_phase)
        parameters[f"harmonic_{order}_amplitude"] = amplitude
        parameters[f"harmonic_{order}_phase_rad"] = harmonic_phase
    return waveform, parameters


def generate_clean(
    label: ClassName, rng: np.random.Generator, frequency_range_hz: tuple[float, float] = (49.8, 50.2)
) -> SignalSample:
    """Generate one clean parent waveform for a valid mutually exclusive label.

    The returned data is float32 but calculations are float64 until the final
    conversion.  ``rng`` is supplied by the caller to make dataset construction
    reproducible and to avoid hidden global random state.
    """

    if label not in CLASS_NAMES:
        raise ValueError(f"Unknown class {label!r}; choose one of {CLASS_NAMES}.")

    base, nuisance = _base_signal(rng, frequency_range_hz)
    time_s = np.arange(WINDOW_SAMPLES, dtype=np.float64) / FS_HZ
    metadata: dict[str, Any] = {"class_name": label, **nuisance, "event_start": None, "event_end": None}
    waveform = base.copy()

    if label in {"Sag", "Swell", "Interruption", "SagHarmonics", "SwellHarmonics"}:
        start, end = _event_bounds(rng)
        event = np.zeros(WINDOW_SAMPLES, dtype=bool)
        event[start:end] = True
        metadata.update({"event_start": start, "event_end": end})

        if label == "Interruption":
            depth = float(rng.uniform(0.92, 1.0))
            envelope = np.where(event, 1.0 - depth, 1.0)
            waveform = base * envelope
            metadata["depth"] = depth
        elif label in {"Sag", "SagHarmonics"}:
            depth = float(rng.uniform(0.1, 0.8))
            envelope = np.where(event, 1.0 - depth, 1.0)
            metadata["depth"] = depth
            waveform = base * envelope
        else:
            depth = float(rng.uniform(0.1, 0.7))
            envelope = np.where(event, 1.0 + depth, 1.0)
            metadata["depth"] = depth
            waveform = base * envelope

        if label in {"SagHarmonics", "SwellHarmonics"}:
            harmonic, harmonic_parameters = _harmonic_waveform(
                time_s, nuisance["frequency_hz"], nuisance["phase_rad"], rng
            )
            # Apply the same small gain/offset after the composite waveform is formed.
            waveform = (harmonic * envelope * nuisance["gain"]) + nuisance["dc_offset_pu"]
            metadata.update(harmonic_parameters)

    elif label == "Harmonics":
        harmonic, harmonic_parameters = _harmonic_waveform(time_s, nuisance["frequency_hz"], nuisance["phase_rad"], rng)
        waveform = harmonic * nuisance["gain"] + nuisance["dc_offset_pu"]
        metadata.update(harmonic_parameters)

    elif label == "Flicker":
        modulation_index = float(rng.uniform(0.05, 0.15))
        modulation_frequency_hz = float(rng.uniform(5.0, 20.0))
        modulation_phase_rad = float(rng.uniform(0.0, 2.0 * np.pi))
        envelope = 1.0 + modulation_index * np.sin(2.0 * np.pi * modulation_frequency_hz * time_s + modulation_phase_rad)
        waveform = base * envelope
        metadata.update(
            {
                "modulation_index": modulation_index,
                "modulation_frequency_hz": modulation_frequency_hz,
                "modulation_phase_rad": modulation_phase_rad,
            }
        )

    elif label == "OscillatoryTransient":
        start = int(rng.integers(SAMPLES_PER_CYCLE // 2, WINDOW_SAMPLES - SAMPLES_PER_CYCLE))
        transient_amplitude = float(rng.uniform(0.15, 0.8))
        decay_s = float(rng.uniform(0.002, 0.015))
        transient_frequency_hz = float(rng.uniform(300.0, 2000.0))
        elapsed_s = time_s - time_s[start]
        active = elapsed_s >= 0.0
        transient = np.zeros_like(time_s)
        transient[active] = transient_amplitude * np.exp(-elapsed_s[active] / decay_s) * np.sin(
            2.0 * np.pi * transient_frequency_hz * elapsed_s[active]
        )
        waveform = base + transient
        metadata.update(
            {
                "event_start": start,
                "event_end": WINDOW_SAMPLES,
                "transient_amplitude": transient_amplitude,
                "decay_s": decay_s,
                "transient_frequency_hz": transient_frequency_hz,
            }
        )

    metadata["clean_rms_pu"] = cycle_rms(waveform)
    return SignalSample(waveform=np.asarray(waveform, dtype=np.float32), metadata=metadata)


def add_gaussian_noise(
    clean: NDArray[np.floating[Any]], snr_db: float, rng: np.random.Generator
) -> tuple[NDArray[np.float32], float]:
    """Create a noise derivative using signal power / 10^(SNR/10).

    Returns the noisy waveform and the measured SNR in dB.  Calling this after
    ``generate_clean`` keeps the parent signal unchanged for split-safe variants.
    """

    if not np.isfinite(snr_db):
        raise ValueError("snr_db must be finite.")
    signal_power = float(np.mean(np.square(clean, dtype=np.float64)))
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=clean.shape)
    noisy = np.asarray(clean + noise, dtype=np.float32)
    measured_noise_power = float(np.mean(np.square(noise, dtype=np.float64)))
    measured_snr_db = 10.0 * np.log10(signal_power / measured_noise_power)
    return noisy, float(measured_snr_db)


def generate_sample(label: ClassName, seed: int, snr_db: float | None = None) -> SignalSample:
    """Convenience API for deterministic clean or noisy waveform generation."""

    rng = np.random.default_rng(seed)
    sample = generate_clean(label, rng)
    if snr_db is None:
        return sample
    waveform, measured_snr_db = add_gaussian_noise(sample.waveform, snr_db, rng)
    metadata = {**sample.metadata, "target_snr_db": snr_db, "measured_snr_db": measured_snr_db}
    return SignalSample(waveform=waveform, metadata=metadata)


def plot_clean_examples(output_path: Path, seed: int = 42) -> None:
    """Save one labeled, clean waveform per class and shade finite event intervals."""

    figure, axes = plt.subplots(3, 3, figsize=(15, 9), sharex=True)
    time_ms = np.arange(WINDOW_SAMPLES) * 1000.0 / FS_HZ
    seed_sequence = np.random.SeedSequence(seed).spawn(len(CLASS_NAMES))
    for axis, label, child_seed in zip(axes.flat, CLASS_NAMES, seed_sequence, strict=True):
        sample = generate_clean(label, np.random.default_rng(child_seed))
        axis.plot(time_ms, sample.waveform, linewidth=0.8)
        start, end = sample.metadata["event_start"], sample.metadata["event_end"]
        if start is not None and end is not None:
            axis.axvspan(time_ms[start], time_ms[min(end, WINDOW_SAMPLES - 1)], color="tab:orange", alpha=0.15, label="event")
        axis.set_title(label)
        axis.set_xlabel("Time (ms)")
        axis.set_ylabel("Voltage (p.u.)")
        axis.grid(alpha=0.25)
    figure.suptitle("Clean simulated power-quality disturbance waveforms")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate labeled clean PQD waveform examples.")
    parser.add_argument("--plot", type=Path, default=Path("reports/waveform_examples.png"), help="Output figure path.")
    parser.add_argument("--seed", type=int, default=42, help="Root seed for plotted examples.")
    arguments = parser.parse_args()
    plot_clean_examples(arguments.plot, arguments.seed)
    print(f"Saved clean waveform examples to {arguments.plot}")


if __name__ == "__main__":
    main()
