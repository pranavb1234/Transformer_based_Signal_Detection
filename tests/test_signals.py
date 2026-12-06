"""Tests for electrical waveform construction; FFT is diagnostic only."""

import numpy as np
import pytest

from src.signals import CLASS_NAMES, FS_HZ, WINDOW_SAMPLES, add_gaussian_noise, cycle_rms, generate_sample


@pytest.mark.parametrize("label", CLASS_NAMES)
def test_generated_waveforms_are_finite_float32_and_expected_length(label: str) -> None:
    sample = generate_sample(label, seed=42)
    assert sample.waveform.shape == (WINDOW_SAMPLES,)
    assert sample.waveform.dtype == np.float32
    assert np.isfinite(sample.waveform).all()


@pytest.mark.parametrize("label", CLASS_NAMES)
def test_generation_is_deterministic_for_a_seed(label: str) -> None:
    first = generate_sample(label, seed=43, snr_db=30.0)
    second = generate_sample(label, seed=43, snr_db=30.0)
    np.testing.assert_array_equal(first.waveform, second.waveform)
    assert first.metadata == second.metadata


@pytest.mark.parametrize("label", ("Sag", "Swell", "Interruption", "SagHarmonics", "SwellHarmonics", "OscillatoryTransient"))
def test_events_stay_inside_the_window(label: str) -> None:
    sample = generate_sample(label, seed=44)
    start, end = sample.metadata["event_start"], sample.metadata["event_end"]
    assert 0 <= start < end <= WINDOW_SAMPLES


@pytest.mark.parametrize("label,relation", (("Sag", "lower"), ("Swell", "higher"), ("Interruption", "lower")))
def test_event_rms_has_the_expected_ordering(label: str, relation: str) -> None:
    sample = generate_sample(label, seed=42)
    start, end = sample.metadata["event_start"], sample.metadata["event_end"]
    event_rms = cycle_rms(sample.waveform[start:end])
    outside = np.concatenate((sample.waveform[:start], sample.waveform[end:]))
    outside_rms = cycle_rms(outside)
    if relation == "lower":
        assert event_rms < outside_rms
    else:
        assert event_rms > outside_rms


def test_harmonic_signal_has_energy_at_harmonic_frequencies() -> None:
    sample = generate_sample("Harmonics", seed=42)
    frequencies = np.fft.rfftfreq(WINDOW_SAMPLES, d=1.0 / FS_HZ)
    spectrum = np.abs(np.fft.rfft(sample.waveform - np.mean(sample.waveform)))
    for harmonic in (3, 5, 7):
        target = harmonic * sample.metadata["frequency_hz"]
        nearby = (frequencies >= target - 5.0) & (frequencies <= target + 5.0)
        assert spectrum[nearby].max() > 1.0


def test_noise_snr_is_close_to_requested_value() -> None:
    clean = generate_sample("Normal", seed=42).waveform
    _, measured_snr_db = add_gaussian_noise(clean, 30.0, np.random.default_rng(44))
    assert measured_snr_db == pytest.approx(30.0, abs=0.6)
