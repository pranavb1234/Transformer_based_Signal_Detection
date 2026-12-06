"""Streamlit monitoring-prototype dashboard for already trained PQD models."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.inference import load_model, predict, validate_waveform
from src.signals import CLASS_NAMES, FS_HZ, generate_sample


@st.cache_resource(show_spinner=False)
def cached_model(run_directory: str):
    return load_model(Path(run_directory))


def read_uploaded_waveform(uploaded_file) -> np.ndarray:
    """Accept one numeric row or column only, without silently resampling data."""

    frame = pd.read_csv(uploaded_file, header=None)
    if frame.shape not in {(1280, 1), (1, 1280)}:
        raise ValueError("CSV must contain exactly one row or one column with 1280 samples.")
    numeric = pd.to_numeric(frame.to_numpy().reshape(-1), errors="coerce")
    return validate_waveform(numeric)


def show_waveform(waveform: np.ndarray, title: str) -> None:
    time_ms = np.arange(len(waveform)) * 1000.0 / FS_HZ
    figure, axis = plt.subplots(figsize=(10, 3))
    axis.plot(time_ms, waveform, linewidth=0.9)
    axis.set(title=title, xlabel="Time (ms)", ylabel="Voltage (p.u.)")
    axis.grid(alpha=0.25)
    st.pyplot(figure, clear_figure=True)


def show_prediction(model, class_names: list[str], waveform: np.ndarray) -> None:
    if model is None:
        st.error("Inference is disabled: select a valid trained run directory. The dashboard will not use random weights.")
        return
    result = predict(model, class_names, waveform)
    st.success(f"Prediction: {result['predicted_class']}")
    first, second = st.columns(2)
    first.metric("Cycle RMS", f"{result['cycle_rms_pu']:.4f} p.u.")
    second.metric("Inference time", f"{result['inference_ms']:.2f} ms")
    st.bar_chart(pd.Series(result["probabilities"], name="Softmax probability"))


def result_rows(artifacts_root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if not artifacts_root.exists():
        return rows
    for metrics_file in artifacts_root.rglob("test_metrics.json"):
        try:
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
            frozen = metrics.get("frozen_run_summary", {})
            rows.append({"run": str(metrics_file.parent), "architecture": frozen.get("architecture"), "seed": frozen.get("seed"), "accuracy": metrics.get("accuracy"), "macro_f1": metrics.get("macro_f1")})
        except (OSError, json.JSONDecodeError):
            continue
    return rows


def main() -> None:
    st.set_page_config(page_title="PQD Transformer Prototype", layout="wide")
    st.title("Power Quality Disturbance Monitoring Prototype")
    st.caption("Research demonstration only — not a protective relay or automatic grid controller.")
    run_directory = st.sidebar.text_input("Trained run directory", "artifacts/camst_smoke")
    try:
        model, class_names, _ = cached_model(run_directory)
        st.sidebar.success("Trained checkpoint loaded")
    except (FileNotFoundError, KeyError, RuntimeError, OSError) as error:
        model, class_names = None, list(CLASS_NAMES)
        st.sidebar.warning(str(error))

    simulator_tab, csv_tab, results_tab = st.tabs(("Simulator", "CSV classification", "Experiment results"))
    with simulator_tab:
        selected_class = st.selectbox("Disturbance", CLASS_NAMES)
        selected_snr = st.selectbox("Noise level", ("clean", 40, 30, 20, 10))
        seed = st.number_input("Simulation seed", min_value=0, value=42, step=1)
        waveform = generate_sample(selected_class, int(seed), None if selected_snr == "clean" else float(selected_snr)).waveform
        show_waveform(waveform, f"Simulated {selected_class} ({selected_snr} dB)")
        show_prediction(model, class_names, waveform)
    with csv_tab:
        st.info("Upload exactly 1280 finite per-unit instantaneous-voltage samples at 6400 Hz (0.2 seconds). Use one numeric row or one numeric column; the app does not resample or infer units.")
        uploaded_file = st.file_uploader("Voltage CSV", type="csv")
        if uploaded_file is not None:
            try:
                waveform = read_uploaded_waveform(uploaded_file)
                show_waveform(waveform, "Uploaded voltage waveform")
                show_prediction(model, class_names, waveform)
            except (ValueError, pd.errors.ParserError) as error:
                st.error(f"Invalid CSV: {error}")
    with results_tab:
        rows = result_rows(Path("artifacts"))
        if not rows:
            st.info("No saved evaluation metrics were found. Train and evaluate a model first; this tab never hardcodes performance.")
        else:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)


if __name__ == "__main__":
    main()
