"""Gradio adapter for LogIQ's fitted LSTM scorer and structured log CSV input."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.logiq import (LogIQConfig, LogIQScorer, generate_sample_logs,
    make_inference_sequences, make_sequences, train_autoencoder)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_LOGS = ROOT / "data" / "sample_logs.csv"


@lru_cache(maxsize=1)
def load_demo_detector():
    """Fit one reduced model on normal windows from a deterministic fixture."""
    torch.set_num_threads(2)
    logs = generate_sample_logs(900, seed=42)
    sequences, labels, metadata, scaler = make_sequences(logs, seq_len=20)
    model, history = train_autoencoder(sequences, labels, epochs=3, batch_size=64,
        seed=42, hidden=16, embedding=8, layers=1, dropout=0.0)
    scorer = LogIQScorer(model, LogIQConfig(seq_len=20)).fit(
        sequences[~labels], metadata.loc[~labels].reset_index(drop=True))
    return scorer, scaler, history


def analyze_uploaded_logs(file_path: str | None, threshold: float):
    scorer, scaler, _ = load_demo_detector()
    logs = pd.read_csv(file_path) if file_path else generate_sample_logs(900, seed=42)
    sequences, metadata, labels = make_inference_sequences(logs, scaler, seq_len=20)
    scores = scorer.score_batch(sequences, metadata)
    scores["review_flag"] = scores.logiq_score >= float(threshold)
    summary = {"input_records": len(logs), "windows_scored": len(scores),
               "flagged_windows": int(scores.review_flag.sum()), "threshold": float(threshold),
               "method": "normal-only LSTM autoencoder + four calibrated signals",
               "training_baseline": "seeded synthetic multi-service logs"}
    if labels is not None and len(set(labels.tolist())) > 1:
        summary["fixture_roc_auc"] = float(roc_auc_score(labels, scores.logiq_score))
        summary["label_note"] = "Computed only when the input contains the fixture anomaly_flag label."
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(scores.window_start, scores.logiq_score, color="#167f72", lw=1.15, label="LSTM LogIQ score")
    flagged = scores.review_flag
    ax.scatter(scores.loc[flagged, "window_start"], scores.loc[flagged, "logiq_score"],
               color="#d65f4b", s=12, label="Above threshold")
    ax.axhline(float(threshold), color="#b38b42", ls="--", label="Review threshold")
    ax.set(xlabel="Overlapping window index", ylabel="Score (0–100)", title="LSTM score timeline")
    ax.grid(alpha=.2); ax.legend(frameon=False); fig.tight_layout()
    return scores, fig, summary


def build_demo():
    sample = str(SAMPLE_LOGS) if SAMPLE_LOGS.exists() else None
    with gr.Blocks(title="LogIQ · Log Anomaly Intelligence") as demo:
        gr.Markdown("# LogIQ\nUpload a CSV of structured service logs or use the generated fixture. The app fits a small normal-only LSTM model once, then scores windows against that baseline.")
        with gr.Row():
            log_file = gr.File(label="Optional log CSV", file_types=[".csv"], type="filepath", value=sample)
            threshold = gr.Slider(0, 100, value=50, step=1, label="Review threshold")
            run = gr.Button("Score log windows", variant="primary")
        summary = gr.JSON(label="Inference summary")
        timeline = gr.Plot(label="Anomaly score timeline")
        table = gr.Dataframe(label="Window scores and four signal components", interactive=False)
        run.click(analyze_uploaded_logs, [log_file, threshold], [table, timeline, summary])
        gr.Markdown("This demo fits its baseline on synthetic logs. Scores on uploaded real logs are out-of-distribution unless the model is retrained and calibrated on representative normal service data.")
    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="127.0.0.1", server_port=7860, share=False)
