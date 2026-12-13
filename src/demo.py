"""Train a reduced LSTM autoencoder and score a deterministic injected-log fixture."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score

from src.logiq import (LogIQConfig, LogIQScorer, generate_sample_logs,
                       make_sequences, train_autoencoder)


def main():
    root = Path(__file__).resolve().parents[1]
    torch = __import__("torch")
    torch.set_num_threads(2)
    logs = generate_sample_logs(900, seed=42)
    (root / "data").mkdir(exist_ok=True)
    logs.to_csv(root / "data" / "sample_logs.csv", index=False)
    sequences, labels, metadata, _ = make_sequences(logs, seq_len=20)
    # A compact one-layer model keeps the CPU demonstration short. The module's
    # defaults retain the original 2-layer, 64-unit encoder/decoder shape.
    model, history = train_autoencoder(sequences, labels, epochs=5, batch_size=64,
        seed=42, hidden=16, embedding=8, layers=1, dropout=0.0)
    config = LogIQConfig(seq_len=20)
    scorer = LogIQScorer(model, config).fit(sequences[~labels], metadata.loc[~labels].reset_index(drop=True))
    scored = scorer.score_batch(sequences, metadata)
    scored["injected_anomaly"] = labels
    results = root / "results"; plots = root / "assets" / "plots"
    results.mkdir(exist_ok=True); plots.mkdir(parents=True, exist_ok=True)
    scored.to_csv(results / "sample-log-analysis.csv", index=False)
    score_threshold = 50.0
    flags = scored.logiq_score >= score_threshold
    summary = {"demo": "deterministic synthetic multi-service logs; reduced LSTM autoencoder",
        "rows": int(len(logs)), "windows": int(len(scored)),
        "injected_anomaly_windows": int(labels.sum()), "flagged_at_score_50": int(flags.sum()),
        "roc_auc": float(roc_auc_score(labels, scored.logiq_score)),
        "precision_at_50": float(precision_score(labels, flags, zero_division=0)),
        "recall_at_50": float(recall_score(labels, flags, zero_division=0)),
        "training_epochs": len(history), "initial_mse": history[0], "final_mse": history[-1],
        "model_scope": "LSTM reconstruction model with normal-only training and 4-signal calibrated score"}
    (results / "demo-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    scored["window_index"] = range(len(scored))
    fig, ax = plt.subplots(figsize=(11, 4.7))
    ax.plot(scored.window_index, scored.logiq_score, color="#55d6be", lw=1.2, label="LSTM LogIQ score")
    ax.scatter(scored.loc[scored.injected_anomaly, "window_index"],
               scored.loc[scored.injected_anomaly, "logiq_score"], s=12,
               color="#ff806e", label="Injected anomalous window", zorder=3)
    ax.axhline(score_threshold, color="#e7b866", ls="--", lw=1, label="Example review threshold")
    ax.set(title="LogIQ · anomaly score across overlapping log windows", ylabel="Calibrated score (0–100)", xlabel="Window index")
    ax.grid(alpha=.18); ax.legend(frameon=False, ncol=3, fontsize=8); fig.tight_layout()
    fig.savefig(plots / "logiq-anomaly-timeline.png", dpi=170, facecolor="#101d24"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.7))
    ax.plot(range(1, len(history) + 1), history, marker="o", color="#55d6be", lw=2)
    ax.set(title="Normal-only LSTM reconstruction training", xlabel="Epoch", ylabel="Mean squared error")
    ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(plots / "logiq-training-loss.png", dpi=170, facecolor="#101d24"); plt.close(fig)
    component_cols = ["component_reconstruction", "component_sequence_surprise", "component_temporal_drift", "component_service_deviation"]
    means = scored.groupby("injected_anomaly")[component_cols].mean().T
    fig, ax = plt.subplots(figsize=(9, 4.7))
    means.rename(columns={False: "Normal windows", True: "Injected anomalous windows"}).plot.bar(ax=ax,
        color=["#6897a1", "#ff806e"])
    ax.set(title="Mean component signals · sample fixture", ylabel="Component value (0–1)", xlabel="")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    fig.savefig(plots / "logiq-component-breakdown.png", dpi=170, facecolor="#101d24"); plt.close(fig)
    severity_counts = scored.severity.value_counts().reindex(["Low", "Medium", "High", "Critical"], fill_value=0)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    colors = ["#55d6be", "#e7b866", "#f09869", "#ff806e"]
    ax.bar(severity_counts.index, severity_counts.values, color=colors)
    ax.set(title="Severity distribution · synthetic window fixture", ylabel="Windows", xlabel="Calibrated severity")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=.16); fig.tight_layout()
    fig.savefig(plots / "logiq-severity-distribution.png", dpi=170, facecolor="#101d24"); plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
