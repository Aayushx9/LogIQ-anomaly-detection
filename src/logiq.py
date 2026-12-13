"""LogIQ: reproducible multi-service log simulation and anomaly analysis.

The original project uses a normal-only LSTM sequence autoencoder plus a
four-component score.  The LSTM architecture and training routine below keep
that method available; a robust, transparent CPU baseline makes the bundled
sample workflow executable without model downloads.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

LEVELS = {"DEBUG": 0, "INFO": 1, "WARNING": 2, "ERROR": 3, "CRITICAL": 4}
SERVICE_ID = {"api-gateway": 0, "order-processor": 1, "data-store": 2}
FEATURES = ["latency_ms", "error_flag", "payload_size", "log_level_enc", "inter_arrival"]


@dataclass(frozen=True)
class LogIQConfig:
    seq_len: int = 20
    hidden_dim: int = 64
    embedding_dim: int = 32
    num_layers: int = 2
    dropout: float = 0.2
    alpha: float = 0.35
    beta: float = 0.25
    gamma: float = 0.20
    delta: float = 0.20
    seed: int = 42

    def __post_init__(self) -> None:
        if self.seq_len < 2:
            raise ValueError("seq_len must be at least 2")
        if not np.isclose(self.alpha + self.beta + self.gamma + self.delta, 1.0):
            raise ValueError("LogIQ component weights must sum to 1")


def generate_sample_logs(n_logs: int = 900, seed: int = 42) -> pd.DataFrame:
    """Generate deterministic service logs with explicitly injected bursts."""
    if n_logs < 80:
        raise ValueError("n_logs must be at least 80 to include a useful normal baseline")
    rng = np.random.default_rng(seed)
    names = np.array(list(SERVICE_ID))
    services = rng.choice(names, size=n_logs, p=[0.60, 0.25, 0.15])
    means = {"api-gateway": 18.0, "order-processor": 95.0, "data-store": 10.0}
    scales = {"api-gateway": 4.0, "order-processor": 18.0, "data-store": 3.0}
    latency = np.array([max(1.0, rng.normal(means[s], scales[s])) for s in services])
    payload = rng.integers(128, 2049, size=n_logs).astype(float)
    status = rng.choice([200, 201, 400, 500], size=n_logs, p=[0.88, 0.04, 0.05, 0.03])
    anomaly_type = np.full(n_logs, "none", dtype=object)
    # Separated bursts reproduce the multi-service anomaly injector concept.
    starts = [int(n_logs * f) for f in (0.24, 0.51, 0.76)]
    for j, start in enumerate(starts):
        end = min(n_logs, start + max(7, n_logs // 55))
        if j == 0:
            latency[start:end] *= 7.0
            anomaly_type[start:end] = "latency_spike"
        elif j == 1:
            status[start:end] = 503
            latency[start:end] *= 1.7
            anomaly_type[start:end] = "error_burst"
        else:
            payload[start:end] *= 9.0
            anomaly_type[start:end] = "payload_anomaly"
    level = np.where(status >= 500, "ERROR", np.where(status >= 400, "WARNING", "INFO"))
    level[np.isin(anomaly_type, ["latency_spike", "payload_anomaly"])] = "WARNING"
    start_time = pd.Timestamp("2025-01-01T00:00:00Z")
    return pd.DataFrame({
        "timestamp": start_time + pd.to_timedelta(np.arange(n_logs), unit="s"),
        "service_name": services,
        "latency_ms": np.round(latency, 2),
        "status_code": status,
        "payload_size": payload.astype(int),
        "log_level": level,
        "anomaly_flag": anomaly_type != "none",
        "anomaly_type": anomaly_type,
    })


def prepare_features(logs: pd.DataFrame) -> pd.DataFrame:
    """Derive the same numeric signals used by the original LogIQ preprocessor."""
    required = {"timestamp", "latency_ms", "status_code", "payload_size", "log_level"}
    missing = required - set(logs.columns)
    if missing:
        raise ValueError(f"Missing required log fields: {', '.join(sorted(missing))}")
    frame = logs.copy()
    ts = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    if ts.isna().any():
        raise ValueError("timestamp contains invalid values")
    frame["error_flag"] = (pd.to_numeric(frame["status_code"], errors="coerce") >= 400).astype(float)
    frame["log_level_enc"] = frame["log_level"].map(LEVELS).fillna(1).astype(float)
    frame["payload_size"] = pd.to_numeric(frame["payload_size"], errors="coerce").fillna(0)
    frame["latency_ms"] = pd.to_numeric(frame["latency_ms"], errors="coerce").fillna(0)
    frame["inter_arrival"] = np.log1p(ts.diff().dt.total_seconds().fillna(0).clip(lower=0))
    return frame


def make_sequences(logs: pd.DataFrame, seq_len: int = 20) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, MinMaxScaler]:
    """Fit a normal-only scaler and build overlapping LSTM windows."""
    if seq_len < 2 or len(logs) < seq_len:
        raise ValueError("Need at least seq_len rows and seq_len >= 2")
    frame = prepare_features(logs)
    normal = ~frame.get("anomaly_flag", pd.Series(False, index=frame.index)).astype(bool)
    scaler = MinMaxScaler().fit(frame.loc[normal, FEATURES])
    x = scaler.transform(frame[FEATURES]).astype(np.float32)
    sequences, labels, meta = [], [], []
    for start in range(len(frame) - seq_len + 1):
        end = start + seq_len
        window = frame.iloc[start:end]
        sequences.append(x[start:end])
        labels.append(bool(window.get("anomaly_flag", pd.Series(False, index=window.index)).any()))
        meta.append({"window_start": start, "t_start": window.timestamp.iloc[0],
                     "t_end": window.timestamp.iloc[-1],
                     "service_name": window.service_name.mode().iloc[0] if "service_name" in window else "unknown",
                     "mean_latency": float(window.latency_ms.mean())})
    return np.stack(sequences), np.asarray(labels), pd.DataFrame(meta), scaler


def make_inference_sequences(logs: pd.DataFrame, scaler: MinMaxScaler,
                             seq_len: int = 20) -> tuple[np.ndarray, pd.DataFrame, np.ndarray | None]:
    """Transform new logs with a fitted training scaler; never refit on the request."""
    if seq_len < 2 or len(logs) < seq_len:
        raise ValueError(f"Need at least {seq_len} log rows to form an inference window")
    frame = logs.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    if frame.timestamp.isna().any():
        raise ValueError("timestamp contains invalid values")
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    frame = prepare_features(frame)
    scaled = scaler.transform(frame[FEATURES]).astype(np.float32)
    labels = frame["anomaly_flag"].astype(bool).to_numpy() if "anomaly_flag" in frame else None
    sequences, metadata = [], []
    service_map = SERVICE_ID
    for start in range(len(frame) - seq_len + 1):
        stop = start + seq_len
        window = frame.iloc[start:stop]
        service = str(window.service_name.mode().iloc[0]) if "service_name" in window else "unknown"
        metadata.append({"window_start": start, "t_start": window.timestamp.iloc[0],
                         "t_end": window.timestamp.iloc[-1], "service_name": service,
                         "service_id": service_map.get(service, 0),
                         "mean_latency": float(window.latency_ms.mean())})
        sequences.append(scaled[start:stop])
    window_labels = None if labels is None else np.asarray([
        bool(labels[start:start + seq_len].any()) for start in range(len(frame) - seq_len + 1)])
    return np.stack(sequences), pd.DataFrame(metadata), window_labels


def score_robust_baseline(logs: pd.DataFrame, window: int = 25) -> pd.DataFrame:
    """A transparent, no-training baseline for inspection; not the LSTM score."""
    frame = prepare_features(logs)
    # Service-specific robust baselines avoid treating a naturally slower
    # datastore as anomalous relative to an API gateway.
    latency_log = np.log1p(frame.latency_ms.clip(lower=0))
    latency_signal = pd.Series(0.0, index=frame.index)
    payload_log = np.log1p(frame.payload_size)
    payload_signal = pd.Series(0.0, index=frame.index)
    groups = frame.service_name.astype(str) if "service_name" in frame else pd.Series("all", index=frame.index)
    for _, indices in groups.groupby(groups).groups.items():
        lat = latency_log.loc[indices]
        lat_median = float(lat.median())
        lat_mad = float((lat - lat_median).abs().median())
        latency_signal.loc[indices] = ((lat - lat_median).abs() / (1.4826 * lat_mad + 0.15)).clip(0, 5) / 5
        payload = payload_log.loc[indices]
        payload_median = float(payload.median())
        payload_mad = float((payload - payload_median).abs().median())
        payload_signal.loc[indices] = ((payload - payload_median).abs() / (1.4826 * payload_mad + 0.20)).clip(0, 5) / 5
    error_signal = frame.error_flag.clip(0, 1)
    level_signal = frame.log_level_enc / 4
    # These are descriptive rule-based signals, separate from the model's four components.
    frame["baseline_score"] = (0.40 * latency_signal + 0.28 * error_signal + 0.28 * payload_signal + 0.04 * level_signal) * 100
    frame["baseline_flag"] = frame.baseline_score >= 25
    frame["baseline_severity"] = pd.cut(frame.baseline_score, [-1, 20, 38, 62, 100],
        labels=["Low", "Medium", "High", "Critical"]).astype(str)
    return frame


try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - optional dependency
    torch = None
    nn = None


if nn is not None:
    class LSTMAutoencoder(nn.Module):
        """Encoder/bottleneck/decoder architecture from the original LogIQ notebook."""
        def __init__(self, n_features: int, seq_len: int = 20, hidden: int = 64,
                     embedding: int = 32, layers: int = 2, dropout: float = 0.2):
            super().__init__()
            self.seq_len = seq_len
            self.encoder = nn.LSTM(n_features, hidden, layers, batch_first=True,
                                   dropout=dropout if layers > 1 else 0.0)
            self.to_embedding = nn.Linear(hidden, embedding)
            self.from_embedding = nn.Linear(embedding, hidden)
            self.decoder = nn.LSTM(hidden, hidden, layers, batch_first=True,
                                   dropout=dropout if layers > 1 else 0.0)
            self.output = nn.Linear(hidden, n_features)

        def forward(self, x):
            _, (h, _) = self.encoder(x)
            embedding = self.to_embedding(h[-1])
            repeated = self.from_embedding(embedding).unsqueeze(1).repeat(1, self.seq_len, 1)
            decoded, _ = self.decoder(repeated)
            return self.output(decoded), embedding

    def train_autoencoder(sequences: np.ndarray, labels: np.ndarray, epochs: int = 4,
                          batch_size: int = 64, seed: int = 42, hidden: int = 64,
                          embedding: int = 32, layers: int = 2, dropout: float = 0.2):
        """Train on normal windows only, matching the project's semi-supervised setup."""
        if epochs < 1:
            raise ValueError("epochs must be positive")
        torch.manual_seed(seed)
        model = LSTMAutoencoder(sequences.shape[-1], sequences.shape[1], hidden,
                                embedding, layers, dropout)
        normal = torch.as_tensor(sequences[~labels], dtype=torch.float32)
        if len(normal) == 0:
            raise ValueError("No normal windows available for training")
        loader = torch.utils.data.DataLoader(normal, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        history = []
        for _ in range(epochs):
            model.train(); losses = []
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                reconstruction, _ = model(batch)
                loss = torch.mean((reconstruction - batch) ** 2)
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step(); losses.append(float(loss.detach()))
            history.append(float(np.mean(losses)))
        return model, history
else:
    class LSTMAutoencoder:  # pragma: no cover - exercised when torch is absent
        def __init__(self, *args: Any, **kwargs: Any):
            raise ImportError("Install the 'torch' dependency to use the LogIQ LSTM autoencoder")

    def train_autoencoder(*args: Any, **kwargs: Any):  # pragma: no cover
        raise ImportError("Install the 'torch' dependency to train the LogIQ LSTM autoencoder")


def lstm_reconstruction_scores(model, sequences: np.ndarray) -> np.ndarray:
    """Return per-window reconstruction MSE from a fitted LSTM autoencoder."""
    if torch is None:
        raise ImportError("Install torch to score LSTM reconstruction errors")
    model.eval()
    with torch.no_grad():
        x = torch.as_tensor(sequences, dtype=torch.float32)
        reconstruction, _ = model(x)
        return ((x - reconstruction) ** 2).mean(dim=(1, 2)).cpu().numpy()


class LogIQScorer:
    """Normal-calibrated four-signal LogIQ score from the original notebook.

    The score combines reconstruction error, embedding surprise, temporal
    deviation and service-context deviation.  Fit only on normal windows.
    """
    def __init__(self, model, config: LogIQConfig | None = None):
        if torch is None:
            raise ImportError("Install torch to use the LSTM-based four-signal scorer")
        self.model = model
        self.config = config or LogIQConfig()
        self.fitted = False

    @staticmethod
    def _durations(meta: pd.DataFrame) -> np.ndarray:
        start = pd.to_datetime(meta.t_start, utc=True, errors="coerce")
        end = pd.to_datetime(meta.t_end, utc=True, errors="coerce")
        return (end - start).dt.total_seconds().to_numpy(dtype=float)

    def _components(self, reconstruction_error: np.ndarray, embeddings: np.ndarray,
                    metadata: pd.DataFrame) -> dict[str, np.ndarray]:
        re_signal = np.clip((reconstruction_error - self.re_mean) / (self.re_std * 5), 0, 1)
        mean_z = np.abs((embeddings - self.embedding_mean) / self.embedding_std).mean(axis=1)
        sequence_signal = np.clip(1 - np.exp(-mean_z / 2), 0, 1)
        durations = self._durations(metadata)
        temporal = np.zeros(len(metadata), dtype=float)
        service_values = metadata.service_name.astype(str).to_numpy()
        for service in np.unique(service_values):
            mask = service_values == service
            mean, std = self.temporal_baseline.get(service, (float(np.mean(durations)), float(np.std(durations) + 1e-8)))
            temporal[mask] = np.clip(np.abs((durations[mask] - mean) / std) / 5, 0, 1)
        context = np.zeros(len(metadata), dtype=float)
        scale = float(self.embedding_std.mean() * np.sqrt(embeddings.shape[1]) + 1e-8)
        for service in np.unique(service_values):
            mask = service_values == service
            center = self.service_centroids.get(service, self.embedding_mean)
            context[mask] = np.clip(np.linalg.norm(embeddings[mask] - center, axis=1) / (scale * 3), 0, 1)
        return {"reconstruction": re_signal, "sequence_surprise": sequence_signal,
                "temporal_drift": temporal, "service_deviation": context}

    def fit(self, normal_sequences: np.ndarray, normal_metadata: pd.DataFrame) -> "LogIQScorer":
        if len(normal_sequences) == 0 or len(normal_sequences) != len(normal_metadata):
            raise ValueError("Normal sequences and metadata must be non-empty and aligned")
        self.model.eval()
        x = torch.as_tensor(normal_sequences, dtype=torch.float32)
        with torch.no_grad():
            reconstruction, embedding = self.model(x)
            errors = ((x - reconstruction) ** 2).mean(dim=(1, 2)).cpu().numpy()
            vectors = embedding.cpu().numpy()
        self.re_mean = float(errors.mean()); self.re_std = float(errors.std() + 1e-8)
        self.embedding_mean = vectors.mean(axis=0)
        self.embedding_std = vectors.std(axis=0) + 1e-8
        services = normal_metadata.service_name.astype(str).to_numpy()
        self.service_centroids = {service: vectors[services == service].mean(axis=0)
                                  for service in np.unique(services)}
        durations = self._durations(normal_metadata)
        self.temporal_baseline = {}
        for service in np.unique(services):
            values = durations[services == service]
            self.temporal_baseline[service] = (float(values.mean()), float(values.std() + 1e-8))
        signals = self._components(errors, vectors, normal_metadata)
        raw = (self.config.alpha * signals["reconstruction"]
               + self.config.beta * signals["sequence_surprise"]
               + self.config.gamma * signals["temporal_drift"]
               + self.config.delta * signals["service_deviation"])
        self.score_min = float(raw.min()); self.score_max = float(np.percentile(raw, 95))
        self.fitted = True
        return self

    def score_batch(self, sequences: np.ndarray, metadata: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("Call fit() on normal windows first")
        if len(sequences) != len(metadata):
            raise ValueError("Sequences and metadata must align")
        self.model.eval()
        x = torch.as_tensor(sequences, dtype=torch.float32)
        with torch.no_grad():
            reconstruction, embedding = self.model(x)
            errors = ((x - reconstruction) ** 2).mean(dim=(1, 2)).cpu().numpy()
            vectors = embedding.cpu().numpy()
        components = self._components(errors, vectors, metadata)
        raw = (self.config.alpha * components["reconstruction"]
               + self.config.beta * components["sequence_surprise"]
               + self.config.gamma * components["temporal_drift"]
               + self.config.delta * components["service_deviation"])
        span = max(self.score_max - self.score_min, 1e-8)
        score = np.clip((raw - self.score_min) / span * 100, 0, 100)
        severity = np.select([score < 25, score < 50, score < 75],
                             ["Low", "Medium", "High"], default="Critical")
        result = metadata.reset_index(drop=True).copy()
        result["reconstruction_error"] = errors
        result["logiq_score"] = score
        result["severity"] = severity
        for name, values in components.items():
            result[f"component_{name}"] = values
        return result
