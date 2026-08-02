# LogIQ — Cloud-Native Anomaly Intelligence Engine

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aayushx9/logiq-anomaly-detection/blob/main/LogIQ_Anomaly_Detection.ipynb)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.0-orange)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Runtime](https://img.shields.io/badge/Runtime-4--5%20min%20T4%20GPU-blueviolet)]()

**Author:** Aayush Bharadwaj · [github.com/Aayushx9](https://github.com/Aayushx9)  
**MS Data Science · University of Colorado Boulder**

> End-to-end anomaly detection platform for distributed cloud systems. LSTM Autoencoder trained on normal microservice logs detects deviations in real time using a custom 4-signal LogIQ Score (0–100). Includes FastAPI inference service, Streamlit dashboard, and synthetic log simulator. ROC-AUC: 0.77 · 2,981 windows · 589 Critical anomalies detected.

---

## Dashboard Preview

| Overview & Score Distribution | Anomaly Timeline |
|---|---|
| ![Dashboard Overview](assets/DashboardView1.png) | ![Anomaly Timeline](assets/DashboardAnomalyTimeline.png) |

| Service Health Matrix | Embedding Space (PCA) |
|---|---|
| ![Service Health](assets/DashboardServiceHealth.png) | ![Embedding Space](assets/DashboardEmbeddingSpace.png) |

---

## What It Does

LogIQ is a production-structured, end-to-end anomaly detection platform for distributed cloud microservice systems. It learns what *normal* looks like across multiple services and automatically flags deviations — before users notice anything is wrong.

Think of it as an AI-powered operations center: it watches thousands of log lines per second, scores every anomaly on a 0–100 scale, classifies severity (Low / Medium / High / Critical), and visualizes everything on a live dashboard.

**One-liner:**  
*"I built a cloud-native anomaly detection engine that ingests real-time microservice logs, trains an LSTM Autoencoder on normal behavior, and scores deviations using a composite formula I designed — running end-to-end in a single Colab notebook in under 5 minutes."*

---

## Pipeline Architecture

![Pipeline Description](assets/PipelineDescription.png)

```
LogIQ Sim  →  LogIQ Stream  →  LogIQ Core  →  LogIQ Score
(Generator)    (Ingestion)      (LSTM AE)       (Scorer)
                                                    ↓
                                             LogIQ API (FastAPI)
                                                    ↓
                                             LogIQ View (Streamlit)
```

| Section | Module | Description |
|---------|--------|-------------|
| 1 | Setup | Install dependencies, imports, global config |
| 2 | `logiq_sim` | Synthetic 3-service log generator + anomaly injector |
| 3 | `logiq_stream` | Real-time log ingestion + batching pipeline |
| 4 | `logiq_core/preprocessing` | Sliding-window sequence builder |
| 5 | `logiq_core/model` | LSTM Autoencoder architecture |
| 6 | `logiq_core/train` | Training loop (normal sequences only) |
| 7 | `logiq_core/scoring` | LogIQ Score: αRE + β(1-SL) + γTD + δSCD |
| 8 | `logiq_core/inference` | Single-window real-time inference |
| 9 | `logiq_api` | FastAPI service (runs in background thread) |
| 10 | `logiq_view` | Streamlit dashboard (via ngrok tunnel) |
| 11 | Results | Full visualisation suite + artefact export |

**Runtime: ~4–5 min on Colab T4 GPU · PC impact: None, runs entirely in the cloud**

---

## Configuration

![LogIQ Config](assets/LogIQ_Config.png)

```
Device       : cuda
Score weights: α=0.35 RE  β=0.25 SL  γ=0.2 TD  δ=0.2 SCD
Model        : seq_len=20  hidden=64  emb=32  epochs=30
```

---

## Module 1 — LogIQ Sim (Log Generator)

![Microservice Log Generator](assets/Microservice_Log_Generator_tabel.png)

Three service profiles with distinct behaviour, cross-service trace propagation, and a reproducible anomaly injection schedule.

![Service Profiles](assets/PipelineDescription.png)

| Service | Rate | Avg Latency | Role |
|---------|------|-------------|------|
| `api-gateway` | 12 req/s | 18 ms | High-traffic entry point |
| `order-processor` | 5 req/s | 95 ms | Medium traffic, heavy payloads |
| `data-store` | 3 req/s | 8 ms reads / 80 ms writes | Low traffic, asymmetric |

**3,000 logs generated in 0.1s** across all three services with injected anomaly bursts across 5 anomaly types (latency spikes, error bursts, payload anomalies, sequence disruptions, service outages) at 4 severity levels.

---

## Module 2 — LogIQ Stream (Preprocessing)

![Preprocessing](assets/PreprocessingPart.png)

```
Sequence tensor : (2981, 20, 5)  (windows × timesteps × features)
Normal windows  : 2,547
Anomaly windows : 434  (14.6%)
Features/step   : 5  ['latency_ms', 'error_flag', 'payload_size', 'log_level_enc', 'inter_arrival']
```

MinMaxScaler fitted **exclusively on normal data** to prevent anomaly leakage into normalization — a critical detail most anomaly detection implementations miss.

---

## Module 3 — LogIQ Core (LSTM Autoencoder)

### Training

![Training Loss Curve](assets/TrainingAndLossCurve.png)

The model trains on normal sequences only (semi-supervised). Anomalies are detected at inference time by elevated reconstruction error on unseen windows.

```
Training complete  16s   final loss: 0.043176
Epochs: 30  |  Hidden: 64  |  Embedding: 32  |  Seq len: 20
```

---

## Module 4 — LogIQ Score

![LogIQ Score](assets/LogIQ_Score.png)

### The Formula

```
LogIQ Score = 100 × (α·RE + β·SL + γ·TD + δ·SCD)

  RE  = Reconstruction Error       (α = 0.35)  — how different is this window from normal?
  SL  = Sequence Likelihood        (β = 0.25)  — how improbable is this sequence?
  TD  = Temporal Drift             (γ = 0.20)  — is the service drifting over time?
  SCD = Service Context Deviation  (δ = 0.20)  — is this service behaving unlike its peers?

Severity Tiers:
  0–25   → Low
  25–50  → Medium
  50–75  → High
  75–100 → Critical
```

### Score Distribution & Component Breakdown

![Score Distribution](assets/LogIQDistribution_and_Severity.png)

```
ROC-AUC: 0.7662
Scorer fitted  RE μ=0.0431  σ=0.0144

Severity   Count   Avg Score   Avg RE   Avg SL   Avg TD   Avg SCD
Low          642      15.8     0.024    0.114    0.089    0.088
Medium      1031      37.3     0.054    0.270    0.139    0.227
High         719      60.3     0.088    0.431    0.164    0.408
Critical     589      94.0     0.496    0.576    0.185    0.627
```

---

## Module 5 — Inference

### Real-Time Scoring Output (FastAPI)

![JSON API Output](assets/JSON.png)

```json
{
  "normalized_score": 100.0,
  "raw_score": 0.7940776348114014,
  "severity": "Critical",
  "components": {
    "reconstruction_error": 1.0,
    "sequence_likelihood": 0.5387138724327087,
    "temporal_drift": 1.0,
    "service_context_dev": 0.5469959378242493
  }
}
```

### 5-Scenario Inference Table

![Inference Scenarios](assets/LogIQ_Inference.png)

| Scenario | Score | Severity | RE | SL | TD | SCD |
|----------|-------|----------|----|----|----|----|
| Normal — api-gateway | 100.0 | Critical | 0.580 | 0.718 | 1.000 | 0.891 |
| Normal — order-processor | 100.0 | Critical | 1.000 | 0.628 | 1.000 | 0.766 |
| Latency spike — api-gateway | 100.0 | Critical | 1.000 | 0.537 | 1.000 | 0.544 |
| Error burst — order-processor | 100.0 | Critical | 1.000 | 0.905 | 1.000 | 1.000 |
| Service outage — data-store | 100.0 | Critical | 1.000 | 0.918 | 1.000 | 1.000 |

---

## Module 6 — LogIQ View (Streamlit Dashboard)

### Anomaly Timeline

![Anomaly Timeline](assets/LogAnomalyTimelineO-P.png)

Real-time scatter plot of LogIQ Score over time across all 3 services, colour-coded by severity with dashed threshold lines.

### Embedding Space (PCA)

![PCA Embedding](assets/EmbeddingSpace-PCA.png)

```
PC1 = 99.9%   PC2 = 0.1%
```

Critical anomalies (dark red) cluster at high pca_x values, clearly separating from normal (green) behaviour — demonstrating the LSTM Autoencoder has learned a meaningful latent representation.

### Service Health Matrix

![Service Health Matrix](assets/Service-health-Matrix.png)

```
service_name      total   avg_score   max_score   anomaly_pct
api-gateway       2,861     49.392       100          0.15
data-store           21     45.513       100          0.095
order-processor      99     51.793       100          0.04
```

---

## Key Results

| Metric | Value |
|--------|-------|
| ROC-AUC | 0.77 |
| Total windows processed | 2,981 |
| Anomalies detected (score > 50) | 1,308 |
| Critical anomalies | 589 |
| Avg LogIQ Score | 49.4 / 100 |
| Training time | 16s on Colab T4 |
| Full pipeline runtime | ~4–5 min |
| Log generation speed | 3,000 logs in 0.1s |

---

## Quick Start

### Option 1 — Run in Colab (Recommended)
Click the **Open in Colab** badge at the top. Set runtime to T4 GPU and run all cells top to bottom.

### Option 2 — Run Locally
```bash
git clone https://github.com/Aayushx9/logiq-anomaly-detection.git
cd logiq-anomaly-detection
pip install -r requirements.txt
jupyter notebook LogIQ_Anomaly_Detection.ipynb
```

---

## Tech Stack

| Category | Tools |
|----------|-------|
| Deep Learning | PyTorch, LSTM Autoencoder (2-layer, hidden=64, emb=32) |
| Data | Pandas, NumPy, Scikit-learn (MinMaxScaler, PCA, ROC-AUC) |
| API | FastAPI, Uvicorn |
| Dashboard | Streamlit, Plotly |
| Logging | Loguru |
| Deployment | Docker, Kubernetes (manifests included) |
| Cloud | AWS, GCP, Azure deployment guides |

---

## Target Companies

Directly relevant to engineering teams at:  
**Cisco** · **Microsoft Azure Monitor** · **Amazon CloudWatch** · **Google Cloud Operations** · **NVIDIA DGX** · **Meta Production Observability**

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built by [Aayush Bharadwaj](https://github.com/Aayushx9) · MS Data Science, University of Colorado Boulder*
