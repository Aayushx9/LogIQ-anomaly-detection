# LogIQ — Log Anomaly Intelligence

> **Project website: [LogIQ on GitHub Pages](https://aayushx9.github.io/LogIQ-anomaly-detection/)** — verified live (HTTP 200; title matched on 2026-12-12).  
> Repository: [Aayushx9/LogIQ-anomaly-detection](https://github.com/Aayushx9/LogIQ-anomaly-detection)

LogIQ turns service telemetry into overlapping time windows, learns a normal-only LSTM autoencoder, and combines reconstruction error with three contextual signals into a review score. It explores how a compact sequence model can surface unusual behavior in multi-service logs.

![LogIQ Gradio application after scoring the sample log CSV](assets/screenshots/interactive-demo.png)

## Features and workflow

- Seeded multi-service log generation with injected latency, error, and payload anomalies.
- Feature engineering, normal-only scaling, and fixed-length overlapping sequences.
- LSTM encoder/decoder training and calibrated four-signal scoring.
- Gradio UI for uploading a structured CSV, choosing a review threshold, and inspecting window scores, severity signals, and a timeline.
- Reproducible JSON, CSV, and plot artifacts from the command-line demo.

The app expects the same columns and value conventions as [`data/sample_logs.csv`](data/sample_logs.csv), including timestamps and service/latency fields. It fits a reduced model against the seeded synthetic normal baseline when the application starts; uploaded logs are then transformed with that fitted scaler.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.demo                 # reproduce the saved experiment
python -m src.app                  # launch the interactive app at http://127.0.0.1:7860
python -m pytest -q
```

## Notebook

- Walkthrough: [`notebooks/demo.ipynb`](notebooks/demo.ipynb)
- Authored full reference notebook: [open in Google Colab](https://colab.research.google.com/github/Aayushx9/LogIQ-anomaly-detection/blob/main/notebooks/original-LogIQ---Log-anomaly-detector.ipynb)

The Colab link targets the existing repository notebook. The Gradio app can also be started in a notebook; a Colab share URL is temporary for that runtime, not permanent hosting.

## Results and evaluation

The checked-in run used **900 synthetic records**, yielding 881 windows and 105 windows overlapping injected anomalies. The reduced five-epoch LSTM experiment produced ROC-AUC **0.965**. At a demonstration threshold of 50, recall was **0.990** and precision **0.260** (400 windows flagged). The false-positive burden is material; the threshold is not an operational recommendation. Results are reproduced from the seeded simulation, not from production logs.

## Limitations, credits, and license

No real service logs are included. Synthetic anomalies and labels come from the injection schedule; real deployments require representative normal data, calibration, and operational validation. The compact CPU model is an educational baseline, not a production detector. The static Pages site presents saved results and does not run Python inference. The project credits Aayush Bharadwaj and retains the repository's MIT license.
