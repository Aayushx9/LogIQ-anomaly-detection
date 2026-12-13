![LogIQ — observability and sequence intelligence](assets/readme/logiq-banner.svg)

# LogIQ · Log Anomaly Intelligence

> **Live project site:** [aayushx9.github.io/LogIQ-anomaly-detection](https://aayushx9.github.io/LogIQ-anomaly-detection/) · **Repository:** [Aayushx9/LogIQ-anomaly-detection](https://github.com/Aayushx9/LogIQ-anomaly-detection)

LogIQ explores anomaly review for multi-service logs. A normal-only LSTM autoencoder reconstructs sliding windows; a calibrated score combines reconstruction error, sequence surprise, temporal drift, and service deviation. The bundled experiment uses generated and explicitly injected events, not production telemetry.

![LogIQ interactive app after scoring the seeded log CSV](assets/screenshots/interactive-demo.png)

## How it works

![LogIQ workflow: service records, normal-only windows, LSTM, four signals, review output](assets/readme/logiq-workflow.svg)

- Generate 900 timestamped records for `api-gateway`, `order-processor`, and `data-store`, with seeded latency, error, and payload bursts.
- Encode five numeric signals; fit `MinMaxScaler` on normal rows only; create 20-record overlapping windows.
- Train the LSTM autoencoder on normal windows only.
- Calibrate and combine the four score components; inspect window-level severity and signals.

The component weights are `0.35 / 0.25 / 0.20 / 0.20` for reconstruction, sequence surprise, temporal drift, and service deviation.

## Technology stack

Python, pandas, NumPy, scikit-learn, PyTorch, Matplotlib, and Gradio; the static result viewer uses HTML, CSS, and vanilla JavaScript.

## Results

The checked-in five-epoch reduced-model run produced 881 windows, 105 overlapping injected events, and ROC-AUC **0.965**. At the illustrative score threshold of 50, precision was **0.260** and recall **0.990** (400 windows flagged). The false-positive burden is substantial; this threshold is not an operational recommendation.

![Python-generated LogIQ score timeline](assets/plots/logiq-anomaly-timeline.png)

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.demo                 # five-epoch reproducible experiment
python -m src.app                  # Gradio CSV review at http://127.0.0.1:7860
python -m pytest -q
```

The app fits a compact three-epoch detector on the synthetic baseline at startup. Uploaded CSVs must include the timestamp, latency, status, payload, and log-level fields documented by `data/sample_logs.csv`; real service logs need service-specific calibration.

## Notebook

- [Project walkthrough](notebooks/demo.ipynb)
- [Open the reproducible notebook in Colab](https://colab.research.google.com/github/Aayushx9/LogIQ-anomaly-detection/blob/main/notebooks/demo.ipynb)
- The authored source notebook is preserved as [`notebooks/original-LogIQ---Log-anomaly-detector.ipynb`](notebooks/original-LogIQ---Log-anomaly-detector.ipynb).

## Limitations, data, and license

All bundled log records and labels are synthetic. The model is a compact demonstration and its score distribution needs validation and recalibration against a service's normal behavior. Static Pages presents saved results; Python runs the model. **Author:** Aayush Bharadwaj. Project code is MIT-licensed as recorded in the repository.
