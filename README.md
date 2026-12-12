# LogIQ · Log Anomaly Intelligence

LogIQ turns service logs into ordered, fixed-length windows, trains a sequence autoencoder on normal windows, and combines reconstruction error with three context signals for a calibrated review score. The source notebook's central design—multi-service synthetic telemetry, normal-only LSTM autoencoder training, and the four-part score—is retained in reusable Python modules.

**Project site:** `docs/index.html` (not published yet) · **Existing repository:** [Aayushx9/LogIQ-anomaly-detection](https://github.com/Aayushx9/LogIQ-anomaly-detection) · **Colab:** pending update of the existing repository; see `notebooks/demo.ipynb`.

![LogIQ LSTM score timeline](assets/plots/logiq-anomaly-timeline.png)

## What runs

- Deterministic multi-service log generator with injected latency, error, and payload bursts.
- Normal-only min/max scaling and overlapping sequence construction.
- LSTM encoder/bottleneck/decoder, training loop, reconstruction scoring, and calibrated four-signal `LogIQScorer`.
- A reduced-size CPU run and CSV/JSON/PNG artifacts.

## Reproduce

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.demo
python -m pytest -q
```

Open `notebooks/demo.ipynb` for the full technical walkthrough. The original authored notebook is preserved beside it as `notebooks/original-LogIQ---Log-anomaly-detector.ipynb`.

## Sample result and interpretation

The checked-in result was generated from **900 synthetic log records** and a reduced five-epoch LSTM run: 881 windows, 105 windows overlapping an injected anomaly, ROC-AUC **0.965**. At an example score threshold of 50, recall was **0.990** and precision **0.260** (400 windows flagged). That high false-positive burden is visible in the data and is not evidence of production performance. The saved output also includes component and severity distributions. The threshold is a demonstration setting, not an operational recommendation.

## Data, limitations, credits

No real service logs are bundled. The fixture is synthetic, seeded, and labeled by the injection schedule. Anomaly scores need calibration against a service's normal operating distribution, and the compact CPU model is a demonstration rather than a production detector. Original project figures and the notebook are preserved as historical source artifacts. The existing repository identifies this project as Aayush Bharadwaj's work and carries an MIT license; the license is included here.

The website is a static presentation of saved Python outputs; it does not run the model in a browser. GitHub Pages setup is in [`DEPLOYMENT.md`](DEPLOYMENT.md).
