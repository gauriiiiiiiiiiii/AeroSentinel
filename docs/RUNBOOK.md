# Runbook

Operational guide for AeroSentinel (predictive UAV routing). All commands assume
the repo root and an activated Python 3.11+ environment.

## 1. Setup

```bash
pip install -e .[dev]
pytest -q          # 21 tests, ~30s on CPU
```

Torch installs the CPU wheel by default. For CI/clean environments:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .[dev]
```

## 2. Generate data + train from scratch

Data is generated on the fly by the grounded simulator (no download). To train
the TCN and log to MLflow:

```bash
UAV_MLFLOW_TRACKING_URI="sqlite:///mlflow.db" \
  python -m uav_routing.experiments.runner
```

This simulates all 8 scenarios, splits by time, trains the TCN, and prints
per-strategy route success rate.

> **MLflow:** the bare `./mlruns` file store is rejected by modern MLflow. Always
> use a database backend, e.g. `sqlite:///mlflow.db`.

## 3. Benchmark model architectures

```bash
UAV_MLFLOW_TRACKING_URI="sqlite:///mlflow.db" \
  python -m uav_routing.experiments.model_comparison
```

Trains logistic regression, LSTM, and TCN on identical splits and prints
AUC / Brier / ECE + inference latency. Uses a 60k-sample training subsample by
default (`max_train_samples`); pass `None` in `compare_models(...)` for the full
corpus.

## 4. Statistical rigor (multi-seed CI, per-scenario, ablation)

```bash
UAV_MLFLOW_TRACKING_URI="sqlite:///mlflow.db" \
  python -m uav_routing.experiments.rigor
```

Prints 95% confidence intervals across seeds, the predictive-vs-reactive relative
gain with a CI, and a per-scenario breakdown. Horizon ablation is available via
`rigor.horizon_ablation(seeds, horizons)`.

## 5. Serve predictions

```bash
uvicorn uav_routing.api.app:app --port 8000
```

- `GET  /health`    — status + whether a trained model is loaded
- `POST /predict`   — body `{source, target, sequence: [[rssi, snr, distance_m], ...]}`
- `GET  /benchmark` — measured P50/P95 inference latency

The API loads `UAV_MODEL_PATH` (default `artifacts/models/tcn.pt`) at startup;
train first (step 2) so a checkpoint exists.

## 6. Dashboard

```bash
streamlit run src/uav_routing/dashboard/app.py
```

Tabs: strategy comparison, topology & route inspection (weak-link highlighting),
and the scenario catalog.

## 7. One-command stack

```bash
docker compose up
# :5000 MLflow (sqlite backend) · :8000 API · :8501 dashboard
```

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `MlflowException: filesystem tracking backend ... maintenance mode` | Using `./mlruns` file store | Set `UAV_MLFLOW_TRACKING_URI=sqlite:///mlflow.db` |
| `/predict` returns 422 | Wrong feature width | Each frame must have exactly 3 features: `rssi, snr, distance_m` |
| `model_loaded: false` on `/health` | No checkpoint at `UAV_MODEL_PATH` | Run the training step first |
| Experiment runs for many minutes | Full-corpus training | Use `model_comparison` (subsampled) or reduce `epochs` |

## Configuration

All settings are `UAV_`-prefixed env vars (see `.env.example`): `UAV_SEED`,
`UAV_SEQUENCE_LENGTH`, `UAV_PREDICTION_HORIZON`, `UAV_MODEL_PATH`,
`UAV_MLFLOW_TRACKING_URI`, `UAV_API_HOST`, `UAV_API_PORT`.
