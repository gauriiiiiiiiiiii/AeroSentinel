# AeroSentinel

**Predictive UAV routing that anticipates link failures before they happen**

UAV swarms fly in volatile RF conditions where links constantly degrade and drop.
Traditional routing is *reactive* — it reroutes only after a link has already
failed, losing packets in flight. AeroSentinel is *predictive*: a temporal neural
net forecasts link failure a few steps ahead, and a graph router avoids those
links proactively. It beats reactive and shortest-path baselines under an honest,
ground-truth packet-delivery test.

> Full design rationale, results, and interview notes live in
> [`AEROSENTINEL.txt`](AEROSENTINEL.txt).

## Architecture

```
scenarios ─► simulator ─► feature_pipeline ─► TCN (train) ─► ModelService
   │                                                            │
   └──────────────► routing engine ◄── predicted reliability ──┘
                          │
                    delivery evaluation ─► dashboard / rigor report
```

Everything downstream depends only on `TelemetryRecord`, so the grounded
simulator and a future NS-3 adapter (`simulation/ns3_adapter.py`) are
interchangeable data sources.

- **Simulation** — grounded synthetic telemetry over 8 flight scenarios.
- **Model** — a Temporal Convolutional Network (TCN) predicting P(link fails
  within horizon), benchmarked against LSTM and logistic-regression baselines.
- **Routing** — a NetworkX engine turning predicted reliability into path cost.
- **Evaluation** — empirical packet delivery (predictive vs reactive vs
  hop-count) on leakage-safe temporal splits.
- **Serving + tracking** — FastAPI service, Streamlit dashboard, MLflow.

## Results

Architecture benchmark (all 8 scenarios, leakage-safe test split, seed 42;
batch-32 CPU latency):

| Model               | AUC   | Brier | ECE   | p95 lat. |
|---------------------|-------|-------|-------|----------|
| logistic regression | 0.933 | 0.100 | 0.053 | 0.05 ms  |
| LSTM                | 0.952 | 0.076 | 0.022 | 1.79 ms  |
| **TCN**             | **0.954** | 0.076 | 0.031 | 6.24 ms |

Sequence models beat the snapshot baseline because the failure label depends on
the link's *trajectory* (slope), not just its current level. TCN ≈ LSTM on
quality; the TCN is chosen for its parallelism and stable causal receptive field.

## Working instructions

```bash
# Setup (Python 3.11+; installs CPU torch by default)
pip install -e .[dev]
pytest -q                                   # 21 tests, ~30s on CPU

# Train the TCN + measure delivery across strategies
UAV_MLFLOW_TRACKING_URI="sqlite:///mlflow.db" python -m uav_routing.experiments.runner

# Benchmark architectures (AUC / Brier / ECE + latency)
UAV_MLFLOW_TRACKING_URI="sqlite:///mlflow.db" python -m uav_routing.experiments.model_comparison

# Statistical rigor (multi-seed 95% CIs, per-scenario, relative-gain CI)
UAV_MLFLOW_TRACKING_URI="sqlite:///mlflow.db" python -m uav_routing.experiments.rigor

# Serve predictions — GET /health, POST /predict, GET /benchmark
uvicorn uav_routing.api.app:app --port 8000

# Dashboard — strategy comparison / topology / catalog
streamlit run src/uav_routing/dashboard/app.py

# One-command stack — :5000 MLflow · :8000 API · :8501 dashboard
docker compose up
```

`POST /predict` body: `{source, target, sequence: [[rssi, snr, distance_m], ...]}`.
The API loads `UAV_MODEL_PATH` (default `artifacts/models/tcn.pt`) at startup, so
train first. Config is all `UAV_`-prefixed env vars (see `.env.example`); full
operational guide in [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

> **MLflow note:** modern MLflow rejects the bare `./mlruns` file store — use a
> database backend such as `sqlite:///mlflow.db`.
