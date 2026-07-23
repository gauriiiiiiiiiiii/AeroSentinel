"""End-to-end API test: train a tiny model, load it, and hit the endpoints.

Exercises the real serving path (ModelService loading a persisted checkpoint,
FastAPI request validation, prediction, and the latency benchmark) rather than
mocking the model.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from uav_routing.core.settings import get_settings
from uav_routing.data.feature_pipeline import (
    FEATURE_DIM,
    build_sequence_samples,
    temporal_split,
)
from uav_routing.model.train import train_tcn
from uav_routing.simulation.scenarios import get_scenario
from uav_routing.simulation.simulator import simulate_scenario


def _train_tiny_model(tmp_path) -> None:
    """Train a small TCN and persist it where the API will look for it."""
    settings = get_settings()
    settings.model_path = str(tmp_path / "tcn.pt")
    settings.mlflow_tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    records = simulate_scenario(get_scenario("calm_hover"), seed=1)
    train, val, _ = temporal_split(records)
    train_s = build_sequence_samples(train, settings.sequence_length, settings.prediction_horizon)
    val_s = build_sequence_samples(val, settings.sequence_length, settings.prediction_horizon)
    train_tcn(train_s[:2000], val_s[:400], settings, epochs=1)


def test_api_predict_and_benchmark_roundtrip(tmp_path, monkeypatch) -> None:
    _train_tiny_model(tmp_path)

    # Import the app fresh so it loads the model we just trained.
    monkeypatch.setenv("UAV_MODEL_PATH", str(tmp_path / "tcn.pt"))
    get_settings.cache_clear()  # settings is lru_cached
    import importlib

    from uav_routing.api import app as app_module

    importlib.reload(app_module)
    client = TestClient(app_module.app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True

    window = [[-70.0, 15.0, 80.0]] * get_settings().sequence_length
    assert len(window[0]) == FEATURE_DIM
    resp = client.post("/predict", json={"source": "n0", "target": "n1", "sequence": window})
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["failure_probability"] <= 1.0
    assert abs(body["reliability"] - (1.0 - body["failure_probability"])) < 1e-6

    # Wrong feature width is rejected.
    bad = client.post("/predict", json={"source": "n0", "target": "n1", "sequence": [[1.0, 2.0]]})
    assert bad.status_code == 422

    bench = client.get("/benchmark", params={"batch_size": 8, "iterations": 20})
    assert bench.status_code == 200
    assert bench.json()["p95_ms"] >= 0.0

    get_settings.cache_clear()
