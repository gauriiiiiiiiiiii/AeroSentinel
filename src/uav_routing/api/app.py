"""FastAPI prediction service for online link-failure scoring."""

from __future__ import annotations

import time

from fastapi import FastAPI, HTTPException

from uav_routing.api.schemas import PredictRequest, PredictResponse
from uav_routing.core.logging import configure_logging
from uav_routing.core.settings import get_settings
from uav_routing.data.feature_pipeline import FEATURE_DIM, FEATURE_NAMES
from uav_routing.model.service import ModelService

configure_logging()
settings = get_settings()
service = ModelService(model_path=settings.model_path)
service.load_if_exists()

app = FastAPI(title="AeroSentinel Prediction API", version="0.1.0")


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "env": settings.env, "model_loaded": service.loaded}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    frame_widths = {len(frame) for frame in payload.sequence}
    if frame_widths != {FEATURE_DIM}:
        raise HTTPException(
            status_code=422,
            detail=f"Each frame must have {FEATURE_DIM} features: {', '.join(FEATURE_NAMES)}.",
        )

    failure_probability = service.predict_failure_proba(payload.sequence)
    return PredictResponse(
        source=payload.source,
        target=payload.target,
        failure_probability=failure_probability,
        reliability=1.0 - failure_probability,
        model_name=settings.model_name,
        model_loaded=service.loaded,
    )


@app.get("/benchmark")
def benchmark(batch_size: int = 32, iterations: int = 100) -> dict[str, float]:
    """Measure inference latency (P50/P95) for the 'real-time' claim."""
    sequence = [[0.0] * FEATURE_DIM for _ in range(settings.sequence_length)]
    batch = [sequence] * batch_size

    latencies_ms: list[float] = []
    for _ in range(iterations):
        start = time.perf_counter()
        service.predict_failure_proba_batch(batch)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    latencies_ms.sort()
    p50 = latencies_ms[len(latencies_ms) // 2]
    p95 = latencies_ms[int(len(latencies_ms) * 0.95)]
    return {
        "batch_size": float(batch_size),
        "p50_ms": p50,
        "p95_ms": p95,
        "per_link_p50_ms": p50 / batch_size,
    }
