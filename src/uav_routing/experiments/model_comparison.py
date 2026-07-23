"""Compare TCN against baselines on identical data to justify the architecture.

Trains logistic regression (snapshot), LSTM (temporal), and the TCN on the SAME
leakage-safe splits, then reports test AUC / Brier / ECE plus inference latency.
The point is a defensible answer to "why TCN?": it should beat the snapshot
baseline (temporal signal matters) while being competitive with / faster than the
LSTM (its inductive bias pays off).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from random import Random

import torch
from torch.utils.data import DataLoader

from uav_routing.core.settings import Settings, get_settings
from uav_routing.data.feature_pipeline import build_sequence_samples, temporal_split
from uav_routing.model.base import SequenceClassifier
from uav_routing.model.baselines import LogisticRegressionClassifier, LSTMClassifier
from uav_routing.model.dataset import SequenceDataset
from uav_routing.model.tcn import TCNClassifier
from uav_routing.model.train import evaluate, train_classifier
from uav_routing.simulation.dataset_builder import build_corpus


@dataclass(frozen=True)
class ModelComparisonRow:
    """One model's quality + latency on the shared test split."""

    model: str
    auc: float
    brier: float
    ece: float
    p50_latency_ms: float
    p95_latency_ms: float


def _model_factory(name: str, input_dim: int) -> SequenceClassifier:
    """Construct a model by name so the sweep stays declarative."""
    if name == "logistic_regression":
        return LogisticRegressionClassifier(input_dim)
    if name == "lstm":
        return LSTMClassifier(input_dim)
    if name == "tcn":
        return TCNClassifier(input_dim)
    raise ValueError(f"Unknown model '{name}'")


def _measure_latency(
    model: SequenceClassifier,
    sequence_length: int,
    input_dim: int,
    batch_size: int = 32,
    iterations: int = 50,
) -> tuple[float, float]:
    """Return (p50, p95) inference latency in ms for a fixed batch."""
    batch = torch.zeros((batch_size, sequence_length, input_dim), dtype=torch.float32)
    latencies: list[float] = []
    for _ in range(iterations):
        start = time.perf_counter()
        model.predict_proba(batch)
        latencies.append((time.perf_counter() - start) * 1000.0)
    latencies.sort()
    return latencies[len(latencies) // 2], latencies[int(len(latencies) * 0.95)]


def compare_models(
    settings: Settings | None = None,
    seed: int | None = None,
    epochs: int = 8,
    models: tuple[str, ...] = ("logistic_regression", "lstm", "tcn"),
    max_train_samples: int | None = 60_000,
) -> list[ModelComparisonRow]:
    """Train each model on identical splits and report test quality + latency.

    ``max_train_samples`` caps the training set to a shuffled subsample so the
    architecture comparison runs in minutes rather than tens of minutes; all
    models see the SAME subsample, so the comparison stays fair. Set to ``None``
    to train on the full corpus.
    """
    settings = settings or get_settings()
    seed = seed if seed is not None else settings.seed

    corpus = build_corpus(seed=seed)
    train_records, val_records, test_records = temporal_split(corpus)
    train_samples = build_sequence_samples(
        train_records, settings.sequence_length, settings.prediction_horizon
    )
    if max_train_samples is not None and len(train_samples) > max_train_samples:
        rng = Random(seed)
        rng.shuffle(train_samples)
        train_samples = train_samples[:max_train_samples]
    val_samples = build_sequence_samples(
        val_records, settings.sequence_length, settings.prediction_horizon
    )
    test_samples = build_sequence_samples(
        test_records, settings.sequence_length, settings.prediction_horizon
    )
    test_loader = DataLoader(SequenceDataset(test_samples), batch_size=256, shuffle=False)
    input_dim = len(train_samples[0].features[0])

    rows: list[ModelComparisonRow] = []
    for name in models:
        model = _model_factory(name, input_dim)
        train_classifier(
            model,
            train_samples,
            val_samples,
            settings,
            epochs=epochs,
            run_name=f"compare_{name}_seed{seed}",
            save_path=f"artifacts/models/{name}.pt",
        )
        quality = evaluate(model, test_loader)
        p50, p95 = _measure_latency(model, settings.sequence_length, input_dim)
        rows.append(
            ModelComparisonRow(
                model=name,
                auc=quality["auc"],
                brier=quality["brier"],
                ece=quality["ece"],
                p50_latency_ms=p50,
                p95_latency_ms=p95,
            )
        )

    rows.sort(key=lambda r: r.auc, reverse=True)
    return rows


if __name__ == "__main__":
    for row in compare_models():
        print(
            f"{row.model:20s} AUC={row.auc:.3f} Brier={row.brier:.3f} "
            f"ECE={row.ece:.3f} p50={row.p50_latency_ms:.2f}ms p95={row.p95_latency_ms:.2f}ms"
        )
