"""End-to-end experiment: train the TCN, then measure delivery on held-out data.

Produces the headline comparison (predictive vs reactive vs hop-count route
success rate) by:
  1. Simulating all scenarios and splitting each by time (no leakage).
  2. Training the TCN on the train split.
  3. Replaying the TEST split and measuring empirical packet delivery per
     strategy, aggregated across scenarios and seeds.

The low-level :func:`collect_delivery_records` yields one row per
(seed, scenario, strategy) so richer analyses (confidence intervals,
per-scenario breakdowns, ablations) can be layered on without re-running logic —
see :mod:`.rigor`.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass

from uav_routing.core.settings import Settings, get_settings
from uav_routing.data.feature_pipeline import build_sequence_samples, temporal_split
from uav_routing.model.service import ModelService
from uav_routing.model.train import train_tcn
from uav_routing.routing.evaluation import evaluate_delivery
from uav_routing.simulation.dataset_builder import build_corpus


@dataclass(frozen=True)
class DeliveryRecord:
    """Delivery outcome for one (seed, scenario, strategy) cell."""

    seed: int
    scenario_id: str
    strategy: str
    success_rate: float
    trials: int


@dataclass(frozen=True)
class StrategyReport:
    """Aggregated success rate for a strategy across trials/seeds."""

    strategy: str
    mean_success_rate: float
    std_success_rate: float
    total_trials: int


def _records_by_scenario(records: list) -> dict[str, list]:
    grouped: dict[str, list] = defaultdict(list)
    for r in records:
        grouped[r.scenario_id].append(r)
    return grouped


def collect_delivery_records(
    seeds: list[int],
    settings: Settings,
    epochs: int = 8,
    prediction_horizon: int | None = None,
) -> list[DeliveryRecord]:
    """Train per seed and return per-(seed, scenario, strategy) delivery rows.

    ``prediction_horizon`` overrides the settings horizon (used by ablations);
    defaults to ``settings.prediction_horizon``.
    """
    horizon = prediction_horizon or settings.prediction_horizon
    rows: list[DeliveryRecord] = []

    for seed in seeds:
        corpus = build_corpus(seed=seed)
        train_records, val_records, test_records = temporal_split(corpus)

        train_samples = build_sequence_samples(train_records, settings.sequence_length, horizon)
        val_samples = build_sequence_samples(val_records, settings.sequence_length, horizon)
        train_tcn(train_samples, val_samples, settings, epochs=epochs, run_name=f"tcn_seed{seed}")

        service = ModelService(model_path=settings.model_path)
        service.load_if_exists()

        for scenario_id, scenario_records in _records_by_scenario(test_records).items():
            for outcome in evaluate_delivery(
                scenario_records,
                service=service,
                sequence_length=settings.sequence_length,
                seed=seed,
            ):
                rows.append(
                    DeliveryRecord(
                        seed=seed,
                        scenario_id=scenario_id,
                        strategy=outcome.strategy,
                        success_rate=outcome.success_rate,
                        trials=outcome.trials,
                    )
                )
    return rows


def run_experiment(
    seeds: list[int] | None = None,
    settings: Settings | None = None,
    epochs: int = 8,
) -> list[StrategyReport]:
    """Train once per seed and summarize delivery per strategy."""
    settings = settings or get_settings()
    seeds = seeds or [settings.seed]

    rates: dict[str, list[float]] = defaultdict(list)
    trials: dict[str, int] = defaultdict(int)
    for row in collect_delivery_records(seeds, settings, epochs=epochs):
        rates[row.strategy].append(row.success_rate)
        trials[row.strategy] += row.trials

    reports = [
        StrategyReport(
            strategy=strategy,
            mean_success_rate=statistics.fmean(values),
            std_success_rate=statistics.pstdev(values) if len(values) > 1 else 0.0,
            total_trials=trials[strategy],
        )
        for strategy, values in rates.items()
    ]
    reports.sort(key=lambda r: r.mean_success_rate, reverse=True)
    return reports


if __name__ == "__main__":
    for report in run_experiment():
        print(
            f"{report.strategy:12s} "
            f"success={report.mean_success_rate:.3f} "
            f"±{report.std_success_rate:.3f} "
            f"(n={report.total_trials})"
        )
