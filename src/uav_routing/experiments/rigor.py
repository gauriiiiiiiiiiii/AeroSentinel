"""Statistical rigor for the routing claim: CIs, per-scenario breakdown, ablations.

Turns the headline "predictive beats reactive" into a defensible result:

- :func:`multi_seed_summary` — 95% confidence intervals per strategy across seeds.
- :func:`per_scenario_breakdown` — where the predictive gain is largest/smallest.
- :func:`relative_improvement` — predictive-vs-reactive gain with a CI on the gain.
- :func:`horizon_ablation` — how the gain changes as the prediction horizon varies.

All of these reuse :func:`~.runner.collect_delivery_records`, so there is one
source of truth for how delivery is measured.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from uav_routing.core.settings import Settings, get_settings
from uav_routing.experiments.runner import DeliveryRecord, collect_delivery_records
from uav_routing.experiments.stats import Interval, confidence_interval


@dataclass(frozen=True)
class StrategyInterval:
    strategy: str
    interval: Interval


@dataclass(frozen=True)
class ScenarioGain:
    scenario_id: str
    predictive: float
    reactive: float
    hop_count: float

    @property
    def relative_gain_pct(self) -> float:
        return (self.predictive - self.reactive) / self.reactive * 100 if self.reactive else 0.0


def _mean_by(records: list[DeliveryRecord], key) -> dict:
    grouped: dict = defaultdict(list)
    for r in records:
        grouped[key(r)].append(r.success_rate)
    return grouped


def multi_seed_summary(records: list[DeliveryRecord]) -> list[StrategyInterval]:
    """95% CI on each strategy's success rate across all (seed, scenario) cells."""
    grouped = _mean_by(records, lambda r: r.strategy)
    summary = [StrategyInterval(s, confidence_interval(v)) for s, v in grouped.items()]
    summary.sort(key=lambda s: s.interval.mean, reverse=True)
    return summary


def per_scenario_breakdown(records: list[DeliveryRecord]) -> list[ScenarioGain]:
    """Mean success rate per strategy within each scenario (averaged over seeds)."""
    by_cell = _mean_by(records, lambda r: (r.scenario_id, r.strategy))
    means = {cell: sum(v) / len(v) for cell, v in by_cell.items()}

    scenarios = sorted({r.scenario_id for r in records})
    gains = [
        ScenarioGain(
            scenario_id=sid,
            predictive=means.get((sid, "predictive"), 0.0),
            reactive=means.get((sid, "reactive"), 0.0),
            hop_count=means.get((sid, "hop_count"), 0.0),
        )
        for sid in scenarios
    ]
    gains.sort(key=lambda g: g.relative_gain_pct, reverse=True)
    return gains


def relative_improvement(records: list[DeliveryRecord]) -> Interval:
    """CI on predictive-vs-reactive relative gain (%), paired by (seed, scenario)."""
    pred = {(r.seed, r.scenario_id): r.success_rate for r in records if r.strategy == "predictive"}
    react = {(r.seed, r.scenario_id): r.success_rate for r in records if r.strategy == "reactive"}
    gains = [
        (pred[k] - react[k]) / react[k] * 100
        for k in pred.keys() & react.keys()
        if react[k] > 0
    ]
    return confidence_interval(gains)


def horizon_ablation(
    seeds: list[int],
    horizons: list[int],
    settings: Settings | None = None,
    epochs: int = 6,
) -> dict[int, Interval]:
    """Predictive-vs-reactive relative gain (with CI) at each prediction horizon.

    Tests the hypothesis that anticipation helps more when we must predict
    further ahead — a horizon sweep is a standard ablation for a predictive
    router.
    """
    settings = settings or get_settings()
    result: dict[int, Interval] = {}
    for horizon in horizons:
        records = collect_delivery_records(
            seeds, settings, epochs=epochs, prediction_horizon=horizon
        )
        result[horizon] = relative_improvement(records)
    return result


def run_rigor(
    seeds: list[int] | None = None,
    settings: Settings | None = None,
    epochs: int = 6,
) -> None:
    """Print a full rigor report (multi-seed CI + per-scenario + relative gain)."""
    settings = settings or get_settings()
    seeds = seeds or [11, 23, 42]
    records = collect_delivery_records(seeds, settings, epochs=epochs)

    print(f"== Multi-seed success rate (95% CI, seeds={seeds}) ==")
    for row in multi_seed_summary(records):
        print(f"  {row.strategy:12s} {row.interval}  (n={row.interval.n})")

    print("\n== Predictive vs reactive relative gain ==")
    gain = relative_improvement(records)
    print(f"  {gain.mean:+.1f}%  (95% CI {gain.low:+.1f}% .. {gain.high:+.1f}%)")

    print("\n== Per-scenario breakdown (success rate) ==")
    print(f"  {'scenario':18s} {'pred':>6s} {'react':>6s} {'hop':>6s} {'gain%':>7s}")
    for g in per_scenario_breakdown(records):
        print(
            f"  {g.scenario_id:18s} {g.predictive:6.3f} {g.reactive:6.3f} "
            f"{g.hop_count:6.3f} {g.relative_gain_pct:+7.1f}"
        )


if __name__ == "__main__":
    run_rigor()
