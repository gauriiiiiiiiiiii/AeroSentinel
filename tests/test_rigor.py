from uav_routing.experiments.rigor import (
    multi_seed_summary,
    per_scenario_breakdown,
    relative_improvement,
)
from uav_routing.experiments.runner import DeliveryRecord
from uav_routing.experiments.stats import confidence_interval


def test_confidence_interval_shrinks_with_more_agreeing_samples() -> None:
    tight = confidence_interval([0.50, 0.50, 0.50, 0.50])
    spread = confidence_interval([0.10, 0.50, 0.90, 0.50])
    assert tight.half_width == 0.0
    assert spread.half_width > tight.half_width
    assert spread.n == 4


def test_confidence_interval_single_value_has_zero_width() -> None:
    ci = confidence_interval([0.42])
    assert ci.mean == 0.42
    assert ci.half_width == 0.0
    assert ci.n == 1


def _records() -> list[DeliveryRecord]:
    # Two seeds x one scenario; predictive clearly beats reactive.
    rows: list[DeliveryRecord] = []
    for seed in (1, 2):
        rows.append(DeliveryRecord(seed, "s", "predictive", 0.60, 100))
        rows.append(DeliveryRecord(seed, "s", "reactive", 0.50, 100))
        rows.append(DeliveryRecord(seed, "s", "hop_count", 0.45, 100))
    return rows


def test_multi_seed_summary_ranks_predictive_first() -> None:
    summary = multi_seed_summary(_records())
    assert summary[0].strategy == "predictive"
    assert abs(summary[0].interval.mean - 0.60) < 1e-9


def test_relative_improvement_matches_hand_calculation() -> None:
    # (0.60 - 0.50) / 0.50 = 20%
    gain = relative_improvement(_records())
    assert abs(gain.mean - 20.0) < 1e-9


def test_per_scenario_breakdown_reports_gain() -> None:
    breakdown = per_scenario_breakdown(_records())
    assert len(breakdown) == 1
    assert abs(breakdown[0].relative_gain_pct - 20.0) < 1e-9
