"""Build multi-scenario telemetry corpora from the grounded simulator."""

from __future__ import annotations

from collections.abc import Iterable

from uav_routing.data.schemas import TelemetryRecord
from uav_routing.simulation.scenarios import SCENARIOS, ScenarioConfig
from uav_routing.simulation.simulator import simulate_scenario


def build_corpus(
    seed: int,
    scenarios: Iterable[ScenarioConfig] = SCENARIOS,
) -> list[TelemetryRecord]:
    """Simulate every scenario and concatenate their telemetry into one corpus."""
    corpus: list[TelemetryRecord] = []
    for scenario in scenarios:
        corpus.extend(simulate_scenario(scenario, seed=seed))
    return corpus
