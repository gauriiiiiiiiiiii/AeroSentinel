"""Backward-compatible shim for the legacy synthetic-telemetry entry point.

The real physics now lives in :mod:`.simulator` (grounded latent-state model)
and scenario definitions in :mod:`.scenarios`. This module preserves the old
call sites by delegating to a single named scenario, so nothing that imported
``generate_synthetic_telemetry`` breaks. Prefer :func:`.simulator.simulate_scenario`
or :func:`.dataset_builder.build_corpus` in new code.
"""

from __future__ import annotations

from dataclasses import dataclass

from uav_routing.data.schemas import TelemetryRecord
from uav_routing.simulation.scenarios import get_scenario
from uav_routing.simulation.simulator import simulate_scenario


@dataclass
class SyntheticScenarioConfig:
    """Legacy config; ``scenario_id`` selects a scenario from the catalog."""

    scenario_id: str = "calm_hover"


def generate_synthetic_telemetry(
    config: SyntheticScenarioConfig, seed: int
) -> list[TelemetryRecord]:
    """Delegate to the grounded simulator for the named catalog scenario."""
    return simulate_scenario(get_scenario(config.scenario_id), seed=seed)
