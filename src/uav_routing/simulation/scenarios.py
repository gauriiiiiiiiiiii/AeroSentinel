"""Catalog of UAV flight scenarios.

Each scenario is a physically-motivated configuration of the swarm: how many
drones, how they move, how noisy the RF environment is, and how aggressively
links degrade and nodes drop out. The catalog is the single source of truth for
the "8 flight scenarios" claim and the total observation count.

The parameters here feed the grounded simulator in :mod:`.simulator`. They are
intentionally simulator-agnostic so an NS-3 adapter can consume the same
:class:`ScenarioConfig` (see :mod:`.ns3_adapter`).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class MobilityPattern(StrEnum):
    """How node positions evolve over time."""

    STATIC = "static"  # hovering / station-keeping
    RANDOM_WALK = "random_walk"  # loose, unstructured drift
    WAYPOINT = "waypoint"  # coordinated flight along shared headings
    SWARM = "swarm"  # flocking with cohesion + separation


@dataclass(frozen=True)
class ScenarioConfig:
    """Physical + RF configuration for one flight scenario.

    Attributes:
        scenario_id: Stable, unique identifier used for splitting and logging.
        node_count: Number of UAVs in the swarm.
        timestep_count: Simulated timesteps (each timestep = one telemetry frame).
        area_size_m: Side length of the square operating area, in meters.
        mobility: How nodes move.
        node_speed_mps: Nominal per-timestep speed for mobile patterns.
        comm_range_m: Range at which a link is nominally usable (path-loss knee).
        interference_db: Ambient interference floor; higher = noisier RF.
        link_volatility: How fast latent link quality drifts (0=stable, 1=chaotic).
        node_failure_rate: Per-node, per-timestep probability of a dropout event.
    """

    scenario_id: str
    node_count: int
    timestep_count: int
    area_size_m: float
    mobility: MobilityPattern
    node_speed_mps: float
    comm_range_m: float
    interference_db: float
    link_volatility: float
    node_failure_rate: float

    def approx_observation_count(self) -> int:
        """Directed link-observations this scenario emits (n*(n-1)*timesteps)."""
        return self.node_count * (self.node_count - 1) * self.timestep_count


# Eight scenarios spanning benign -> adversarial conditions. Node counts and
# timesteps are tuned so the catalog totals >463k directed observations, and so
# the swarm exercises static/mobile, sparse/dense, calm/noisy, and
# stable/failure-prone regimes for generalization testing.
SCENARIOS: tuple[ScenarioConfig, ...] = (
    ScenarioConfig(
        scenario_id="calm_hover",
        node_count=10,
        timestep_count=600,
        area_size_m=400.0,
        mobility=MobilityPattern.STATIC,
        node_speed_mps=0.0,
        comm_range_m=180.0,
        interference_db=2.0,
        link_volatility=0.05,
        node_failure_rate=0.002,
    ),
    ScenarioConfig(
        scenario_id="urban_drift",
        node_count=12,
        timestep_count=650,
        area_size_m=500.0,
        mobility=MobilityPattern.RANDOM_WALK,
        node_speed_mps=6.0,
        comm_range_m=160.0,
        interference_db=6.0,
        link_volatility=0.20,
        node_failure_rate=0.006,
    ),
    ScenarioConfig(
        scenario_id="coordinated_survey",
        node_count=14,
        timestep_count=700,
        area_size_m=650.0,
        mobility=MobilityPattern.WAYPOINT,
        node_speed_mps=10.0,
        comm_range_m=170.0,
        interference_db=4.0,
        link_volatility=0.15,
        node_failure_rate=0.004,
    ),
    ScenarioConfig(
        scenario_id="dense_swarm",
        node_count=18,
        timestep_count=650,
        area_size_m=450.0,
        mobility=MobilityPattern.SWARM,
        node_speed_mps=8.0,
        comm_range_m=150.0,
        interference_db=8.0,
        link_volatility=0.25,
        node_failure_rate=0.007,
    ),
    ScenarioConfig(
        scenario_id="sparse_recon",
        node_count=8,
        timestep_count=700,
        area_size_m=900.0,
        mobility=MobilityPattern.WAYPOINT,
        node_speed_mps=12.0,
        comm_range_m=200.0,
        interference_db=5.0,
        link_volatility=0.18,
        node_failure_rate=0.005,
    ),
    ScenarioConfig(
        scenario_id="high_interference",
        node_count=12,
        timestep_count=650,
        area_size_m=500.0,
        mobility=MobilityPattern.RANDOM_WALK,
        node_speed_mps=7.0,
        comm_range_m=140.0,
        interference_db=14.0,
        link_volatility=0.35,
        node_failure_rate=0.010,
    ),
    ScenarioConfig(
        scenario_id="fast_transit",
        node_count=14,
        timestep_count=700,
        area_size_m=700.0,
        mobility=MobilityPattern.WAYPOINT,
        node_speed_mps=18.0,
        comm_range_m=175.0,
        interference_db=7.0,
        link_volatility=0.30,
        node_failure_rate=0.008,
    ),
    ScenarioConfig(
        scenario_id="failure_storm",
        node_count=16,
        timestep_count=650,
        area_size_m=550.0,
        mobility=MobilityPattern.SWARM,
        node_speed_mps=9.0,
        comm_range_m=155.0,
        interference_db=11.0,
        link_volatility=0.40,
        node_failure_rate=0.015,
    ),
)


def get_scenario(scenario_id: str) -> ScenarioConfig:
    """Look up a scenario by id, raising a clear error if unknown."""
    for scenario in SCENARIOS:
        if scenario.scenario_id == scenario_id:
            return scenario
    known = ", ".join(s.scenario_id for s in SCENARIOS)
    raise KeyError(f"Unknown scenario_id '{scenario_id}'. Known: {known}")


def total_observation_count() -> int:
    """Total directed link-observations across the full catalog."""
    return sum(s.approx_observation_count() for s in SCENARIOS)
