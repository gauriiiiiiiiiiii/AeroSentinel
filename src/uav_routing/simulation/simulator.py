"""Grounded synthetic telemetry simulator.

Physical model (per scenario):

1.  **Mobility** — node positions evolve each timestep per the scenario's
    :class:`~.scenarios.MobilityPattern`.
2.  **Path loss** — received signal strength (RSSI) follows a log-distance
    path-loss model with log-normal shadowing.
3.  **Latent link quality** — every directed link carries a *hidden* quality
    state ``q_t`` that evolves as an AR(1) process (temporal momentum) around a
    distance/interference-driven mean. This latent state is never observed
    directly.
4.  **Noisy observation** — the telemetry we emit (SNR, historical success) is a
    noisy function of the latent state. A single frame is therefore an unreliable
    read on ``q_t``; the *trajectory* of frames is far more informative — which
    is precisely why a temporal model (TCN) should beat a snapshot classifier.
5.  **Link state / node failure** — whether the link is usable this step is a
    Bernoulli draw on the latent quality, plus independent node-dropout events.

Because the observable features are a *noisy, momentum-carrying* view of a hidden
process, the future-failure label is genuinely predictable from the sequence but
not from any deterministic function of a single row — this is what makes the
labels non-circular.

This module has no NS-3 dependency; :mod:`.ns3_adapter` documents the seam where
real NS-3 traces would enter as :class:`~..data.schemas.TelemetryRecord` streams.
"""

from __future__ import annotations

import numpy as np

from uav_routing.data.schemas import TelemetryRecord
from uav_routing.simulation.scenarios import MobilityPattern, ScenarioConfig

# RF model constants (typical small-UAV 2.4GHz-ish regime, arbitrary but consistent).
_TX_POWER_DBM = 20.0
_PATH_LOSS_EXPONENT = 2.7
_REF_DISTANCE_M = 1.0
_REF_PATH_LOSS_DB = 40.0
_SHADOWING_STD_DB = 3.0
_NOISE_FLOOR_DBM = -95.0

# Latent-quality process constants.
#
# Each link carries a latent *health* level plus a persistent *velocity* (drift).
# Health evolves as  level += velocity, and the velocity has strong momentum so a
# link that is degrading tends to keep degrading. A link FAILS when its health
# crosses below zero. Crucially, whether a link fails within the horizon depends
# on both its current level AND its slope: two links at the same observed level
# but opposite slopes have opposite futures. A snapshot classifier sees only the
# (noisy) level and is blind to the slope, capping its accuracy; a sequence model
# can estimate the slope from the window and predict the crossing. This is the
# structural reason the TCN/LSTM should beat a logistic-regression baseline.
_VELOCITY_MOMENTUM = 0.92  # drift persistence: trends carry across the window
_VELOCITY_DRIVE = 0.04  # pull of velocity toward the distance-driven target
_VELOCITY_NOISE = 0.06  # innovation on the drift
_LEVEL_NOISE = 0.03  # small per-step level jitter
_FAILURE_THRESHOLD = 0.0  # health < threshold => link down

# Per-frame observation noise (level units) on the telemetry the model SEES. Kept
# moderate: the discriminating signal is the window's SLOPE, which a snapshot
# cannot compute at any noise level, so we do not need extreme noise to separate
# the models — only enough that a single frame is an imperfect read of the level.
_OBSERVATION_NOISE = 1.2


def _seed_for(scenario: ScenarioConfig, seed: int) -> int:
    """Derive a stable per-scenario seed from the global seed."""
    # Mix the scenario id deterministically so scenarios differ but stay reproducible.
    return (seed * 1_000_003 + abs(hash(scenario.scenario_id))) % (2**31 - 1)


def _init_positions(rng: np.random.Generator, scenario: ScenarioConfig) -> np.ndarray:
    """Random initial 2D positions within the operating area. Shape (n, 2)."""
    return rng.uniform(0.0, scenario.area_size_m, size=(scenario.node_count, 2))


def _init_headings(rng: np.random.Generator, scenario: ScenarioConfig) -> np.ndarray:
    """Initial heading angles (radians) for directional mobility. Shape (n,)."""
    return rng.uniform(0.0, 2.0 * np.pi, size=scenario.node_count)


def _advance_positions(
    positions: np.ndarray,
    headings: np.ndarray,
    rng: np.random.Generator,
    scenario: ScenarioConfig,
) -> np.ndarray:
    """Return next-step positions for the scenario's mobility pattern.

    ``headings`` is mutated in place for patterns that steer.
    """
    n = scenario.node_count
    speed = scenario.node_speed_mps

    if scenario.mobility is MobilityPattern.STATIC:
        step = rng.normal(0.0, 0.5, size=(n, 2))  # tiny station-keeping jitter
    elif scenario.mobility is MobilityPattern.RANDOM_WALK:
        step = rng.normal(0.0, speed, size=(n, 2))
    elif scenario.mobility is MobilityPattern.WAYPOINT:
        headings += rng.normal(0.0, 0.1, size=n)  # gently varying shared-ish headings
        step = speed * np.stack([np.cos(headings), np.sin(headings)], axis=1)
    elif scenario.mobility is MobilityPattern.SWARM:
        centroid = positions.mean(axis=0)
        cohesion = (centroid - positions) * 0.02  # pull toward centroid
        jitter = rng.normal(0.0, speed * 0.5, size=(n, 2))  # separation/noise
        step = cohesion * speed + jitter
    else:  # pragma: no cover - exhaustive enum
        raise ValueError(f"Unhandled mobility pattern: {scenario.mobility}")

    moved = positions + step
    # Reflect at boundaries to keep the swarm inside the operating area.
    return np.clip(moved, 0.0, scenario.area_size_m)


def _distance_matrix(positions: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distances. Shape (n, n)."""
    diff = positions[:, None, :] - positions[None, :, :]
    return np.sqrt((diff**2).sum(axis=-1))


def _rssi_from_distance(distance: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Log-distance path loss + log-normal shadowing -> RSSI (dBm)."""
    safe_dist = np.maximum(distance, _REF_DISTANCE_M)
    path_loss = _REF_PATH_LOSS_DB + 10.0 * _PATH_LOSS_EXPONENT * np.log10(
        safe_dist / _REF_DISTANCE_M
    )
    shadowing = rng.normal(0.0, _SHADOWING_STD_DB, size=distance.shape)
    return _TX_POWER_DBM - path_loss + shadowing


def simulate_scenario(scenario: ScenarioConfig, seed: int) -> list[TelemetryRecord]:
    """Simulate one scenario end to end and emit per-link telemetry records.

    Returns a flat list of :class:`TelemetryRecord`, ordered by timestep then
    link, with a valid ``link_up`` ground-truth outcome on every row.
    """
    rng = np.random.default_rng(_seed_for(scenario, seed))
    n = scenario.node_count
    nodes = [f"n{i}" for i in range(n)]

    positions = _init_positions(rng, scenario)
    headings = _init_headings(rng, scenario)

    # Latent link HEALTH (level) and its persistent VELOCITY (drift), per link.
    # Start healthy and positive so most links are initially up.
    health = rng.uniform(1.0, 4.0, size=(n, n))
    velocity = rng.normal(0.0, 0.1, size=(n, n))

    records: list[TelemetryRecord] = []

    for t in range(scenario.timestep_count):
        positions = _advance_positions(positions, headings, rng, scenario)
        distance = _distance_matrix(positions)
        clean_rssi = _rssi_from_distance(distance, rng)

        # Distance/interference set the health the link is being pulled toward.
        margin_db = clean_rssi - _NOISE_FLOOR_DBM - scenario.interference_db
        target_health = 0.06 * margin_db - 1.0  # marginal links hover near zero

        # Velocity has strong momentum (trends persist) plus a gentle pull toward
        # the target and volatility-scaled innovation. Then health integrates the
        # velocity, so the WINDOW's slope carries the predictive signal.
        drive = _VELOCITY_DRIVE * (target_health - health)
        vol = scenario.link_volatility
        velocity = (
            _VELOCITY_MOMENTUM * velocity
            + drive
            + rng.normal(0.0, _VELOCITY_NOISE * (0.5 + vol), size=(n, n))
        )
        health = health + velocity + rng.normal(0.0, _LEVEL_NOISE, size=(n, n))

        # Node dropout: if a node fails this step, all its incident links are down.
        node_down = rng.random(n) < scenario.node_failure_rate
        link_alive = ~(node_down[:, None] | node_down[None, :])

        # Ground-truth link state: up iff health clears the failure threshold and
        # neither endpoint dropped out. This is a deterministic threshold crossing
        # on the latent trajectory (not a memoryless Bernoulli), so failures are
        # anticipated by a degrading slope.
        link_up = (health > _FAILURE_THRESHOLD) & link_alive

        # OBSERVED telemetry: a noisy read on the latent health, re-expressed in
        # dB-like units so features stay realistic. A single frame is an imperfect
        # read of the LEVEL and reveals nothing about the SLOPE; the window does.
        obs_health = health + rng.normal(0.0, _OBSERVATION_NOISE, size=(n, n))
        obs_rssi = _NOISE_FLOOR_DBM + (obs_health + 1.0) / 0.06 + scenario.interference_db
        obs_snr = (obs_health + 1.0) / 0.06
        obs_distance = distance + rng.normal(0.0, 5.0, size=(n, n))

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                records.append(
                    TelemetryRecord(
                        timestamp=t,
                        scenario_id=scenario.scenario_id,
                        source=nodes[i],
                        target=nodes[j],
                        rssi=float(obs_rssi[i, j]),
                        snr=float(obs_snr[i, j]),
                        distance_m=float(max(1.0, obs_distance[i, j])),
                        link_up=bool(link_up[i, j]),
                    )
                )

    return records
