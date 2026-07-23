"""Empirical packet-delivery evaluation across routing strategies.

This is where the headline metric ("route success rate") is honestly measured.
Rather than scoring a path by a product of assumed reliabilities, we replay a
scenario's *ground-truth* link states and, at many timesteps, ask each strategy
to route a source->destination demand, then check whether the chosen path would
actually deliver (every hop up at that timestep).

Strategies differ only in the information they use to choose the path:

- ``hop_count``  : minimize hops over the topology (link quality ignored).
- ``reactive``   : minimize hops, but avoid links observed to have failed at the
                   previous timestep (react after a failure is seen).
- ``predictive`` : minimize -log(predicted reliability) using the TCN's
                   forward-looking failure probability from the trailing window.

Because ``predictive`` anticipates failures the reactive policy only learns about
after they happen, it should deliver more packets under volatile conditions.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from random import Random

import networkx as nx

from uav_routing.data.feature_pipeline import _record_to_feature_vector
from uav_routing.data.schemas import TelemetryRecord
from uav_routing.model.service import ModelService
from uav_routing.routing.engine import build_graph

# A link "exists" in the topology when nodes are within communication range.
_TOPOLOGY_RANGE_M = 200.0


@dataclass(frozen=True)
class StrategyOutcome:
    """Aggregate delivery result for one strategy over all trials."""

    strategy: str
    trials: int
    delivered: int

    @property
    def success_rate(self) -> float:
        return self.delivered / self.trials if self.trials else 0.0


@dataclass
class _TimestepView:
    """Everything the strategies need to decide routes at one timestep."""

    nodes: list[str]
    up_edges: set[tuple[str, str]]  # ground-truth usable links now
    topology_edges: set[tuple[str, str]]  # links that physically exist now
    prev_failed_edges: set[tuple[str, str]]  # links seen failed at t-1
    windows: dict[tuple[str, str], list[list[float]]]  # trailing features per edge


def _index_records(
    records: list[TelemetryRecord],
) -> tuple[list[int], dict[tuple[int, str, str], TelemetryRecord], list[str]]:
    """Index records by timestep for one scenario. Returns (timesteps, lookup, nodes)."""
    lookup: dict[tuple[int, str, str], TelemetryRecord] = {}
    nodes: set[str] = set()
    timesteps: set[int] = set()
    for r in records:
        lookup[(r.timestamp, r.source, r.target)] = r
        nodes.add(r.source)
        nodes.add(r.target)
        timesteps.add(r.timestamp)
    return sorted(timesteps), lookup, sorted(nodes)


def _build_timestep_view(
    t: int,
    nodes: list[str],
    lookup: dict[tuple[int, str, str], TelemetryRecord],
    sequence_length: int,
) -> _TimestepView:
    """Assemble ground-truth + trailing-window info for timestep ``t``."""
    up_edges: set[tuple[str, str]] = set()
    topology_edges: set[tuple[str, str]] = set()
    prev_failed_edges: set[tuple[str, str]] = set()
    windows: dict[tuple[str, str], list[list[float]]] = {}

    for src in nodes:
        for tgt in nodes:
            if src == tgt:
                continue
            record = lookup.get((t, src, tgt))
            if record is None:
                continue
            if record.distance_m <= _TOPOLOGY_RANGE_M:
                topology_edges.add((src, tgt))
            if record.link_up:
                up_edges.add((src, tgt))

            prev = lookup.get((t - 1, src, tgt))
            if prev is not None and not prev.link_up:
                prev_failed_edges.add((src, tgt))

            # Trailing observable window [t-seq_len, t) for the model.
            frames = [
                _record_to_feature_vector(lookup[(s, src, tgt)])
                for s in range(t - sequence_length, t)
                if (s, src, tgt) in lookup
            ]
            if len(frames) == sequence_length:
                windows[(src, tgt)] = frames

    return _TimestepView(nodes, up_edges, topology_edges, prev_failed_edges, windows)


def _delivered(view: _TimestepView, path: list[str] | None) -> bool:
    """A packet is delivered iff every hop on the path is up right now."""
    if not path or len(path) < 2:
        return False
    return all((path[i], path[i + 1]) in view.up_edges for i in range(len(path) - 1))


def _shortest_or_none(
    graph: nx.DiGraph, src: str, tgt: str, weight: str | None
) -> list[str] | None:
    try:
        return nx.shortest_path(graph, source=src, target=tgt, weight=weight)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


def _hop_topology_graph(view: _TimestepView) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(view.nodes)
    graph.add_edges_from(view.topology_edges)
    return graph


def _predictive_path(
    view: _TimestepView, service: ModelService, src: str, tgt: str
) -> list[str] | None:
    """Route by predicted reliability; fall back to topology for edges w/o a window."""
    edges = list(view.topology_edges)
    if not edges:
        return None
    windows = [view.windows.get(edge) for edge in edges]
    scored = [(e, w) for e, w in zip(edges, windows, strict=True) if w is not None]

    reliabilities: dict[tuple[str, str], float] = {}
    if scored:
        probs = service.predict_failure_proba_batch([w for _, w in scored])
        for (edge, _), p in zip(scored, probs, strict=True):
            reliabilities[edge] = 1.0 - p
    # Edges without a full window get a neutral prior so they stay routable.
    for edge in edges:
        reliabilities.setdefault(edge, 0.5)

    graph = build_graph(view.nodes, reliabilities)
    return _shortest_or_none(graph, src, tgt, weight="weight")


def evaluate_delivery(
    records: list[TelemetryRecord],
    service: ModelService,
    sequence_length: int,
    demands_per_step: int = 3,
    seed: int = 0,
    warmup: int | None = None,
) -> list[StrategyOutcome]:
    """Replay one scenario and measure delivery rate per strategy.

    ``records`` must belong to a single scenario. ``warmup`` timesteps are
    skipped so the model always has a full trailing window (defaults to
    ``sequence_length``).
    """
    timesteps, lookup, nodes = _index_records(records)
    if len(nodes) < 2:
        return []
    warmup = sequence_length if warmup is None else warmup
    rng = Random(seed)

    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # strategy -> [trials, delivered]

    for t in timesteps:
        if t < warmup:
            continue
        view = _build_timestep_view(t, nodes, lookup, sequence_length)
        hop_graph = _hop_topology_graph(view)

        reactive_graph = hop_graph.copy()
        reactive_graph.remove_edges_from(view.prev_failed_edges)

        for _ in range(demands_per_step):
            src, tgt = rng.sample(nodes, 2)

            paths = {
                "hop_count": _shortest_or_none(hop_graph, src, tgt, weight=None),
                "reactive": _shortest_or_none(reactive_graph, src, tgt, weight=None),
                "predictive": _predictive_path(view, service, src, tgt),
            }
            for strategy, path in paths.items():
                counts[strategy][0] += 1
                counts[strategy][1] += int(_delivered(view, path))

    return [
        StrategyOutcome(strategy, trials, delivered)
        for strategy, (trials, delivered) in counts.items()
    ]
