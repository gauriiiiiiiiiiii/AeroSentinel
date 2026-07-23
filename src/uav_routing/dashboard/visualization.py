"""Topology + route visualization helpers for the dashboard.

Reconstructs a single-timestep view of the swarm and renders it as Graphviz DOT
(which Streamlit draws natively, so no extra rendering dependency). Highlights:

- node positions (from the simulator's geometry),
- links predicted WEAK by the model (dashed/red),
- the route a strategy selected (bold),
- ground-truth failed links (faint).

This is a rendering concern kept separate from the metrics harness in
:mod:`..routing.evaluation`; it recomputes a lightweight per-timestep snapshot
so the dashboard can inspect *why* a route was chosen.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from uav_routing.data.feature_pipeline import _record_to_feature_vector
from uav_routing.data.schemas import TelemetryRecord
from uav_routing.model.service import ModelService
from uav_routing.routing.engine import build_graph

_TOPOLOGY_RANGE_M = 200.0


@dataclass
class TopologySnapshot:
    """Everything needed to draw one timestep."""

    timestep: int
    nodes: list[str]
    edges: list[tuple[str, str]]  # links within range
    reliability: dict[tuple[str, str], float]  # predicted, per edge
    down_edges: set[tuple[str, str]]  # ground-truth failed now
    route: list[str]  # predictive route src->dst (may be empty)
    source: str
    target: str


def _windows_at(
    lookup: dict[tuple[int, str, str], TelemetryRecord],
    edges: list[tuple[str, str]],
    timestep: int,
    sequence_length: int,
) -> dict[tuple[str, str], list[list[float]]]:
    """Trailing feature windows [t-L, t) for each edge, when fully available."""
    windows: dict[tuple[str, str], list[list[float]]] = {}
    for src, tgt in edges:
        frames = [
            _record_to_feature_vector(lookup[(s, src, tgt)])
            for s in range(timestep - sequence_length, timestep)
            if (s, src, tgt) in lookup
        ]
        if len(frames) == sequence_length:
            windows[(src, tgt)] = frames
    return windows


def build_snapshot(
    records: list[TelemetryRecord],
    service: ModelService,
    sequence_length: int,
    timestep: int,
    source: str | None = None,
    target: str | None = None,
) -> TopologySnapshot:
    """Compute a renderable snapshot at ``timestep`` for one scenario's records."""
    lookup: dict[tuple[int, str, str], TelemetryRecord] = {}
    nodes: set[str] = set()
    for r in records:
        lookup[(r.timestamp, r.source, r.target)] = r
        nodes.add(r.source)
        nodes.add(r.target)
    ordered_nodes = sorted(nodes)

    edges: list[tuple[str, str]] = []
    down_edges: set[tuple[str, str]] = set()
    for src in ordered_nodes:
        for tgt in ordered_nodes:
            if src == tgt:
                continue
            record = lookup.get((timestep, src, tgt))
            if record is None or record.distance_m > _TOPOLOGY_RANGE_M:
                continue
            edges.append((src, tgt))
            if not record.link_up:
                down_edges.add((src, tgt))

    windows = _windows_at(lookup, edges, timestep, sequence_length)
    reliability: dict[tuple[str, str], float] = {}
    if windows:
        keys = list(windows)
        probs = service.predict_failure_proba_batch([windows[k] for k in keys])
        for key, p in zip(keys, probs, strict=True):
            reliability[key] = 1.0 - p
    for edge in edges:
        reliability.setdefault(edge, 0.5)

    src = source or ordered_nodes[0]
    tgt = target or ordered_nodes[-1]
    graph = build_graph(ordered_nodes, reliability)
    try:
        route = nx.shortest_path(graph, source=src, target=tgt, weight="weight")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        route = []

    return TopologySnapshot(
        timestep=timestep,
        nodes=ordered_nodes,
        edges=edges,
        reliability=reliability,
        down_edges=down_edges,
        route=route,
        source=src,
        target=tgt,
    )


def snapshot_to_dot(snapshot: TopologySnapshot, weak_threshold: float = 0.5) -> str:
    """Render a snapshot as Graphviz DOT for ``st.graphviz_chart``.

    - source/target nodes are boxed and colored,
    - edges on the chosen route are bold black,
    - links predicted weak (reliability < threshold) are red/dashed,
    - ground-truth down links are faint gray.
    """
    route_edges = {
        (snapshot.route[i], snapshot.route[i + 1]) for i in range(len(snapshot.route) - 1)
    }

    lines = ["digraph topology {", "  rankdir=LR;", '  node [shape=circle, fontsize=10];']
    for node in snapshot.nodes:
        if node == snapshot.source:
            lines.append(f'  "{node}" [shape=box, style=filled, fillcolor="#8ecae6"];')
        elif node == snapshot.target:
            lines.append(f'  "{node}" [shape=box, style=filled, fillcolor="#ffb703"];')
        else:
            lines.append(f'  "{node}";')

    for edge in snapshot.edges:
        src, tgt = edge
        reliability = snapshot.reliability.get(edge, 0.5)
        attrs: list[str] = [f'label="{reliability:.2f}"', "fontsize=8"]

        if edge in route_edges:
            attrs += ['color="#023047"', "penwidth=3"]
        elif edge in snapshot.down_edges:
            attrs += ['color="#bbbbbb"', "style=dotted"]
        elif reliability < weak_threshold:
            attrs += ['color="#d62828"', "style=dashed"]
        else:
            attrs += ['color="#2a9d8f"']

        lines.append(f'  "{src}" -> "{tgt}" [{", ".join(attrs)}];')

    lines.append("}")
    return "\n".join(lines)
