import math

import networkx as nx


def build_graph(nodes: list[str], reliabilities: dict[tuple[str, str], float]) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)

    for (source, target), reliability in reliabilities.items():
        clamped = max(1e-6, min(0.999999, reliability))
        cost = -math.log(clamped)
        graph.add_edge(source, target, reliability=clamped, weight=cost)

    return graph


def route_predictive(graph: nx.DiGraph, source: str, target: str) -> list[str]:
    """Least-cost path where cost = -log(reliability); prefers reliable links."""
    return nx.shortest_path(graph, source=source, target=target, weight="weight")


def route_success_probability(graph: nx.DiGraph, path: list[str]) -> float:
    probability = 1.0
    for i in range(len(path) - 1):
        probability *= float(graph[path[i]][path[i + 1]]["reliability"])
    return probability
