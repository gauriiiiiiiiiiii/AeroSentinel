from uav_routing.data.feature_pipeline import FEATURE_DIM
from uav_routing.model.service import ModelService
from uav_routing.routing.engine import (
    build_graph,
    route_predictive,
    route_success_probability,
)
from uav_routing.routing.evaluation import evaluate_delivery
from uav_routing.simulation.scenarios import get_scenario
from uav_routing.simulation.simulator import simulate_scenario


def test_predictive_route_prefers_high_reliability_path() -> None:
    nodes = ["n0", "n1", "n2"]
    # Direct link n0->n2 is unreliable; the two-hop path is strong.
    reliabilities = {
        ("n0", "n1"): 0.99,
        ("n1", "n2"): 0.99,
        ("n0", "n2"): 0.10,
    }
    graph = build_graph(nodes, reliabilities)
    path = route_predictive(graph, source="n0", target="n2")

    assert path == ["n0", "n1", "n2"]
    assert route_success_probability(graph, path) > route_success_probability(graph, ["n0", "n2"])


def test_evaluate_delivery_reports_all_three_strategies() -> None:
    records = simulate_scenario(get_scenario("urban_drift"), seed=3)
    service = ModelService(model_path="does-not-exist.pt", input_dim=FEATURE_DIM)
    service.load_if_exists()  # untrained is fine; we test the harness mechanics

    outcomes = evaluate_delivery(
        records, service=service, sequence_length=8, demands_per_step=2, seed=1
    )
    strategies = {o.strategy for o in outcomes}

    assert strategies == {"hop_count", "reactive", "predictive"}
    assert all(o.trials > 0 for o in outcomes)
    assert all(0.0 <= o.success_rate <= 1.0 for o in outcomes)
