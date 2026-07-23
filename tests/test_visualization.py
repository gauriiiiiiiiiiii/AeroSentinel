from uav_routing.dashboard.visualization import build_snapshot, snapshot_to_dot
from uav_routing.data.feature_pipeline import FEATURE_DIM
from uav_routing.model.service import ModelService
from uav_routing.simulation.scenarios import get_scenario
from uav_routing.simulation.simulator import simulate_scenario


def test_snapshot_and_dot_are_wellformed() -> None:
    records = simulate_scenario(get_scenario("urban_drift"), seed=3)
    service = ModelService(model_path="none.pt", input_dim=FEATURE_DIM)
    service.load_if_exists()  # untrained is fine for structural checks

    snapshot = build_snapshot(records, service, sequence_length=16, timestep=40)

    assert snapshot.nodes
    # Every in-range edge has a predicted reliability in [0, 1].
    assert all(0.0 <= v <= 1.0 for v in snapshot.reliability.values())
    assert set(snapshot.reliability) >= set(snapshot.edges)

    dot = snapshot_to_dot(snapshot)
    assert dot.startswith("digraph topology")
    assert dot.strip().endswith("}")
    # Source/target styled as boxes.
    assert f'"{snapshot.source}" [shape=box' in dot


def test_route_edges_are_bold_when_a_path_exists() -> None:
    records = simulate_scenario(get_scenario("calm_hover"), seed=1)
    service = ModelService(model_path="none.pt", input_dim=FEATURE_DIM)
    snapshot = build_snapshot(records, service, sequence_length=16, timestep=30)
    dot = snapshot_to_dot(snapshot)
    if len(snapshot.route) >= 2:
        assert "penwidth=3" in dot
