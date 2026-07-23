from uav_routing.simulation.scenarios import (
    SCENARIOS,
    get_scenario,
    total_observation_count,
)
from uav_routing.simulation.simulator import simulate_scenario


def test_catalog_has_eight_scenarios_and_enough_observations() -> None:
    assert len(SCENARIOS) == 8
    # Backs the "463,000+ observations" claim with margin.
    assert total_observation_count() >= 463_000


def test_simulate_scenario_is_deterministic() -> None:
    scenario = get_scenario("sparse_recon")
    a = simulate_scenario(scenario, seed=11)
    b = simulate_scenario(scenario, seed=11)
    assert len(a) == len(b)
    assert a[0] == b[0] and a[-1] == b[-1]


def test_simulated_links_include_both_up_and_down() -> None:
    records = simulate_scenario(get_scenario("failure_storm"), seed=5)
    states = {r.link_up for r in records}
    assert states == {True, False}


def test_observation_count_matches_formula() -> None:
    scenario = get_scenario("calm_hover")
    records = simulate_scenario(scenario, seed=1)
    assert len(records) == scenario.approx_observation_count()
