"""Streamlit dashboard: compare strategies and inspect model + routing behavior."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from uav_routing.core.settings import get_settings
from uav_routing.dashboard.visualization import build_snapshot, snapshot_to_dot
from uav_routing.experiments.runner import run_experiment
from uav_routing.model.service import ModelService
from uav_routing.simulation.scenarios import SCENARIOS, get_scenario, total_observation_count
from uav_routing.simulation.simulator import simulate_scenario

st.set_page_config(page_title="AeroSentinel Dashboard", layout="wide")
st.title("AeroSentinel — Predictive UAV Routing")
st.caption("Predictive vs reactive vs hop-count delivery on grounded synthetic scenarios")

settings = get_settings()

with st.sidebar:
    st.header("Settings")
    seed = st.number_input("Seed", min_value=0, max_value=100_000, value=settings.seed, step=1)
    epochs = st.slider("Training epochs", min_value=1, max_value=20, value=5)
    st.metric("Scenarios", len(SCENARIOS))
    st.metric("Total observations", f"{total_observation_count():,}")

comparison_tab, topology_tab, catalog_tab = st.tabs(
    ["Strategy comparison", "Topology & routes", "Scenario catalog"]
)

with comparison_tab:
    st.subheader("Route success rate by strategy")
    if st.button("Train + evaluate", type="primary"):
        with st.spinner("Simulating, training TCN, replaying delivery..."):
            reports = run_experiment(seeds=[int(seed)], epochs=int(epochs))
        frame = pd.DataFrame(
            [
                {
                    "strategy": r.strategy,
                    "success_rate": r.mean_success_rate,
                    "std": r.std_success_rate,
                    "trials": r.total_trials,
                }
                for r in reports
            ]
        )
        st.dataframe(frame, use_container_width=True)
        st.bar_chart(frame.set_index("strategy")["success_rate"])

        by_strategy = {r.strategy: r.mean_success_rate for r in reports}
        if "predictive" in by_strategy and "reactive" in by_strategy:
            pred, react = by_strategy["predictive"], by_strategy["reactive"]
            rel = (pred - react) / react * 100 if react else 0.0
            st.metric("Predictive vs reactive", f"{pred:.1%}", delta=f"{rel:+.1f}% relative")

with topology_tab:
    st.subheader("Network topology at a timestep")
    st.caption(
        "Bold = chosen predictive route · red dashed = predicted-weak link · "
        "dotted gray = actually-down link · edge labels = predicted reliability."
    )
    scenario_id = st.selectbox("Scenario", [s.scenario_id for s in SCENARIOS])
    scenario = get_scenario(scenario_id)
    timestep = st.slider(
        "Timestep",
        min_value=settings.sequence_length,
        max_value=scenario.timestep_count - 1,
        value=min(scenario.timestep_count - 1, settings.sequence_length + 50),
    )

    if st.button("Render snapshot"):
        with st.spinner("Simulating scenario and scoring links..."):
            records = simulate_scenario(scenario, seed=int(seed))
            service = ModelService(model_path=settings.model_path)
            service.load_if_exists()
            if not service.loaded:
                st.warning(
                    "No trained model found — run 'Train + evaluate' first for real predictions."
                )
            snapshot = build_snapshot(
                records, service, settings.sequence_length, timestep=int(timestep)
            )
        st.graphviz_chart(snapshot_to_dot(snapshot))

        weak = sum(1 for r in snapshot.reliability.values() if r < 0.5)
        col1, col2, col3 = st.columns(3)
        col1.metric("Links in range", len(snapshot.edges))
        col2.metric("Predicted weak", weak)
        col3.metric("Actually down", len(snapshot.down_edges))
        st.write(f"Predictive route {snapshot.source} → {snapshot.target}: "
                 f"{' → '.join(snapshot.route) if snapshot.route else 'no path'}")

with catalog_tab:
    st.subheader("Scenario catalog")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "scenario": s.scenario_id,
                    "nodes": s.node_count,
                    "steps": s.timestep_count,
                    "mobility": s.mobility.value,
                    "interference_db": s.interference_db,
                    "volatility": s.link_volatility,
                    "observations": s.approx_observation_count(),
                }
                for s in SCENARIOS
            ]
        ),
        use_container_width=True,
    )
