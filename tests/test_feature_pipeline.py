from uav_routing.data.feature_pipeline import (
    FEATURE_DIM,
    build_sequence_samples,
    temporal_split,
)
from uav_routing.simulation.scenarios import get_scenario
from uav_routing.simulation.simulator import simulate_scenario


def _small_records():
    # Use a real catalog scenario but rely on the simulator's determinism.
    return simulate_scenario(get_scenario("calm_hover"), seed=7)


def test_build_sequence_samples_produces_binary_labels() -> None:
    records = _small_records()
    samples = build_sequence_samples(records, sequence_length=8, prediction_horizon=3)

    assert samples
    assert len(samples[0].features) == 8
    assert len(samples[0].features[0]) == FEATURE_DIM
    assert all(s.label in (0.0, 1.0) for s in samples)


def test_labels_are_not_trivially_constant() -> None:
    # Non-circular labels should include both classes across the corpus.
    records = _small_records()
    samples = build_sequence_samples(records, sequence_length=8, prediction_horizon=5)
    labels = {s.label for s in samples}
    assert labels == {0.0, 1.0}


def test_temporal_split_is_ordered_and_disjoint() -> None:
    records = _small_records()
    train, val, test = temporal_split(records, train_frac=0.7, val_frac=0.15)

    assert train and val and test
    # Every training frame precedes every test frame within a scenario.
    max_train_t = max(r.timestamp for r in train)
    min_test_t = min(r.timestamp for r in test)
    assert max_train_t < min_test_t
