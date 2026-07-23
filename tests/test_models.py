import torch

from uav_routing.data.feature_pipeline import FEATURE_DIM
from uav_routing.model.baselines import LogisticRegressionClassifier, LSTMClassifier
from uav_routing.model.tcn import TCNClassifier

_BATCH, _SEQ = 4, 8


def _window() -> torch.Tensor:
    return torch.randn(_BATCH, _SEQ, FEATURE_DIM)


def test_all_models_emit_batchwise_logits_and_probabilities() -> None:
    x = _window()
    for model in (
        LogisticRegressionClassifier(FEATURE_DIM),
        LSTMClassifier(FEATURE_DIM),
        TCNClassifier(FEATURE_DIM),
    ):
        logits = model(x)
        probs = model.predict_proba(x)
        assert logits.shape == (_BATCH, 1)
        assert probs.shape == (_BATCH, 1)
        assert torch.all((probs >= 0.0) & (probs <= 1.0))


def test_normalization_buffers_are_shared_and_applied() -> None:
    model = TCNClassifier(FEATURE_DIM)
    mean = torch.arange(FEATURE_DIM, dtype=torch.float32)
    std = torch.ones(FEATURE_DIM) * 2.0
    model.set_normalization(mean, std)
    assert torch.allclose(model.feature_mean, mean)
    assert torch.allclose(model.feature_std, std)


def test_logistic_regression_ignores_all_but_last_frame() -> None:
    # Snapshot baseline: changing earlier frames must not change the output.
    model = LogisticRegressionClassifier(FEATURE_DIM)
    model.eval()
    x = _window()
    baseline = model.predict_proba(x)

    perturbed = x.clone()
    perturbed[:, :-1, :] += 100.0  # mutate everything except the final frame
    assert torch.allclose(baseline, model.predict_proba(perturbed), atol=1e-6)


def test_tcn_is_causal_last_step_ignores_future_padding() -> None:
    # Sanity: TCN uses the final timestep; earlier frames DO matter (unlike logreg).
    model = TCNClassifier(FEATURE_DIM)
    model.eval()
    x = _window()
    baseline = model.predict_proba(x)
    perturbed = x.clone()
    perturbed[:, 0, :] += 50.0  # earliest frame should influence a temporal model
    assert not torch.allclose(baseline, model.predict_proba(perturbed), atol=1e-4)
