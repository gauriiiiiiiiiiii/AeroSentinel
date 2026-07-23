"""Train sequence link-failure classifiers with MLflow tracking.

The core entry point :func:`train_classifier` trains ANY
:class:`~.base.SequenceClassifier` (TCN, LSTM, logistic regression) through one
code path: fit feature normalization on the training split only, train with
class-weighted BCE (failures are the minority class), and log AUC / Brier / ECE
plus loss curves to MLflow. :func:`train_tcn` is a thin convenience wrapper.
"""

from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from uav_routing.core.settings import Settings
from uav_routing.data.schemas import SequenceSample
from uav_routing.model.base import SequenceClassifier
from uav_routing.model.dataset import SequenceDataset
from uav_routing.model.metrics import brier_score, expected_calibration_error, roc_auc
from uav_routing.model.tcn import TCNClassifier


def _fit_normalization(samples: list[SequenceSample]) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-feature mean/std over all timesteps in the training samples."""
    stacked = np.array([frame for s in samples for frame in s.features], dtype=np.float64)
    mean = torch.tensor(stacked.mean(axis=0), dtype=torch.float32)
    std = torch.tensor(stacked.std(axis=0), dtype=torch.float32)
    return mean, std


def _pos_weight(samples: list[SequenceSample]) -> torch.Tensor:
    """BCE positive-class weight = (#neg / #pos) to counter class imbalance."""
    pos = sum(1 for s in samples if s.label >= 0.5)
    neg = len(samples) - pos
    weight = (neg / pos) if pos > 0 else 1.0
    return torch.tensor([weight], dtype=torch.float32)


@torch.no_grad()
def evaluate(model: SequenceClassifier, loader: DataLoader) -> dict[str, float]:
    """Compute AUC / Brier / ECE over a data loader."""
    model.eval()
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    for x, y in loader:
        probs = model.predict_proba(x).squeeze(-1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(y.squeeze(-1).cpu().numpy())
    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    return {
        "auc": roc_auc(labels, probs),
        "brier": brier_score(labels, probs),
        "ece": expected_calibration_error(labels, probs),
    }


def train_classifier(
    model: SequenceClassifier,
    train_samples: list[SequenceSample],
    val_samples: list[SequenceSample],
    settings: Settings,
    epochs: int = 10,
    batch_size: int = 128,
    run_name: str = "training",
    save_path: str | None = None,
) -> SequenceClassifier:
    """Train any SequenceClassifier and (optionally) persist its weights.

    ``save_path`` defaults to ``settings.model_path``. Pass a distinct path when
    training multiple models so they don't overwrite each other.
    """
    if not train_samples:
        raise ValueError("Training samples are required.")

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    train_loader = DataLoader(SequenceDataset(train_samples), batch_size=batch_size, shuffle=True)
    val_loader = (
        DataLoader(SequenceDataset(val_samples), batch_size=batch_size, shuffle=False)
        if val_samples
        else None
    )

    model.set_normalization(*_fit_normalization(train_samples))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=_pos_weight(train_samples))

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "model_class": type(model).__name__,
                "sequence_length": settings.sequence_length,
                "prediction_horizon": settings.prediction_horizon,
                "epochs": epochs,
                "batch_size": batch_size,
                "input_dim": model.input_dim,
                "train_samples": len(train_samples),
            }
        )

        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            for x, y in train_loader:
                optimizer.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())

            mlflow.log_metric("train_loss", total_loss / max(1, len(train_loader)), step=epoch)

            if val_loader is not None:
                for name, value in evaluate(model, val_loader).items():
                    mlflow.log_metric(f"val_{name}", value, step=epoch)

        target = Path(save_path or settings.model_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), target)
        mlflow.log_artifact(str(target))

    model.eval()
    return model


def train_tcn(
    train_samples: list[SequenceSample],
    val_samples: list[SequenceSample],
    settings: Settings,
    epochs: int = 10,
    batch_size: int = 128,
    run_name: str = "tcn_training",
) -> TCNClassifier:
    """Convenience wrapper: build and train the default TCN classifier."""
    model = TCNClassifier(input_dim=len(train_samples[0].features[0]))
    trained = train_classifier(
        model, train_samples, val_samples, settings, epochs, batch_size, run_name
    )
    assert isinstance(trained, TCNClassifier)
    return trained
