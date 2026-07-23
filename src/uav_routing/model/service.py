"""Online inference wrapper around the trained TCN classifier.

Exposes a stable interface for the API and routing engine. The model predicts
P(link fails within horizon); the service also exposes reliability = 1 - P(fail),
which is what the routing cost consumes.
"""

from __future__ import annotations

from pathlib import Path

import torch

from uav_routing.data.feature_pipeline import FEATURE_DIM
from uav_routing.model.tcn import TCNClassifier


class ModelService:
    """Load a trained TCN once and serve failure/reliability predictions."""

    def __init__(self, model_path: str, input_dim: int = FEATURE_DIM) -> None:
        self.model_path = Path(model_path)
        self.input_dim = input_dim
        self.model = TCNClassifier(input_dim=input_dim)
        self.model.eval()
        self.loaded = False

    def load_if_exists(self) -> bool:
        """Load weights if the artifact exists. Returns whether weights loaded."""
        if self.model_path.exists():
            state = torch.load(self.model_path, map_location="cpu")
            self.model.load_state_dict(state)
            self.model.eval()
            self.loaded = True
        return self.loaded

    def predict_failure_proba(self, sequence: list[list[float]]) -> float:
        """P(link fails within horizon) for a single window."""
        return self.predict_failure_proba_batch([sequence])[0]

    def predict_failure_proba_batch(self, sequences: list[list[list[float]]]) -> list[float]:
        """Vectorized failure probabilities for many windows at once."""
        if not sequences:
            return []
        x = torch.tensor(sequences, dtype=torch.float32)
        probs = self.model.predict_proba(x).squeeze(-1)
        return [float(p) for p in probs]

    def predict_reliability(self, sequence: list[list[float]]) -> float:
        """Reliability = 1 - P(fail); this is what routing cost consumes."""
        return 1.0 - self.predict_failure_proba(sequence)
