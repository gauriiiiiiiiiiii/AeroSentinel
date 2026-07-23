"""Baseline classifiers used to justify the TCN.

Two contrasting baselines, both on the shared :class:`~.base.SequenceClassifier`
interface so they train and evaluate through the exact same code path as the TCN:

- :class:`LogisticRegressionClassifier` — a *snapshot* model. It sees only the
  final frame of the window, so it captures no temporal dynamics. This is the
  null hypothesis "you don't need sequence modeling"; the TCN must beat it to
  justify its existence.
- :class:`LSTMClassifier` — a recurrent temporal model. It uses the whole
  window, so beating it shows the win is about the TCN's inductive bias /
  efficiency, not merely "any sequence model".
"""

from __future__ import annotations

import torch
from torch import nn

from uav_routing.model.base import SequenceClassifier


class LogisticRegressionClassifier(SequenceClassifier):
    """Linear model on the last frame only — no temporal information used."""

    def __init__(self, input_dim: int) -> None:
        super().__init__(input_dim)
        self.linear = nn.Linear(input_dim, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # Deliberately discard all but the final timestep (snapshot baseline).
        last_frame = x[:, -1, :]
        return self.linear(last_frame)


class LSTMClassifier(SequenceClassifier):
    """LSTM over the full window; last hidden state feeds a linear head."""

    def __init__(self, input_dim: int, hidden_dim: int = 32, num_layers: int = 1) -> None:
        super().__init__(input_dim)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: normalized (batch, seq_len, feature_dim)
        outputs, _ = self.lstm(x)
        last_step = outputs[:, -1, :]  # final timestep's hidden state
        return self.head(last_step)
