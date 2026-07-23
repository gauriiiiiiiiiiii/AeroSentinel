"""Shared base for sequence link-failure classifiers.

Every model in the platform (TCN, LSTM, logistic regression) predicts a single
link-failure logit from a window of shape ``(batch, seq_len, feature_dim)`` and
shares the same online contract. Rather than reimplement feature standardization
and ``predict_proba`` per model, they all subclass :class:`SequenceClassifier`:

- normalization stats live in fixed buffers so identical scaling is applied at
  train and inference time,
- subclasses implement only :meth:`encode` (window -> logit),
- the trainer, metrics, and :class:`~.service.ModelService` treat them uniformly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn


class SequenceClassifier(nn.Module, ABC):
    """Base class: normalization + logit->proba plumbing shared by all models."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        # Identity normalization until fitted on the training split.
        self.register_buffer("feature_mean", torch.zeros(input_dim))
        self.register_buffer("feature_std", torch.ones(input_dim))

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Install feature standardization stats (fitted on train only)."""
        self.feature_mean.copy_(mean)
        self.feature_std.copy_(std.clamp_min(1e-6))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Standardize a ``(batch, seq_len, feature_dim)`` window."""
        return (x - self.feature_mean) / self.feature_std

    @abstractmethod
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Map a NORMALIZED window to a ``(batch, 1)`` logit."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(self.normalize(x))

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """P(link fails within horizon) for a batch of windows."""
        return torch.sigmoid(self.forward(x))
