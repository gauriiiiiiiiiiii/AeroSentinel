"""Temporal Convolutional Network for binary link-failure prediction.

Uses stacked dilated *causal* convolutions with residual connections. Causality
matters: prediction at the window end must depend only on past frames, matching
how the model is used online. Dilation grows the receptive field exponentially
so the network sees the whole window with few layers, and parallelizes better
than an RNN over the sequence axis.

Normalization and logit->proba plumbing are inherited from
:class:`~.base.SequenceClassifier`; this module only defines the temporal encoder.
"""

from __future__ import annotations

import torch
from torch import nn

from uav_routing.model.base import SequenceClassifier


class _CausalConvBlock(nn.Module):
    """Dilated causal conv -> ReLU -> dropout, twice, with a residual add."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        # Left-pad by (kernel-1)*dilation and never pad the right, so no future leaks in.
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def _causal(self, conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
        return conv(nn.functional.pad(x, (self.pad, 0)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.dropout(self.relu(self._causal(self.conv1, x)))
        z = self.dropout(self.relu(self._causal(self.conv2, z)))
        return x + z  # residual


class TCNClassifier(SequenceClassifier):
    """Dilated causal TCN emitting a link-failure logit."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        levels: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(input_dim)
        self.input_proj = nn.Conv1d(input_dim, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            _CausalConvBlock(hidden_dim, kernel_size, dilation=2**level, dropout=dropout)
            for level in range(levels)
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: normalized (batch, seq_len, feature_dim)
        z = x.transpose(1, 2)  # -> (batch, feature_dim, seq_len)
        z = self.input_proj(z)
        for block in self.blocks:
            z = block(z)
        pooled = z[:, :, -1]  # last (causal) timestep summarizes the window
        return self.head(pooled)  # (batch, 1) logit
