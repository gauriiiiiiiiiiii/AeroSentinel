"""Lightweight statistics helpers (no scipy dependency)."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    """A point estimate with a symmetric confidence half-width."""

    mean: float
    half_width: float
    n: int

    @property
    def low(self) -> float:
        return self.mean - self.half_width

    @property
    def high(self) -> float:
        return self.mean + self.half_width

    def __str__(self) -> str:
        return f"{self.mean:.3f} ± {self.half_width:.3f}"


# Two-sided 95% t-critical values for small samples (df = n-1); >=30 -> ~normal.
_T95 = {1: 12.71, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042}


def _t_critical(df: int) -> float:
    """Approximate two-sided 95% t critical value for the given dof."""
    if df <= 0:
        return 0.0
    if df in _T95:
        return _T95[df]
    for key in sorted(_T95):  # nearest tabulated df at or above
        if df <= key:
            return _T95[key]
    return 1.96  # large-sample normal approximation


def confidence_interval(values: list[float], confidence: float = 0.95) -> Interval:
    """95% CI for the mean using the t-distribution (small-sample safe)."""
    n = len(values)
    if n == 0:
        return Interval(0.0, 0.0, 0)
    mean = statistics.fmean(values)
    if n == 1:
        return Interval(mean, 0.0, 1)
    stderr = statistics.stdev(values) / math.sqrt(n)
    return Interval(mean, _t_critical(n - 1) * stderr, n)
