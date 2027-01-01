"""Numerically stable helpers for paired randomisation summaries."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def sign_flip_tail_probability(
    null_statistics: Sequence[float] | np.ndarray,
    observed_statistic: float,
    *,
    plus_one: bool = True,
) -> float:
    """Count mathematical ties in a two-sided Monte Carlo sign-flip tail.

    The tolerance only compensates for floating-point summation differences. It
    scales with the compared statistics and does not alter the permutation sample.
    """
    null = np.abs(np.asarray(null_statistics, dtype=np.float64))
    observed = abs(float(observed_statistic))
    if null.ndim != 1 or not len(null) or not np.isfinite(null).all():
        raise ValueError("null statistics must be a nonempty finite vector")
    if not np.isfinite(observed):
        raise ValueError("observed statistic must be finite")
    tolerance = 1e-12 * max(1.0, observed, float(np.max(null)))
    extreme = int(np.count_nonzero(null + tolerance >= observed))
    return (extreme + int(plus_one)) / (len(null) + int(plus_one))
