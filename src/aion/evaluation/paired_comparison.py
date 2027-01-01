"""Small deterministic paired summaries for retrieval experiments."""

from __future__ import annotations

import random
import statistics
from collections.abc import Sequence


def paired_metric_summary(
    left: Sequence[float],
    right: Sequence[float],
    *,
    seed: int = 1202,
    bootstrap_replicates: int = 10_000,
) -> dict[str, object]:
    """Summarize right-minus-left differences with a paired percentile CI."""
    if len(left) != len(right) or not left:
        raise ValueError("paired metric inputs must have equal nonzero length")
    if bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates must be positive")
    differences = tuple(float(b - a) for a, b in zip(left, right, strict=True))
    rng = random.Random(seed)
    count = len(differences)
    means = sorted(
        statistics.fmean(rng.choices(differences, k=count))
        for _ in range(bootstrap_replicates)
    )
    lower_index = max(0, int(0.025 * bootstrap_replicates))
    upper_index = min(bootstrap_replicates - 1, int(0.975 * bootstrap_replicates))
    return {
        "paired_cases": count,
        "direction": "right_minus_left",
        "mean_difference": statistics.fmean(differences),
        "median_difference": statistics.median(differences),
        "improved_cases": sum(value > 0 for value in differences),
        "tied_cases": sum(value == 0 for value in differences),
        "worsened_cases": sum(value < 0 for value in differences),
        "bootstrap": {
            "method": "paired_query_percentile_v1",
            "seed": seed,
            "replicates": bootstrap_replicates,
            "confidence": 0.95,
            "lower": means[lower_index],
            "upper": means[upper_index],
        },
    }
