"""Offline reconciliation helpers for the incomplete 72C comparison."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any


def build_matched_subsets(availability: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Return case identities with completed workflow records for each pair."""
    by_case = {row["case_id"]: row for row in availability}

    def paired(*architectures: str, exclude_uncertain_c: bool = False) -> list[str]:
        selected = []
        for case_id, row in by_case.items():
            if all(
                row.get(arch, {}).get("status")
                in {"completed", "derived", "completed_with_uncertain_invocation"}
                for arch in architectures
            ):
                if exclude_uncertain_c and row.get("C", {}).get("caveat"):
                    continue
                selected.append(case_id)
        return sorted(selected)

    return {
        "A_vs_B": paired("A", "B"),
        "A_vs_C": paired("A", "C", exclude_uncertain_c=True),
        "B_vs_C": paired("B", "C"),
        "A_vs_B_vs_C": paired("A", "B", "C", exclude_uncertain_c=True),
        "C_vs_D": paired("C", "D"),
    }


def explicit_outcome_counts(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """Count assessed labels without treating unavailable/unassessed as failures."""
    values = [row.get(key, "unassessed") for row in rows]
    counts = Counter(values)
    non_applicable = sum(
        1
        for value in values
        if value in {"not_applicable", "unavailable"}
        or value.startswith("not_applicable_")
    )
    unassessed = sum(
        1
        for value in values
        if value.startswith("unassessed") or value == "not_assessed"
    )
    applicable = len(values) - non_applicable
    assessed = applicable - unassessed
    return {
        "scheduled_records": len(values),
        "applicable_denominator": applicable,
        "assessed_denominator": assessed,
        "counts": dict(sorted(counts.items())),
    }


def aggregate_reviews(reviews: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate reviewed criterion outcomes by architecture and dimension."""
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in reviews:
        buckets[(item["architecture_id"], item["criterion_id"])].append(item)
    return {
        f"{architecture}:{criterion}": explicit_outcome_counts(items, "outcome")
        for (architecture, criterion), items in sorted(buckets.items())
    }


def category_coverage(
    benchmark_cases: list[dict[str, Any]], availability: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    states = {row["case_id"]: row for row in availability}
    output: dict[str, dict[str, Any]] = {}
    for case in benchmark_cases:
        category = case["category"]
        bucket = output.setdefault(
            category, {arch: {"available": 0, "scheduled": 0} for arch in "ABCD"}
        )
        for arch in "ABCD":
            bucket[arch]["scheduled"] += 1
            if states[case["case_id"]].get(arch, {}).get("status") in {
                "completed",
                "derived",
            }:
                bucket[arch]["available"] += 1
        bucket.setdefault("ABC_complete", {"available": 0, "scheduled": 0})
        bucket["ABC_complete"]["scheduled"] += 1
        if all(
            states[case["case_id"]].get(arch, {}).get("status") == "completed"
            for arch in "ABC"
        ):
            bucket["ABC_complete"]["available"] += 1
    return output
