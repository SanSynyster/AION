"""Small deterministic helpers for sparse/dense retrieval comparisons."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

from aion.evaluation.paired_comparison import paired_metric_summary


def validate_capture_population(
    rows: Sequence[Mapping[str, object]],
    expected_query_ids: Sequence[str],
    *,
    configuration_key: str,
    partition: str = "train",
    allow_failures: bool = False,
) -> dict[str, Mapping[str, object]]:
    """Index captures by query identity and reject incomplete/ambiguous populations."""
    expected = set(expected_query_ids)
    if len(expected) != len(expected_query_ids):
        raise ValueError("expected query IDs must be unique")
    indexed: dict[str, Mapping[str, object]] = {}
    for row in rows:
        if row.get("configuration_key") != configuration_key:
            continue
        if row.get("partition", partition) != partition:
            raise ValueError("capture partition differs from the declared partition")
        query_id = str(row.get("query_id", ""))
        if query_id in indexed:
            raise ValueError(f"duplicate capture for query {query_id}")
        indexed[query_id] = row
    missing = expected - set(indexed)
    extra = set(indexed) - expected
    if missing or extra:
        raise ValueError(
            f"capture population mismatch: missing={len(missing)} extra={len(extra)}"
        )
    if not allow_failures:
        failed = [
            query_id
            for query_id, row in indexed.items()
            if row.get("execution_status", row.get("status")) != "succeeded"
        ]
        if failed:
            raise ValueError(f"capture contains {len(failed)} failed queries")
    return indexed


def ranked_document_ids(row: Mapping[str, object], depth: int) -> tuple[str, ...]:
    """Return a validated unique document prefix from either capture schema."""
    ranked = row.get("document_ranked")
    if ranked is None:
        ranked = row.get("ranked")
    if not isinstance(ranked, list):
        raise TypeError("capture lacks a ranked document list")
    values = ranked[:depth]
    output = []
    for expected_rank, item in enumerate(values, 1):
        if not isinstance(item, dict) or item.get("rank") != expected_rank:
            raise ValueError("capture ranks must be contiguous and one-based")
        doc_id = str(item.get("document_id", ""))
        if not doc_id:
            raise ValueError("ranked document lacks its canonical source ID")
        output.append(doc_id)
    if len(output) != len(set(output)):
        raise ValueError("ranked document capture contains duplicate documents")
    return tuple(output)


def ranked_chunk_ids(row: Mapping[str, object], depth: int) -> tuple[str, ...]:
    ranked = row.get("passage_ranked")
    if not isinstance(ranked, list):
        raise TypeError("capture lacks a ranked passage list")
    values = ranked[:depth]
    output = []
    for expected_rank, item in enumerate(values, 1):
        if not isinstance(item, dict) or item.get("rank") != expected_rank:
            raise ValueError("capture ranks must be contiguous and one-based")
        chunk_id = str(item.get("chunk_id", ""))
        if not chunk_id:
            raise ValueError("ranked passage lacks canonical chunk identity")
        output.append(chunk_id)
    if len(output) != len(set(output)):
        raise ValueError("ranked passage capture contains duplicate chunks")
    return tuple(output)


def complementarity_summary(
    sparse_ids: Mapping[str, Sequence[str]],
    dense_ids: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    *,
    cutoff: int,
) -> dict[str, object]:
    """Summarize query hits, relevant links, and candidate overlap on paired IDs."""
    if cutoff < 1:
        raise ValueError("cutoff must be positive")
    common = sorted(set(sparse_ids) & set(dense_ids) & set(qrels))
    if not common:
        raise ValueError("no paired judged queries")
    query_categories = Counter()
    relevant_categories = Counter()
    jaccards = []
    intersections = unions = 0
    relevant_intersections = relevant_unions = total_relevant = 0
    sparse_recovered = dense_recovered = 0
    union_recovered = 0
    query_union_recalls = []
    sparse_incremental = dense_incremental = 0
    for query_id in common:
        relevant = {doc for doc, grade in qrels[query_id].items() if grade > 0}
        if not relevant:
            continue
        sparse = set(sparse_ids[query_id][:cutoff])
        dense = set(dense_ids[query_id][:cutoff])
        sparse_relevant = sparse & relevant
        dense_relevant = dense & relevant
        union_relevant = sparse_relevant | dense_relevant
        shared_relevant = sparse_relevant & dense_relevant
        query_categories[
            "both"
            if sparse_relevant and dense_relevant
            else "sparse_only"
            if sparse_relevant
            else "dense_only"
            if dense_relevant
            else "neither"
        ] += 1
        relevant_categories["shared"] += len(shared_relevant)
        relevant_categories["sparse_only"] += len(sparse_relevant - dense_relevant)
        relevant_categories["dense_only"] += len(dense_relevant - sparse_relevant)
        relevant_categories["neither"] += len(relevant - union_relevant)
        intersections += len(sparse & dense)
        unions += len(sparse | dense)
        jaccards.append(
            len(sparse & dense) / len(sparse | dense) if sparse | dense else 1.0
        )
        relevant_intersections += len(shared_relevant)
        relevant_unions += len(union_relevant)
        total_relevant += len(relevant)
        sparse_recovered += len(sparse_relevant)
        dense_recovered += len(dense_relevant)
        union_recovered += len(union_relevant)
        query_union_recalls.append(len(union_relevant) / len(relevant))
        sparse_incremental += len(union_relevant - dense_relevant)
        dense_incremental += len(union_relevant - sparse_relevant)
    eligible = sum(query_categories.values())
    if eligible == 0 or total_relevant == 0:
        raise ValueError("no queries have nonempty relevance judgments")
    return {
        "cutoff": cutoff,
        "eligible_queries": eligible,
        "query_categories": {
            name: {
                "count": query_categories[name],
                "proportion": query_categories[name] / eligible,
            }
            for name in ("both", "sparse_only", "dense_only", "neither")
        },
        "relevant_document_links": dict(relevant_categories),
        "total_relevant_links": total_relevant,
        "sparse_recall_micro": sparse_recovered / total_relevant,
        "dense_recall_micro": dense_recovered / total_relevant,
        "union_recall_micro": union_recovered / total_relevant,
        "union_recall_macro": sum(query_union_recalls) / eligible,
        "sparse_incremental_recall_micro": sparse_incremental / total_relevant,
        "dense_incremental_recall_micro": dense_incremental / total_relevant,
        "relevant_intersection_links": relevant_intersections,
        "relevant_union_links": relevant_unions,
        "candidate_intersection_links": intersections,
        "candidate_union_links": unions,
        "candidate_jaccard_macro": sum(jaccards) / len(jaccards),
        "candidate_empty_set_policy": "two_empty_sets_jaccard_one_v1",
    }


def paired_values_by_query(
    left: Mapping[str, float], right: Mapping[str, float], *, seed: int = 12023
) -> dict[str, object]:
    """Pair metric maps by query identity and return the established bootstrap summary."""
    common = sorted(set(left) & set(right))
    if not common:
        raise ValueError("metric maps have no paired query IDs")
    result = paired_metric_summary(
        [left[query_id] for query_id in common],
        [right[query_id] for query_id in common],
        seed=seed,
        bootstrap_replicates=10_000,
    )
    return {"query_ids": common, **result}
