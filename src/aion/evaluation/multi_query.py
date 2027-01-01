"""Label-aware diagnostics for already executed multi-query retrieval results."""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from aion.retrieval.multi_query import MultiQueryRetrievalResult


class CandidateUnionEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    baseline_query_identity: str
    baseline_candidate_count: StrictInt = Field(ge=0)
    union_candidate_count: StrictInt = Field(ge=0)
    relevant_candidate_count: StrictInt = Field(ge=0)
    baseline_relevant_candidate_count: StrictInt = Field(ge=0)
    union_relevant_candidate_count: StrictInt = Field(ge=0)
    unique_relevant_gained: StrictInt = Field(ge=0)
    relevant_lost_from_union: StrictInt = Field(ge=0)
    final_top_k: StrictInt = Field(ge=0)
    final_top_k_relevant: StrictInt = Field(ge=0)
    duplicate_candidate_occurrences: StrictInt = Field(ge=0)
    pre_dedup_candidate_occurrences: StrictInt = Field(ge=0)
    allocated_candidate_budget: StrictInt = Field(ge=0)
    actual_returned_candidate_occurrences: StrictInt = Field(ge=0)


def evaluate_candidate_union(
    baseline: MultiQueryRetrievalResult,
    expanded: MultiQueryRetrievalResult,
    relevant_candidate_ids: Iterable[str],
) -> CandidateUnionEvaluation:
    """Compare candidate opportunity after execution; labels never enter retrieval."""
    if baseline.request.granularity != expanded.request.granularity:
        raise ValueError("candidate-union comparison requires matching granularity")
    if baseline.request.collection_id != expanded.request.collection_id:
        raise ValueError("candidate-union comparison requires a shared collection")
    if baseline.status == "failed" or expanded.status == "failed":
        raise ValueError("failed retrieval results cannot be scored")
    baseline_queries = [
        item for item in baseline.query_executions if item.query.kind == "original"
    ]
    if len(baseline_queries) != 1:
        raise ValueError("baseline result must contain exactly one original query")
    baseline_query = baseline_queries[0]
    baseline_ids = set(baseline_query.candidate_identities)
    union_ids = {
        identity
        for record in expanded.query_executions
        if record.status == "succeeded"
        for identity in record.candidate_identities
    }
    relevant = set(relevant_candidate_ids)
    baseline_relevant = baseline_ids & relevant
    union_relevant = union_ids & relevant
    final_ids = {item.identity for item in expanded.candidates}
    return CandidateUnionEvaluation(
        baseline_query_identity=baseline_query.query.query_identity,
        baseline_candidate_count=len(baseline_ids),
        union_candidate_count=len(union_ids),
        relevant_candidate_count=len(relevant),
        baseline_relevant_candidate_count=len(baseline_relevant),
        union_relevant_candidate_count=len(union_relevant),
        unique_relevant_gained=len(union_relevant - baseline_relevant),
        relevant_lost_from_union=len(baseline_relevant - union_relevant),
        final_top_k=len(final_ids),
        final_top_k_relevant=len(final_ids & relevant),
        duplicate_candidate_occurrences=expanded.diagnostics.duplicate_candidate_occurrences,
        pre_dedup_candidate_occurrences=expanded.diagnostics.returned_candidate_occurrences,
        allocated_candidate_budget=expanded.diagnostics.effective_allocated_candidate_budget,
        actual_returned_candidate_occurrences=expanded.diagnostics.returned_candidate_occurrences,
    )
