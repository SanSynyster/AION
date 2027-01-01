"""Label-aware diagnostics for completed HyDE retrieval captures."""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from aion.retrieval.hyde import HyDERetrievalResult


class HyDECaseEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    status: str
    relevant_candidate_count: StrictInt = Field(ge=0)
    recovered_relevant_candidates: StrictInt = Field(ge=0)
    candidate_recall: float | None = Field(default=None, ge=0, le=1)
    final_candidate_count: StrictInt = Field(ge=0)
    final_relevant_count: StrictInt = Field(ge=0)
    original_stream_candidates: StrictInt = Field(ge=0)
    hypothetical_stream_candidates: StrictInt = Field(ge=0)
    actual_returned_candidates: StrictInt = Field(ge=0)
    unique_canonical_candidates: StrictInt = Field(ge=0)
    requested_candidate_budget: StrictInt = Field(ge=0)
    generation_calls: StrictInt = Field(ge=0)
    generation_tokens: StrictInt | None = Field(default=None, ge=0)
    embedding_calls: StrictInt = Field(ge=0)


def evaluate_hyde_capture(
    result: HyDERetrievalResult,
    relevant_candidate_ids: Iterable[str],
) -> HyDECaseEvaluation:
    """Apply judgments downstream; no relevance labels enter HyDE runtime APIs."""
    relevant = set(relevant_candidate_ids)
    retrieved = {
        candidate_id
        for ranking in result.rankings
        for (candidate_id,) in _ranking_candidates(ranking, result.request.granularity)
    }
    recovered = retrieved & relevant
    final = {candidate.identity for candidate in result.candidates}
    original_stream = {
        row[0]
        for ranking in result.rankings
        if ranking.stream_kind == "original_query"
        for row in _ranking_candidates(ranking, result.request.granularity)
    }
    hypo_stream = {
        row[0]
        for ranking in result.rankings
        if ranking.stream_kind == "hypothetical_document"
        for row in _ranking_candidates(ranking, result.request.granularity)
    }
    return HyDECaseEvaluation(
        status=result.status,
        relevant_candidate_count=len(relevant),
        recovered_relevant_candidates=len(recovered),
        candidate_recall=len(recovered) / len(relevant) if relevant else None,
        final_candidate_count=len(final),
        final_relevant_count=len(final & relevant),
        original_stream_candidates=len(original_stream),
        hypothetical_stream_candidates=len(hypo_stream),
        actual_returned_candidates=result.actual_returned_candidates,
        unique_canonical_candidates=result.unique_canonical_candidates,
        requested_candidate_budget=result.requested_candidate_budget,
        generation_calls=result.generation_calls,
        generation_tokens=(
            result.generation_output_tokens
            if result.generation_output_tokens is not None
            else None
        ),
        embedding_calls=result.embedding_calls,
    )


def _ranking_candidates(ranking, granularity: str):
    if granularity == "passage":
        return tuple((hit.chunk.chunk_id,) for hit in ranking.result.hits)
    return tuple((hit.canonical_document_id,) for hit in ranking.result.document_hits)
