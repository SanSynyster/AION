"""Bounded retrieval and deterministic RRF fusion across accepted query variants."""

from __future__ import annotations

import hashlib
import json
import math
import time
import unicodedata
from collections import defaultdict
from collections.abc import Callable
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictInt,
    StringConstraints,
    model_validator,
)

from aion.query_understanding import GeneratedQueryVariant, OriginalQuery
from aion.retrieval.corpus import Identity
from aion.retrieval.dense import DenseIndexError, DenseIndexManager
from aion.retrieval.embeddings import EmbeddingFailure
from aion.retrieval.hybrid import (
    FusedCandidate,
    HybridFusionConfiguration,
    HybridRetrievalFailure,
    HybridRetrievalRequest,
    HybridRetrievalResult,
    HybridRetriever,
)
from aion.retrieval.reranking.contracts import (
    CanonicalCandidateReference,
    RerankingCandidate,
)
from aion.retrieval.results import (
    RankedRetrievalHit,
    RetrievalRequest,
    RetrievalResult,
)
from aion.retrieval.storage import LexicalIndexError, SQLiteCorpusStore

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
MAX_QUERY_DEPTH = 1000


def _stable_id(prefix: str, payload: object) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return f"{prefix}:" + hashlib.sha256(encoded).hexdigest()


def _normalized_query_key(text: str) -> str:
    normalized = unicodedata.normalize(
        "NFC", text.replace("\r\n", "\n").replace("\r", "\n")
    )
    return " ".join(normalized.casefold().split())


class FixedPerQueryBudget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    mode: Literal["fixed_per_query"] = "fixed_per_query"
    depth: StrictInt = Field(ge=1, le=MAX_QUERY_DEPTH)


class EqualTotalCandidateBudget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    mode: Literal["equal_total"] = "equal_total"
    total_budget: StrictInt = Field(ge=1, le=100_000)


type CandidateBudgetPolicy = Annotated[
    FixedPerQueryBudget | EqualTotalCandidateBudget,
    Field(discriminator="mode"),
]


class VariantQueryWeight(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    variant_id: NonEmpty
    weight: FiniteFloat = Field(gt=0)


class CrossQueryFusionConfiguration(BaseModel):
    """RRF weights across query rankings; these do not alter backend scores."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    rank_constant: FiniteFloat = Field(default=60.0, gt=0)
    original_query_weight: FiniteFloat = Field(default=1.0, gt=0)
    transformed_query_weight: FiniteFloat = Field(default=1.0, gt=0)
    variant_weights: tuple[VariantQueryWeight, ...] = ()
    tie_break_policy: Literal["rrf_score_then_canonical_identity_v1"] = (
        "rrf_score_then_canonical_identity_v1"
    )

    @model_validator(mode="after")
    def weights_unique(self) -> CrossQueryFusionConfiguration:
        ids = [item.variant_id for item in self.variant_weights]
        if len(ids) != len(set(ids)):
            raise ValueError("variant-specific query weights must have unique IDs")
        return self

    @property
    def configuration_identity(self) -> str:
        return _stable_id("mqrrf", self.model_dump(mode="json"))

    def weight_for(self, query: ParticipatingQuery) -> float:
        if query.kind == "original":
            return self.original_query_weight
        configured = {item.variant_id: item.weight for item in self.variant_weights}
        return configured.get(query.query_identity, self.transformed_query_weight)


class ExcludedQueryVariant(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    variant_id: NonEmpty
    reason: Literal["same_as_original", "exact_duplicate", "normalized_duplicate"]


class MultiQueryRetrievalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    original_query: OriginalQuery
    accepted_variants: tuple[GeneratedQueryVariant, ...] = ()
    include_original: bool = True
    backend: Literal["sparse", "dense", "hybrid"]
    granularity: Literal["document", "passage"]
    collection_id: Identity
    candidate_budget: CandidateBudgetPolicy
    final_result_depth: StrictInt = Field(ge=1, le=1000)
    cross_query_fusion: CrossQueryFusionConfiguration = Field(
        default_factory=CrossQueryFusionConfiguration
    )
    sparse_configuration_id: NonEmpty | None = None
    sparse_expected_index_identity: NonEmpty | None = None
    sparse_query_policy_id: Literal[
        "literal_and_v1", "unicode_alnum_or_exact_dedup_v1"
    ] = "unicode_alnum_or_exact_dedup_v1"
    dense_configuration_id: NonEmpty | None = None
    dense_expected_index_identity: NonEmpty | None = None
    dense_chunking_configuration_id: Identity | None = None
    hybrid_rank_constant: FiniteFloat = Field(default=60.0, gt=0)
    hybrid_sparse_weight: FiniteFloat = Field(default=1.0, gt=0)
    hybrid_dense_weight: FiniteFloat = Field(default=1.0, gt=0)
    allow_partial_results: bool = False
    request_id: str | None = None
    excluded_duplicate_variant_ids: tuple[NonEmpty, ...] = ()
    excluded_duplicate_variants: tuple[ExcludedQueryVariant, ...] = ()

    @model_validator(mode="after")
    def validate_and_identify(self) -> MultiQueryRetrievalRequest:
        if not self.include_original and not self.accepted_variants:
            raise ValueError("transformed-only retrieval needs an accepted variant")
        if self.backend == "sparse" and self.sparse_configuration_id is None:
            raise ValueError(
                "sparse retrieval requires a sparse configuration identity"
            )
        if self.backend == "dense" and self.dense_configuration_id is None:
            raise ValueError("dense retrieval requires a dense configuration identity")
        if self.backend == "hybrid" and (
            self.sparse_configuration_id is None or self.dense_configuration_id is None
        ):
            raise ValueError("hybrid retrieval requires both component configurations")
        if (
            self.backend == "hybrid"
            and self.sparse_query_policy_id != "unicode_alnum_or_exact_dedup_v1"
        ):
            raise ValueError(
                "hybrid retrieval requires the existing competitive sparse policy"
            )
        if self.backend != "sparse" and self.dense_configuration_id is None:
            raise ValueError("selected backend requires a dense configuration identity")
        if self.backend != "dense" and self.sparse_configuration_id is None:
            raise ValueError(
                "selected backend requires a sparse configuration identity"
            )

        kept: list[GeneratedQueryVariant] = []
        excluded: list[ExcludedQueryVariant] = []
        original_key = _normalized_query_key(self.original_query.text)
        # The original is always the semantic duplicate anchor even when it is
        # intentionally omitted from retrieval. An unchanged output is never a
        # newly generated transformed-query arm.
        seen: dict[str, str] = {original_key: self.original_query.text}
        for variant in self.accepted_variants:
            if variant.parent_query_id != self.original_query.query_id:
                raise ValueError("variant belongs to a different original query")
            if variant.parent_exact_input_id != self.original_query.exact_input_id:
                raise ValueError(
                    "variant was generated from incompatible exact query text"
                )
            key = _normalized_query_key(variant.query_text)
            if key == original_key:
                excluded.append(
                    ExcludedQueryVariant(
                        variant_id=variant.variant_id or "", reason="same_as_original"
                    )
                )
                continue
            if key in seen:
                excluded.append(
                    ExcludedQueryVariant(
                        variant_id=variant.variant_id or "",
                        reason=(
                            "exact_duplicate"
                            if variant.query_text == seen[key]
                            else "normalized_duplicate"
                        ),
                    )
                )
                continue
            seen[key] = variant.query_text
            kept.append(variant)
        object.__setattr__(self, "accepted_variants", tuple(kept))
        object.__setattr__(self, "excluded_duplicate_variants", tuple(excluded))
        object.__setattr__(
            self,
            "excluded_duplicate_variant_ids",
            tuple(item.variant_id for item in excluded),
        )
        if not self.include_original and not kept:
            raise ValueError("no unique transformed queries remain after deduplication")
        if self.cross_query_fusion.variant_weights and any(
            item.variant_id not in {variant.variant_id for variant in kept}
            for item in self.cross_query_fusion.variant_weights
        ):
            raise ValueError("weight configured for a nonparticipating query variant")
        count = int(self.include_original) + len(kept)
        if isinstance(self.candidate_budget, EqualTotalCandidateBudget):
            if self.candidate_budget.total_budget < count:
                raise ValueError(
                    "equal-total candidate budget must allocate at least one per query"
                )
            if self.candidate_budget.total_budget > count * MAX_QUERY_DEPTH:
                raise ValueError("equal-total budget exceeds retrieval depth per query")
        depths = self.allocated_depths_for_count(count)
        if self.granularity == "passage" and any(depth > 100 for depth in depths):
            raise ValueError("passage candidate depth cannot exceed 100 per query")
        if sum(depths) < self.final_result_depth:
            # Final depth can exceed the unique union; it remains valid and returns
            # the available union rather than manufacturing candidates.
            pass
        expected = _stable_id(
            "multi_query_request",
            {
                "original_query_id": self.original_query.query_id,
                "exact_input_id": self.original_query.exact_input_id,
                "accepted_variant_ids_in_order": [item.variant_id for item in kept],
                "excluded_duplicate_variants": [
                    item.model_dump(mode="json") for item in excluded
                ],
                "include_original": self.include_original,
                "backend": self.backend,
                "granularity": self.granularity,
                "collection_id": self.collection_id,
                "candidate_budget": self.candidate_budget.model_dump(mode="json"),
                "final_result_depth": self.final_result_depth,
                "cross_query_fusion": self.cross_query_fusion.model_dump(mode="json"),
                "retrieval_configurations": {
                    "sparse_configuration_id": self.sparse_configuration_id,
                    "sparse_expected_index_identity": self.sparse_expected_index_identity,
                    "sparse_query_policy_id": self.sparse_query_policy_id,
                    "dense_configuration_id": self.dense_configuration_id,
                    "dense_expected_index_identity": self.dense_expected_index_identity,
                    "dense_chunking_configuration_id": self.dense_chunking_configuration_id,
                    "hybrid_rank_constant": self.hybrid_rank_constant,
                    "hybrid_sparse_weight": self.hybrid_sparse_weight,
                    "hybrid_dense_weight": self.hybrid_dense_weight,
                },
                "allow_partial_results": self.allow_partial_results,
            },
        )
        if self.request_id is not None and self.request_id != expected:
            raise ValueError("multi-query request identity mismatch")
        object.__setattr__(self, "request_id", expected)
        return self

    @property
    def mode(self) -> Literal["original_only", "transformed_only", "original_anchored"]:
        if self.include_original and self.accepted_variants:
            return "original_anchored"
        if self.include_original:
            return "original_only"
        return "transformed_only"

    def participating_queries(self) -> tuple[ParticipatingQuery, ...]:
        result: list[ParticipatingQuery] = []
        if self.include_original:
            result.append(
                ParticipatingQuery(
                    order=1,
                    query_identity=self.original_query.query_id or "",
                    exact_input_id=self.original_query.exact_input_id,
                    kind="original",
                    query_text=self.original_query.text,
                )
            )
        for variant in self.accepted_variants:
            result.append(
                ParticipatingQuery(
                    order=len(result) + 1,
                    query_identity=variant.variant_id or "",
                    exact_input_id=variant.parent_exact_input_id,
                    kind="transformed",
                    query_text=variant.query_text,
                    variant=variant,
                )
            )
        return tuple(result)

    def allocated_depths_for_count(self, count: int) -> tuple[int, ...]:
        if isinstance(self.candidate_budget, FixedPerQueryBudget):
            return (self.candidate_budget.depth,) * count
        total = self.candidate_budget.total_budget
        if total < count:
            raise ValueError("equal-total candidate budget is smaller than query count")
        base, remainder = divmod(total, count)
        return tuple(base + int(index < remainder) for index in range(count))


class ParticipatingQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    order: StrictInt = Field(ge=1)
    query_identity: NonEmpty
    exact_input_id: NonEmpty
    kind: Literal["original", "transformed"]
    query_text: NonEmpty
    variant: GeneratedQueryVariant | None = None

    @model_validator(mode="after")
    def source_matches_variant(self) -> ParticipatingQuery:
        if (self.kind == "transformed") != (self.variant is not None):
            raise ValueError("transformed participant requires exactly one variant")
        if self.variant is not None and self.variant.variant_id != self.query_identity:
            raise ValueError("participant identity differs from its variant")
        return self


class MultiQueryExecutionFailure(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    category: Literal[
        "invalid_query",
        "unsupported_backend",
        "missing_index",
        "stale_index",
        "embedding_provider_failure",
        "retrieval_execution_failure",
        "invalid_component_ranking",
        "conflicting_candidate_metadata",
        "incompatible_canonical_state",
        "cross_query_fusion_failure",
        "no_successful_queries",
    ]
    message: NonEmpty
    failed_query_identity: NonEmpty | None = None
    backend: Literal["sparse", "dense", "hybrid"] | None = None


class QueryExecutionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    query: ParticipatingQuery
    status: Literal["succeeded", "failed", "not_attempted"] = "succeeded"
    allocated_depth: StrictInt = Field(ge=1, le=MAX_QUERY_DEPTH)
    returned_count: StrictInt = Field(ge=0)
    candidate_identities: tuple[NonEmpty, ...] = ()
    retrieval_result_identity: NonEmpty | None = None
    canonical_state_identity: NonEmpty | None = None
    physical_index_identities: tuple[NonEmpty, ...] = ()
    retrieval_configuration_identity: NonEmpty | None = None
    elapsed_seconds: FiniteFloat | None = Field(default=None, ge=0)
    embedding_calls: StrictInt | None = Field(default=None, ge=0)
    failure: MultiQueryExecutionFailure | None = None


class MultiQueryContribution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    query_identity: NonEmpty
    query_kind: Literal["original", "transformed"]
    query_text: NonEmpty
    variant: GeneratedQueryVariant | None = None
    query_rank: StrictInt = Field(ge=1)
    backend_score: FiniteFloat
    score_semantics: NonEmpty
    score_direction: Literal["lower_is_better", "higher_is_better"]
    retrieval_configuration_identity: NonEmpty
    physical_index_identities: tuple[NonEmpty, ...]
    cross_query_weight: FiniteFloat = Field(gt=0)
    rrf_contribution: FiniteFloat = Field(gt=0)
    winning_passage: RankedRetrievalHit | None = None
    hybrid_candidate: FusedCandidate | None = None


class MultiQueryCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rank: StrictInt = Field(ge=1)
    identity: NonEmpty
    granularity: Literal["document", "passage"]
    canonical_document_id: NonEmpty
    revision_id: NonEmpty
    winning_passage: RankedRetrievalHit | None = None
    cross_query_score: FiniteFloat = Field(gt=0)
    contributions: tuple[MultiQueryContribution, ...]


class QueryRankingOverlap(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    first_query_identity: NonEmpty
    second_query_identity: NonEmpty
    shared_candidates: StrictInt = Field(ge=0)
    union_candidates: StrictInt = Field(ge=0)
    jaccard: FiniteFloat = Field(ge=0, le=1)


class MultiQueryTimingObservations(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    query_preparation_seconds: FiniteFloat = Field(ge=0)
    per_query_retrieval_seconds: tuple[FiniteFloat | None, ...]
    retrieval_wall_seconds: FiniteFloat = Field(ge=0)
    retrieval_duration_sum_seconds: FiniteFloat | None = Field(default=None, ge=0)
    cross_query_fusion_seconds: FiniteFloat = Field(ge=0)
    total_execution_seconds: FiniteFloat = Field(ge=0)
    observation_status: Literal["measured", "partially_available", "unavailable"] = (
        "measured"
    )


class MultiQueryDiagnostics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requested_candidate_budget: StrictInt = Field(ge=0)
    effective_allocated_candidate_budget: StrictInt = Field(ge=0)
    allocated_depths: tuple[StrictInt, ...]
    returned_candidate_occurrences: StrictInt = Field(ge=0)
    unique_canonical_candidate_count: StrictInt = Field(ge=0)
    duplicate_candidate_occurrences: StrictInt = Field(ge=0)
    final_returned_candidate_count: StrictInt = Field(ge=0)
    failed_query_count: StrictInt = Field(ge=0)
    retrieval_operation_count: StrictInt = Field(ge=0)
    embedding_call_count: StrictInt | None = Field(default=None, ge=0)
    pairwise_overlaps: tuple[QueryRankingOverlap, ...]


class MultiQueryRetrievalResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request: MultiQueryRetrievalRequest
    status: Literal["succeeded", "partial", "failed"]
    request_identity: NonEmpty
    result_identity: NonEmpty
    canonical_state_identity: NonEmpty | None = None
    query_executions: tuple[QueryExecutionRecord, ...]
    candidates: tuple[MultiQueryCandidate, ...] = ()
    diagnostics: MultiQueryDiagnostics
    timings: MultiQueryTimingObservations
    failure: MultiQueryExecutionFailure | None = None


def multi_query_backend_operation_charge(result: MultiQueryRetrievalResult) -> int:
    """Conservative backend-operation charge for streams that were attempted.

    ``diagnostics.retrieval_operation_count`` intentionally remains a count of
    participating streams. A hybrid stream reserves two backend operations,
    including when its exact failed-component consumption is unavailable.
    """
    calls_per_stream = 2 if result.request.backend == "hybrid" else 1
    attempted_streams = sum(
        record.status != "not_attempted" for record in result.query_executions
    )
    return attempted_streams * calls_per_stream


def multi_query_observed_backend_operation_count(
    result: MultiQueryRetrievalResult,
) -> int | None:
    """Return exact successful backend calls, or None for incomplete execution."""
    if result.status != "succeeded" or any(
        record.status != "succeeded" for record in result.query_executions
    ):
        return None
    calls_per_stream = 2 if result.request.backend == "hybrid" else 1
    return result.diagnostics.retrieval_operation_count * calls_per_stream


class QueryRankedCandidate(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    identity: str
    canonical_document_id: str
    revision_id: str
    rank: int
    score: float
    score_semantics: str
    score_direction: Literal["lower_is_better", "higher_is_better"]
    retrieval_configuration_identity: str
    physical_index_identities: tuple[str, ...]
    winning_passage: RankedRetrievalHit | None = None
    hybrid_candidate: FusedCandidate | None = None


_CandidateOccurrence = QueryRankedCandidate


class QueryRankingInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    query: ParticipatingQuery
    candidates: tuple[QueryRankedCandidate, ...]

    @model_validator(mode="after")
    def ranking_is_valid(self) -> QueryRankingInput:
        ranks = [item.rank for item in self.candidates]
        if ranks != list(range(1, len(ranks) + 1)):
            raise ValueError("query ranking ranks must be contiguous and one-based")
        ids = [item.identity for item in self.candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("query ranking contains duplicate canonical candidates")
        return self


class _QueryRun(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    record: QueryExecutionRecord
    occurrences: tuple[_CandidateOccurrence, ...]


def _collection_state_identity(store: SQLiteCorpusStore, collection_id: str) -> str:
    if store.connection.in_transaction:
        raise RuntimeError("backend connection already has a caller-owned transaction")
    collection = store.get_collection(collection_id)
    rows = store.connection.execute(
        "SELECT cm.document_id,cm.revision_id,d.current_metadata_snapshot_id "
        "FROM collection_membership cm JOIN documents d ON d.document_id=cm.document_id "
        "WHERE cm.collection_id=? ORDER BY cm.document_id",
        (collection_id,),
    ).fetchall()
    return _stable_id(
        "collection_snapshot",
        {
            "collection": collection.model_dump(mode="json"),
            "selected_revisions_and_metadata": [tuple(row) for row in rows],
        },
    )


def _query_state_identity(
    collection_state: str,
    physical_indices: tuple[str, ...],
    representations: tuple[str, ...],
) -> str:
    return _stable_id(
        "multi_query_canonical_state",
        {
            "collection_state": collection_state,
            "physical_index_identities": physical_indices,
            "representations": representations,
        },
    )


def _native_result_identity(
    request: ParticipatingQuery,
    candidates: tuple[_CandidateOccurrence, ...],
    physical_indices: tuple[str, ...],
    retrieval_configuration_identity: str,
    canonical_state_identity: str,
) -> str:
    return _stable_id(
        "query_retrieval_result",
        {
            "query_identity": request.query_identity,
            "exact_query_text": request.query_text,
            "candidate_identities_and_scores": [
                (
                    item.identity,
                    item.rank,
                    item.score,
                    item.score_semantics,
                    item.score_direction,
                    item.canonical_document_id,
                    item.revision_id,
                    item.winning_passage.chunk.text_sha256
                    if item.winning_passage
                    else None,
                )
                for item in candidates
            ],
            "physical_indices": physical_indices,
            "retrieval_configuration_identity": retrieval_configuration_identity,
            "canonical_state_identity": canonical_state_identity,
        },
    )


class MultiQueryRetriever:
    """Sequential adapter over existing sparse, dense and hybrid retrievers."""

    def __init__(
        self,
        *,
        sparse_store: SQLiteCorpusStore | None = None,
        dense_index: DenseIndexManager | None = None,
        hybrid_retriever: HybridRetriever | None = None,
    ):
        self.sparse_store = sparse_store
        self.dense_index = dense_index
        self.hybrid_retriever = hybrid_retriever

    def retrieve(
        self, request: MultiQueryRetrievalRequest
    ) -> MultiQueryRetrievalResult:
        started = time.perf_counter()
        preparation_started = time.perf_counter()
        participants = request.participating_queries()
        depths = request.allocated_depths_for_count(len(participants))
        query_preparation_seconds = time.perf_counter() - preparation_started
        runs: list[_QueryRun] = []
        failures: list[MultiQueryExecutionFailure] = []
        failed_elapsed: dict[str, float] = {}
        states: list[str] = []
        retrieval_wall_started = time.perf_counter()
        for participant, depth in zip(participants, depths, strict=True):
            query_started = time.perf_counter()
            try:
                run = self._retrieve_one(request, participant, depth)
                runs.append(run)
                states.append(run.record.canonical_state_identity or "")
            except _MultiQueryExecutionError as error:
                failed_elapsed[participant.query_identity] = (
                    time.perf_counter() - query_started
                )
                failures.append(
                    MultiQueryExecutionFailure(
                        category=error.category,
                        message=error.message,
                        failed_query_identity=participant.query_identity,
                        backend=request.backend,
                    )
                )
                if not request.allow_partial_results:
                    return self._failed_result(
                        request,
                        participants,
                        depths,
                        runs,
                        failures[-1],
                        started,
                        query_preparation_seconds,
                        failures,
                        time.perf_counter() - retrieval_wall_started,
                        failed_elapsed,
                    )
        retrieval_wall_seconds = time.perf_counter() - retrieval_wall_started
        if not runs:
            failure = (
                failures[0]
                if failures
                else MultiQueryExecutionFailure(
                    category="no_successful_queries",
                    message="No participating query produced a retrieval result.",
                    backend=request.backend,
                )
            )
            return self._failed_result(
                request,
                participants,
                depths,
                runs,
                failure,
                started,
                query_preparation_seconds,
                failures,
                retrieval_wall_seconds,
                failed_elapsed,
            )
        if any(not item for item in states) or len(set(states)) != 1:
            failure = MultiQueryExecutionFailure(
                category="incompatible_canonical_state",
                message="Query retrievals observed different collection or index states.",
                backend=request.backend,
            )
            return self._failed_result(
                request,
                participants,
                depths,
                runs,
                failure,
                started,
                query_preparation_seconds,
                failures + [failure],
                retrieval_wall_seconds,
                failed_elapsed,
            )
        fusion_started = time.perf_counter()
        try:
            candidates, overlaps, occurrence_count = _fuse_query_runs(request, runs)
        except ValueError as error:
            failure = MultiQueryExecutionFailure(
                category="conflicting_candidate_metadata",
                message=str(error),
                backend=request.backend,
            )
            return self._failed_result(
                request,
                participants,
                depths,
                runs,
                failure,
                started,
                query_preparation_seconds,
                failures + [failure],
                retrieval_wall_seconds,
                failed_elapsed,
            )
        fusion_seconds = time.perf_counter() - fusion_started
        selected = candidates[: request.final_result_depth]
        run_by_id = {item.record.query.query_identity: item.record for item in runs}
        failure_by_id = {
            item.failed_query_identity: item
            for item in failures
            if item.failed_query_identity is not None
        }
        query_records = tuple(
            run_by_id.get(participant.query_identity)
            or QueryExecutionRecord(
                query=participant,
                status=(
                    "failed"
                    if failure_by_id.get(participant.query_identity)
                    else "not_attempted"
                ),
                allocated_depth=depth,
                returned_count=0,
                elapsed_seconds=failed_elapsed.get(participant.query_identity),
                failure=failure_by_id.get(participant.query_identity),
            )
            for participant, depth in zip(participants, depths, strict=True)
        )
        effective_budget = sum(
            record.allocated_depth
            for record in query_records
            if record.status == "succeeded"
        )
        requested_budget = sum(depths)
        state = states[0]
        run_times = tuple(record.elapsed_seconds for record in query_records)
        attempted_times = tuple(
            record.elapsed_seconds
            for record in query_records
            if record.status != "not_attempted"
        )
        complete_attempted_times = bool(attempted_times) and all(
            value is not None for value in attempted_times
        )
        timing = MultiQueryTimingObservations(
            query_preparation_seconds=query_preparation_seconds,
            per_query_retrieval_seconds=run_times,
            retrieval_wall_seconds=retrieval_wall_seconds,
            retrieval_duration_sum_seconds=(
                sum(value for value in attempted_times if value is not None)
                if complete_attempted_times
                else None
            ),
            cross_query_fusion_seconds=fusion_seconds,
            total_execution_seconds=time.perf_counter() - started,
            observation_status=(
                "measured"
                if complete_attempted_times
                else "partially_available"
                if any(value is not None for value in attempted_times)
                else "unavailable"
            ),
        )
        diagnostics = MultiQueryDiagnostics(
            requested_candidate_budget=requested_budget,
            effective_allocated_candidate_budget=effective_budget,
            allocated_depths=tuple(depths),
            returned_candidate_occurrences=occurrence_count,
            unique_canonical_candidate_count=len(candidates),
            duplicate_candidate_occurrences=occurrence_count - len(candidates),
            final_returned_candidate_count=len(selected),
            failed_query_count=len(failures),
            retrieval_operation_count=sum(
                record.status != "not_attempted" for record in query_records
            ),
            embedding_call_count=(
                None
                if any(record.status != "succeeded" for record in query_records)
                else sum(record.embedding_calls or 0 for record in query_records)
            ),
            pairwise_overlaps=overlaps,
        )
        result_id = _stable_id(
            "multi_query_result",
            {
                "request_id": request.request_id,
                "state": state,
                "query_results": [
                    record.retrieval_result_identity
                    for record in query_records
                    if record.retrieval_result_identity
                ],
                "ranked_candidates": [
                    {
                        "identity": candidate.identity,
                        "revision_id": candidate.revision_id,
                        "score": candidate.cross_query_score,
                        "contributions": [
                            item.model_dump(mode="json")
                            for item in candidate.contributions
                        ],
                    }
                    for candidate in selected
                ],
            },
        )
        status: Literal["succeeded", "partial", "failed"] = (
            "partial" if failures else "succeeded"
        )
        return MultiQueryRetrievalResult(
            request=request,
            status=status,
            request_identity=request.request_id or "",
            result_identity=result_id,
            canonical_state_identity=state,
            query_executions=query_records,
            candidates=selected,
            diagnostics=diagnostics,
            timings=timing,
            failure=failures[0] if failures else None,
        )

    def _retrieve_one(
        self,
        request: MultiQueryRetrievalRequest,
        participant: ParticipatingQuery,
        depth: int,
    ) -> _QueryRun:
        started = time.perf_counter()
        store = self._store_for(request.backend)
        try:
            before = _collection_state_identity(store, request.collection_id)
            if request.backend == "sparse":
                if self.sparse_store is None:
                    raise _MultiQueryExecutionError(
                        "unsupported_backend", "Sparse retriever was not supplied."
                    )
                result = self.sparse_store.retrieve(
                    RetrievalRequest(
                        query=participant.query_text,
                        collection_id=request.collection_id,
                        top_k=depth if request.granularity == "passage" else 1,
                        document_top_k=depth
                        if request.granularity == "document"
                        else None,
                        configuration_id=request.sparse_configuration_id or "",
                        expected_index_identity=request.sparse_expected_index_identity,
                        query_policy_id=request.sparse_query_policy_id,
                    )
                )
            elif request.backend == "dense":
                if self.dense_index is None:
                    raise _MultiQueryExecutionError(
                        "unsupported_backend", "Dense retriever was not supplied."
                    )
                result = self.dense_index.retrieve(
                    RetrievalRequest(
                        query=participant.query_text,
                        collection_id=request.collection_id,
                        top_k=depth if request.granularity == "passage" else 1,
                        configuration_id=request.dense_configuration_id or "",
                        expected_index_identity=request.dense_expected_index_identity,
                        chunking_configuration_id=request.dense_chunking_configuration_id,
                        document_top_k=depth
                        if request.granularity == "document"
                        else None,
                    ),
                    document_top_k=depth if request.granularity == "document" else None,
                )
            else:
                if self.hybrid_retriever is None:
                    raise _MultiQueryExecutionError(
                        "unsupported_backend", "Hybrid retriever was not supplied."
                    )
                result = self.hybrid_retriever.retrieve(
                    HybridRetrievalRequest(
                        query=participant.query_text,
                        collection_id=request.collection_id,
                        sparse_configuration_id=request.sparse_configuration_id or "",
                        sparse_expected_index_identity=request.sparse_expected_index_identity,
                        sparse_query_policy_id=(
                            request.sparse_query_policy_id
                            if request.sparse_query_policy_id
                            == "unicode_alnum_or_exact_dedup_v1"
                            else "unicode_alnum_or_exact_dedup_v1"
                        ),
                        dense_configuration_id=request.dense_configuration_id or "",
                        dense_expected_index_identity=request.dense_expected_index_identity,
                        fusion=HybridFusionConfiguration(
                            rank_constant=request.hybrid_rank_constant,
                            sparse_weight=request.hybrid_sparse_weight,
                            dense_weight=request.hybrid_dense_weight,
                            sparse_depth=depth,
                            dense_depth=depth,
                            level=request.granularity,
                        ),
                        fused_depth=depth,
                    )
                )
            after = _collection_state_identity(store, request.collection_id)
            if before != after:
                raise _MultiQueryExecutionError(
                    "incompatible_canonical_state",
                    "Collection membership or metadata changed during retrieval.",
                )
            occurrences, indices, representations, retrieval_config, embedding_calls = (
                _occurrences_from_result(request, result)
            )
            state = _query_state_identity(before, indices, representations)
            if isinstance(result, HybridRetrievalResult) and any(
                item.hybrid_candidate is None for item in occurrences
            ):
                raise _MultiQueryExecutionError(
                    "invalid_component_ranking",
                    "Hybrid result lost internal RRF provenance.",
                )
            result_identity = _native_result_identity(
                participant, occurrences, indices, retrieval_config, state
            )
            record = QueryExecutionRecord(
                query=participant,
                allocated_depth=depth,
                returned_count=len(occurrences),
                candidate_identities=tuple(item.identity for item in occurrences),
                retrieval_result_identity=result_identity,
                canonical_state_identity=state,
                physical_index_identities=indices,
                retrieval_configuration_identity=retrieval_config,
                elapsed_seconds=time.perf_counter() - started,
                embedding_calls=embedding_calls,
            )
            return _QueryRun(record=record, occurrences=occurrences)
        except _MultiQueryExecutionError:
            raise
        except HybridRetrievalFailure as error:
            category = (
                "embedding_provider_failure"
                if error.category == "embedding_provider_failure"
                else "stale_index"
                if "stale" in error.category
                else "missing_index"
                if "missing" in error.category
                else "retrieval_execution_failure"
            )
            raise _MultiQueryExecutionError(category, str(error)) from error
        except EmbeddingFailure as error:
            raise _MultiQueryExecutionError(
                "embedding_provider_failure", str(error)
            ) from error
        except DenseIndexError as error:
            message = str(error)
            category = (
                "stale_index"
                if "stale" in message or "changed" in message
                else "missing_index"
            )
            raise _MultiQueryExecutionError(category, message) from error
        except LexicalIndexError as error:
            message = str(error)
            category = "stale_index" if "stale" in message else "missing_index"
            raise _MultiQueryExecutionError(category, message) from error
        except RuntimeError as error:
            if "caller-owned transaction" in str(error):
                raise _MultiQueryExecutionError(
                    "incompatible_canonical_state", str(error)
                ) from error
            raise _MultiQueryExecutionError(
                "retrieval_execution_failure", str(error)
            ) from error
        except ValueError as error:
            raise _MultiQueryExecutionError(
                "invalid_component_ranking", str(error)
            ) from error
        except Exception as error:
            raise _MultiQueryExecutionError(
                "retrieval_execution_failure",
                f"{type(error).__name__}: retrieval operation failed.",
            ) from error

    def _store_for(self, backend: str) -> SQLiteCorpusStore:
        if backend == "sparse" and self.sparse_store is not None:
            return self.sparse_store
        if backend == "dense" and self.dense_index is not None:
            return self.dense_index.store
        if backend == "hybrid" and self.hybrid_retriever is not None:
            return self.hybrid_retriever.store
        raise _MultiQueryExecutionError(
            "unsupported_backend", "Selected backend was not supplied."
        )

    @staticmethod
    def _failed_result(
        request: MultiQueryRetrievalRequest,
        participants: tuple[ParticipatingQuery, ...],
        depths: tuple[int, ...],
        runs: list[_QueryRun],
        failure: MultiQueryExecutionFailure,
        started: float,
        query_preparation_seconds: float,
        failures: list[MultiQueryExecutionFailure],
        retrieval_wall_seconds: float,
        failed_elapsed: dict[str, float],
    ) -> MultiQueryRetrievalResult:
        records_by_id = {item.record.query.query_identity: item.record for item in runs}
        query_records = tuple(
            records_by_id.get(participant.query_identity)
            or QueryExecutionRecord(
                query=participant,
                status=(
                    "failed"
                    if any(
                        item.failed_query_identity == participant.query_identity
                        for item in failures
                    )
                    else "not_attempted"
                ),
                allocated_depth=depth,
                returned_count=0,
                elapsed_seconds=failed_elapsed.get(participant.query_identity),
                failure=next(
                    (
                        item
                        for item in failures
                        if item.failed_query_identity == participant.query_identity
                    ),
                    None,
                ),
            )
            for participant, depth in zip(participants, depths, strict=True)
        )
        elapsed = time.perf_counter() - started
        attempted_times = tuple(
            item.elapsed_seconds
            for item in query_records
            if item.status != "not_attempted"
        )
        complete_attempted_times = bool(attempted_times) and all(
            value is not None for value in attempted_times
        )
        request_id = request.request_id or ""
        result_id = _stable_id(
            "multi_query_failed_result",
            {
                "request_id": request_id,
                "failed_query": failure.failed_query_identity,
                "category": failure.category,
            },
        )
        return MultiQueryRetrievalResult(
            request=request,
            status="failed",
            request_identity=request_id,
            result_identity=result_id,
            query_executions=query_records,
            diagnostics=MultiQueryDiagnostics(
                requested_candidate_budget=sum(depths),
                effective_allocated_candidate_budget=sum(
                    item.allocated_depth
                    for item in query_records
                    if item.status == "succeeded"
                ),
                allocated_depths=depths,
                returned_candidate_occurrences=sum(
                    item.returned_count for item in query_records
                ),
                unique_canonical_candidate_count=0,
                duplicate_candidate_occurrences=0,
                final_returned_candidate_count=0,
                failed_query_count=sum(
                    item.status == "failed" for item in query_records
                ),
                retrieval_operation_count=sum(
                    item.status != "not_attempted" for item in query_records
                ),
                embedding_call_count=None,
                pairwise_overlaps=(),
            ),
            timings=MultiQueryTimingObservations(
                query_preparation_seconds=query_preparation_seconds,
                per_query_retrieval_seconds=tuple(
                    item.elapsed_seconds for item in query_records
                ),
                retrieval_wall_seconds=retrieval_wall_seconds,
                retrieval_duration_sum_seconds=(
                    sum(value for value in attempted_times if value is not None)
                    if complete_attempted_times
                    else None
                ),
                cross_query_fusion_seconds=0.0,
                total_execution_seconds=elapsed,
                observation_status=(
                    "measured"
                    if complete_attempted_times
                    else "partially_available"
                    if any(value is not None for value in attempted_times)
                    else "unavailable"
                ),
            ),
            failure=failure,
        )


class _MultiQueryExecutionError(RuntimeError):
    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category
        self.message = message


def _occurrences_from_result(
    request: MultiQueryRetrievalRequest,
    result: RetrievalResult | HybridRetrievalResult,
) -> tuple[
    tuple[_CandidateOccurrence, ...], tuple[str, ...], tuple[str, ...], str, int | None
]:
    if isinstance(result, HybridRetrievalResult):
        if len(result.ranked) > result.fused_requested_depth:
            raise ValueError("hybrid backend returned more candidates than requested")
        ranked = result.ranked
        candidates = tuple(
            _CandidateOccurrence(
                identity=item.identity,
                canonical_document_id=item.canonical_document_id,
                revision_id=item.revision_id,
                rank=item.rank,
                score=item.fused_score,
                score_semantics=result.fused_score_semantics,
                score_direction="higher_is_better",
                retrieval_configuration_identity=result.hybrid_retrieval_configuration_identity,
                physical_index_identities=(
                    result.sparse_index_identity,
                    result.dense_index_identity,
                ),
                winning_passage=(
                    item.sparse.winning_passage
                    if item.sparse is not None
                    and item.sparse.winning_passage is not None
                    else item.dense.winning_passage
                    if item.dense is not None
                    else None
                ),
                hybrid_candidate=item,
            )
            for item in ranked
        )
        indices = (result.sparse_index_identity, result.dense_index_identity)
        representations = (
            result.sparse_retrieval_configuration_identity,
            result.dense_retrieval_configuration_identity,
        )
        return (
            candidates,
            indices,
            representations,
            result.hybrid_retrieval_configuration_identity,
            1,
        )

    if request.granularity == "document":
        hits = result.document_hits
        if len(hits) > (result.request.document_top_k or 0):
            raise ValueError("document backend returned more hits than requested")
        candidates = tuple(
            _CandidateOccurrence(
                identity=item.canonical_document_id,
                canonical_document_id=item.canonical_document_id,
                revision_id=item.best_chunk.chunk.revision_id,
                rank=item.rank,
                score=item.score,
                score_semantics=(
                    "sqlite_fts5_bm25_lower_is_better"
                    if request.backend == "sparse"
                    else "cosine_equivalent_normalized_dot_product_higher_is_better_v1"
                ),
                score_direction=(
                    "lower_is_better"
                    if request.backend == "sparse"
                    else "higher_is_better"
                ),
                retrieval_configuration_identity=(
                    result.retrieval_configuration_id or result.request.configuration_id
                ),
                physical_index_identities=(result.index_identity,),
                winning_passage=item.best_chunk,
            )
            for item in hits
        )
    else:
        candidates = tuple(
            _CandidateOccurrence(
                identity=item.chunk.chunk_id,
                canonical_document_id=item.chunk.document_id,
                revision_id=item.chunk.revision_id,
                rank=item.rank,
                score=item.score,
                score_semantics=item.score_semantics,
                score_direction=(
                    "lower_is_better"
                    if item.score_semantics.endswith("lower_is_better")
                    else "higher_is_better"
                ),
                retrieval_configuration_identity=(
                    result.retrieval_configuration_id or result.request.configuration_id
                ),
                physical_index_identities=(result.index_identity,),
                winning_passage=item,
            )
            for item in result.hits
        )
    if len(candidates) > (result.request.document_top_k or result.request.top_k):
        raise ValueError("backend returned more candidates than requested")
    if len({item.identity for item in candidates}) != len(candidates):
        raise ValueError("backend returned duplicate canonical candidate identities")
    if isinstance(result, RetrievalResult):
        embedding_calls = 1 if request.backend == "dense" else 0
        return (
            candidates,
            (result.index_identity,),
            (result.chunking_configuration_id or "whole_document",),
            result.retrieval_configuration_id or result.request.configuration_id,
            embedding_calls,
        )
    raise ValueError("unsupported retrieval result type")


def _candidate_canonical_tuple(
    item: _CandidateOccurrence, granularity: Literal["document", "passage"]
) -> tuple:
    if granularity == "document":
        return item.canonical_document_id, item.revision_id
    chunk = item.winning_passage.chunk if item.winning_passage else None
    return (
        item.canonical_document_id,
        item.revision_id,
        chunk.section_id if chunk else None,
        chunk.start_offset if chunk else None,
        chunk.end_offset if chunk else None,
        chunk.text_sha256 if chunk else None,
        chunk.chunking_config_id if chunk else None,
    )


def _fuse_query_runs(
    request: MultiQueryRetrievalRequest,
    runs: list[_QueryRun],
) -> tuple[tuple[MultiQueryCandidate, ...], tuple[QueryRankingOverlap, ...], int]:
    return fuse_query_rankings(
        request,
        tuple(
            QueryRankingInput(query=run.record.query, candidates=run.occurrences)
            for run in runs
        ),
    )


def fuse_query_rankings(
    request: MultiQueryRetrievalRequest,
    rankings: tuple[QueryRankingInput, ...],
) -> tuple[tuple[MultiQueryCandidate, ...], tuple[QueryRankingOverlap, ...], int]:
    """Pure deterministic cross-query RRF over already validated native rankings."""
    expected_participants = {
        item.query_identity: item for item in request.participating_queries()
    }
    allocated = {
        query.query_identity: depth
        for query, depth in zip(
            request.participating_queries(),
            request.allocated_depths_for_count(len(expected_participants)),
            strict=True,
        )
    }
    if len({item.query.query_identity for item in rankings}) != len(rankings):
        raise ValueError("cross-query fusion received a duplicate query identity")
    participant_order = [
        item.query_identity for item in request.participating_queries()
    ]
    supplied_order = [item.query.query_identity for item in rankings]
    if supplied_order != [
        identity for identity in participant_order if identity in set(supplied_order)
    ]:
        raise ValueError("query rankings do not preserve request order")
    for ranking in rankings:
        participant = expected_participants.get(ranking.query.query_identity)
        if participant is None or participant.query_text != ranking.query.query_text:
            raise ValueError("cross-query ranking does not match the request")
        if len(ranking.candidates) > allocated[ranking.query.query_identity]:
            raise ValueError("query ranking exceeds its allocated candidate depth")
        for candidate in ranking.candidates:
            if request.granularity == "document":
                if candidate.identity != candidate.canonical_document_id:
                    raise ValueError(
                        "document identity differs from canonical document"
                    )
            elif (
                candidate.winning_passage is None
                or candidate.identity != candidate.winning_passage.chunk.chunk_id
                or candidate.winning_passage.chunk.document_id
                != candidate.canonical_document_id
                or candidate.winning_passage.chunk.revision_id != candidate.revision_id
            ):
                raise ValueError(
                    "passage candidate identity or provenance is inconsistent"
                )
    if not request.allow_partial_results and {
        item.query.query_identity for item in rankings
    } != set(expected_participants):
        raise ValueError("strict fusion requires every participating query ranking")
    candidate_occurrences: dict[
        str, list[tuple[ParticipatingQuery, _CandidateOccurrence]]
    ] = defaultdict(list)
    query_sets: list[tuple[str, set[str]]] = []
    total_occurrences = 0
    for ranking in rankings:
        participant = ranking.query
        query_sets.append(
            (participant.query_identity, {item.identity for item in ranking.candidates})
        )
        total_occurrences += len(ranking.candidates)
        for item in ranking.candidates:
            candidate_occurrences[item.identity].append((participant, item))
    overlap: list[QueryRankingOverlap] = []
    for index, (first_id, first_set) in enumerate(query_sets):
        for second_id, second_set in query_sets[index + 1 :]:
            shared = len(first_set & second_set)
            union = len(first_set | second_set)
            overlap.append(
                QueryRankingOverlap(
                    first_query_identity=first_id,
                    second_query_identity=second_id,
                    shared_candidates=shared,
                    union_candidates=union,
                    jaccard=shared / union if union else 1.0,
                )
            )
    fused_rows = []
    for identity, found in candidate_occurrences.items():
        canonical = _candidate_canonical_tuple(found[0][1], request.granularity)
        for _participant, item in found[1:]:
            if _candidate_canonical_tuple(item, request.granularity) != canonical:
                raise ValueError(
                    "same canonical candidate identity has conflicting revision or passage metadata"
                )
        contributions: list[MultiQueryContribution] = []
        fused_score = 0.0
        for participant, item in found:
            weight = request.cross_query_fusion.weight_for(participant)
            contribution = weight / (
                request.cross_query_fusion.rank_constant + item.rank
            )
            if not math.isfinite(contribution) or contribution <= 0:
                raise ValueError(
                    "cross-query RRF contribution must be positive and finite"
                )
            fused_score += contribution
            contributions.append(
                MultiQueryContribution(
                    query_identity=participant.query_identity,
                    query_kind=participant.kind,
                    query_text=participant.query_text,
                    variant=participant.variant,
                    query_rank=item.rank,
                    backend_score=item.score,
                    score_semantics=item.score_semantics,
                    score_direction=item.score_direction,
                    retrieval_configuration_identity=item.retrieval_configuration_identity,
                    physical_index_identities=item.physical_index_identities,
                    cross_query_weight=weight,
                    rrf_contribution=contribution,
                    winning_passage=item.winning_passage,
                    hybrid_candidate=item.hybrid_candidate,
                )
            )
        first = found[0][1]
        fused_rows.append(
            MultiQueryCandidate(
                rank=1,
                identity=identity,
                granularity=request.granularity,
                canonical_document_id=first.canonical_document_id,
                revision_id=first.revision_id,
                winning_passage=next(
                    (
                        item.winning_passage
                        for _participant, item in found
                        if item.winning_passage
                    ),
                    None,
                ),
                cross_query_score=fused_score,
                contributions=tuple(contributions),
            )
        )
    ordered = sorted(
        fused_rows,
        key=lambda item: (
            -item.cross_query_score,
            item.canonical_document_id,
            item.revision_id,
            item.winning_passage.chunk.section_id if item.winning_passage else "",
            item.winning_passage.chunk.start_offset if item.winning_passage else -1,
            item.winning_passage.chunk.end_offset if item.winning_passage else -1,
            item.identity,
        ),
    )
    ranked = tuple(
        item.model_copy(update={"rank": index}) for index, item in enumerate(ordered, 1)
    )
    return ranked, tuple(overlap), total_occurrences


class MultiQueryRerankingInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate: RerankingCandidate
    cross_query_score: FiniteFloat = Field(gt=0)
    query_contributions: tuple[MultiQueryContribution, ...]


CanonicalTextResolver = Callable[[MultiQueryCandidate], tuple[str, str]]


def to_reranking_inputs(
    result: MultiQueryRetrievalResult,
    *,
    document_text_resolver: CanonicalTextResolver | None = None,
) -> tuple[MultiQueryRerankingInput, ...]:
    """Adapt fused candidates without dropping multi-query contribution provenance."""
    if result.status == "failed":
        raise ValueError("failed multi-query results cannot become reranking inputs")
    output = []
    for item in result.candidates:
        if item.granularity == "passage":
            if item.winning_passage is None:
                raise ValueError("fused passage candidate lacks canonical passage text")
            text = item.winning_passage.chunk.text
            representation_id = item.winning_passage.chunk.chunking_config_id
        else:
            if document_text_resolver is None:
                raise ValueError(
                    "document reranking requires a canonical text resolver"
                )
            text, representation_id = document_text_resolver(item)
        canonical = CanonicalCandidateReference(
            document_id=item.canonical_document_id,
            revision_id=item.revision_id,
            chunk_id=(item.identity if item.granularity == "passage" else None),
            section_id=(
                item.winning_passage.chunk.section_id
                if item.granularity == "passage" and item.winning_passage
                else None
            ),
            start_offset=(
                item.winning_passage.chunk.start_offset
                if item.granularity == "passage" and item.winning_passage
                else None
            ),
            end_offset=(
                item.winning_passage.chunk.end_offset
                if item.granularity == "passage" and item.winning_passage
                else None
            ),
        )
        candidate = RerankingCandidate(
            candidate_id=item.identity,
            text=text,
            original_rank=item.rank,
            ranking_level=item.granularity,
            canonical_provenance=canonical,
            text_representation_id=representation_id,
        )
        output.append(
            MultiQueryRerankingInput(
                candidate=candidate,
                cross_query_score=item.cross_query_score,
                query_contributions=item.contributions,
            )
        )
    return tuple(output)
