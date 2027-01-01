"""Provider-independent execution and deterministic learned ranking."""

from __future__ import annotations

import math
from time import perf_counter
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints

from aion.retrieval.reranking.candidate_pool import CandidatePoolResult, PoolCandidate
from aion.retrieval.reranking.contracts import (
    PairScoringRequest,
    RerankerModelIdentity,
    RerankingResult,
    RuntimeExecutionIdentity,
    TruncationObservation,
    pair_score_identity,
)

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class RerankerProvider(Protocol):
    identity: object
    configuration: object

    def score(self, request: PairScoringRequest) -> RerankingResult: ...


class LearnedRankedCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    pool_candidate: PoolCandidate
    original_pool_rank: int = Field(ge=1)
    final_rank: int = Field(ge=1)
    learned_score: FiniteFloat
    score_semantics: NonEmpty
    pair_score_identity: NonEmpty
    truncation: TruncationObservation


class RerankingEngineTiming(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    candidate_pool_construction_seconds: FiniteFloat = Field(ge=0)
    text_resolution_seconds: FiniteFloat = Field(ge=0)
    pair_score_cache_lookup_seconds: FiniteFloat = Field(ge=0)
    provider_scoring_seconds: FiniteFloat = Field(ge=0)
    final_ranking_seconds: FiniteFloat = Field(ge=0)
    engine_total_seconds: FiniteFloat = Field(ge=0)


class LearnedRerankingResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    status: Literal["succeeded", "failed"]
    query: NonEmpty
    pool_configuration_identity: NonEmpty
    model_identity: RerankerModelIdentity
    scoring_configuration_identity: NonEmpty
    ranked: tuple[LearnedRankedCandidate, ...] = ()
    scored_candidates: tuple[LearnedRankedCandidate, ...] = ()
    requested_candidate_count: int = Field(ge=0)
    unique_scoring_pair_count: int = Field(ge=0)
    reused_score_count: int = Field(ge=0)
    newly_scored_pair_count: int = Field(ge=0)
    returned_depth: int = Field(ge=0)
    provider_result: RerankingResult | None = None
    timing: RerankingEngineTiming
    failure_category: str | None = None
    failure_message: str | None = None


def rerank_candidate_pool(
    pool: CandidatePoolResult,
    provider: RerankerProvider,
    *,
    batch_size: int = 8,
    final_depth: int | None = None,
) -> LearnedRerankingResult:
    """Score a complete bounded pool and return an all-or-nothing ranking."""
    started = perf_counter()
    model_identity = provider.identity
    config_identity = provider.configuration.configuration_identity
    empty_timing = RerankingEngineTiming(
        candidate_pool_construction_seconds=pool.construction_seconds,
        text_resolution_seconds=pool.text_resolution_seconds,
        pair_score_cache_lookup_seconds=0,
        provider_scoring_seconds=0,
        final_ranking_seconds=0,
        engine_total_seconds=0,
    )
    if pool.status != "succeeded":
        return _failed(
            pool,
            model_identity,
            config_identity,
            "candidate_pool_failure",
            pool.failure_message or "candidate pool failed",
            empty_timing,
        )
    count = len(pool.candidates)
    depth = count if final_depth is None else final_depth
    if depth < 0:
        return _failed(
            pool,
            model_identity,
            config_identity,
            "invalid_input",
            "final depth cannot be negative",
            empty_timing,
        )
    if batch_size < 1 or batch_size > 256:
        return _failed(
            pool,
            model_identity,
            config_identity,
            "invalid_input",
            "batch size must be between 1 and 256",
            empty_timing,
        )
    if count == 0:
        timing = empty_timing.model_copy(
            update={"engine_total_seconds": _pipeline_elapsed(pool, started)}
        )
        return LearnedRerankingResult(
            status="succeeded",
            query=pool.query,
            pool_configuration_identity=pool.configuration_identity,
            model_identity=model_identity,
            scoring_configuration_identity=config_identity,
            requested_candidate_count=0,
            unique_scoring_pair_count=0,
            reused_score_count=0,
            newly_scored_pair_count=0,
            returned_depth=0,
            timing=timing,
        )
    representatives = {}
    candidate_keys = {}
    for item in pool.candidates:
        key = (item.candidate.text, item.candidate.text_representation_id)
        candidate_keys[item.identity] = key
        representatives.setdefault(
            key, item.candidate.model_copy(update={"original_rank": item.pool_rank})
        )
    request_candidates = tuple(representatives.values())
    try:
        request = PairScoringRequest(
            query=pool.query,
            candidates=request_candidates,
            configuration=provider.configuration,
            batch_size=batch_size,
        )
    except Exception as exc:  # noqa: BLE001
        timing = empty_timing.model_copy(
            update={"engine_total_seconds": _pipeline_elapsed(pool, started)}
        )
        return _failed(
            pool, model_identity, config_identity, "invalid_input", str(exc), timing
        )
    scoring_started = perf_counter()
    try:
        provider_result = provider.score(request)
    except Exception as exc:  # noqa: BLE001
        timing = empty_timing.model_copy(
            update={
                "provider_scoring_seconds": perf_counter() - scoring_started,
                "engine_total_seconds": _pipeline_elapsed(pool, started),
            }
        )
        return _failed(
            pool, model_identity, config_identity, "provider_failure", str(exc), timing
        )
    scoring_duration = perf_counter() - scoring_started
    if provider_result.status != "succeeded":
        timing = empty_timing.model_copy(
            update={
                "provider_scoring_seconds": scoring_duration,
                "engine_total_seconds": _pipeline_elapsed(pool, started),
            }
        )
        return _failed(
            pool,
            model_identity,
            config_identity,
            "provider_failure",
            provider_result.failure.message
            if provider_result.failure
            else "provider failed",
            timing,
            provider_result,
        )
    try:
        if provider_result.query != pool.query:
            raise ValueError("provider returned a result for a different query")
        if provider_result.configuration_identity != config_identity:
            raise ValueError("provider scoring configuration identity differs")
        if _stable_model_identity(
            provider_result.model_identity
        ) != _stable_model_identity(model_identity):
            raise ValueError("provider model identity differs")
        # AION-014B enriches parameter_count after loading the model. Preserve
        # that measured value while guarding the pinned semantic model identity.
        model_identity = provider_result.model_identity
        expected = {
            candidate.candidate_id: candidate for candidate in request_candidates
        }
        scored_representatives = {}
        for pair in provider_result.scores:
            candidate_id = pair.candidate.candidate_id
            if candidate_id not in expected:
                raise ValueError("provider returned an unknown candidate identity")
            if candidate_id in scored_representatives:
                raise ValueError("provider returned a duplicate candidate identity")
            original = expected[candidate_id]
            if (
                pair.candidate.text,
                pair.candidate.text_sha256,
                pair.candidate.canonical_provenance,
                pair.candidate.text_representation_id,
            ) != (
                original.text,
                original.text_sha256,
                original.canonical_provenance,
                original.text_representation_id,
            ):
                raise ValueError(
                    "provider score candidate text/provenance differs from pool"
                )
            if not math.isfinite(pair.score):
                raise ValueError("provider returned a nonfinite score")
            scored_representatives[candidate_id] = pair
        if set(scored_representatives) != set(expected):
            raise ValueError("provider score identities are incomplete")
        scored = {}
        for item in pool.candidates:
            representative = representatives[candidate_keys[item.identity]]
            pair = scored_representatives[representative.candidate_id]
            scored[item.identity] = pair.model_copy(
                update={
                    "candidate": item.candidate.model_copy(
                        update={"original_rank": item.pool_rank}
                    )
                }
            )
        execution = None
        if provider_result.runtime is not None:
            runtime = provider_result.runtime
            execution = RuntimeExecutionIdentity(
                backend=runtime.backend,
                device=runtime.device,
                precision=runtime.precision,
                torch_version=runtime.torch_version or "unknown",
                transformers_version=runtime.transformers_version or "unknown",
                sentence_transformers_version=runtime.sentence_transformers_version,
            )
        if execution is None:
            raise ValueError(
                "provider result lacks execution identity needed for score identity"
            )
        ranking_started = perf_counter()
        ordered = sorted(
            pool.candidates,
            key=lambda item: (
                -scored[item.identity].score,
                item.pool_rank,
                item.identity,
            ),
        )
        scored_candidates = tuple(
            LearnedRankedCandidate(
                pool_candidate=item,
                original_pool_rank=item.pool_rank,
                final_rank=rank,
                learned_score=scored[item.identity].score,
                score_semantics=scored[item.identity].score_semantics,
                pair_score_identity=pair_score_identity(
                    pool.query,
                    scored[item.identity].candidate,
                    provider.configuration,
                    execution,
                ),
                truncation=scored[item.identity].truncation,
            )
            for rank, item in enumerate(ordered, 1)
        )
        ranked = scored_candidates[:depth]
        ranking_duration = perf_counter() - ranking_started
        timing = RerankingEngineTiming(
            candidate_pool_construction_seconds=pool.construction_seconds,
            text_resolution_seconds=pool.text_resolution_seconds,
            pair_score_cache_lookup_seconds=0,
            provider_scoring_seconds=scoring_duration,
            final_ranking_seconds=ranking_duration,
            engine_total_seconds=_pipeline_elapsed(pool, started),
        )
        return LearnedRerankingResult(
            status="succeeded",
            query=pool.query,
            pool_configuration_identity=pool.configuration_identity,
            model_identity=model_identity,
            scoring_configuration_identity=config_identity,
            ranked=ranked,
            scored_candidates=scored_candidates,
            requested_candidate_count=count,
            unique_scoring_pair_count=len(representatives),
            reused_score_count=count - len(representatives),
            newly_scored_pair_count=len(representatives),
            returned_depth=len(ranked),
            provider_result=provider_result,
            timing=timing,
        )
    except (ValueError, KeyError, TypeError) as exc:
        timing = empty_timing.model_copy(
            update={
                "provider_scoring_seconds": scoring_duration,
                "engine_total_seconds": _pipeline_elapsed(pool, started),
            }
        )
        return _failed(
            pool,
            model_identity,
            config_identity,
            "invalid_score_output",
            str(exc),
            timing,
            provider_result,
        )


def _failed(
    pool, model, configuration, category, message, timing, provider_result=None
):
    return LearnedRerankingResult(
        status="failed",
        query=pool.query,
        pool_configuration_identity=pool.configuration_identity,
        model_identity=model,
        scoring_configuration_identity=configuration,
        requested_candidate_count=len(pool.candidates),
        unique_scoring_pair_count=len(pool.candidates),
        reused_score_count=0,
        newly_scored_pair_count=0,
        returned_depth=0,
        provider_result=provider_result,
        timing=timing,
        failure_category=category,
        failure_message=message,
    )


def _stable_model_identity(identity):
    return (
        identity.model_id,
        identity.revision,
        identity.architecture,
        identity.license,
        identity.config_sha256,
        identity.tokenizer_identity,
        identity.tokenizer_files_sha256,
        identity.weight_files,
    )


def _pipeline_elapsed(pool, call_started):
    """Pool construction plus the engine call, excluding earlier retrieval."""
    return pool.construction_seconds + perf_counter() - call_started
