"""Deterministic rank fusion over canonical sparse and dense retrieval results."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from time import perf_counter
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictInt,
    StringConstraints,
    model_serializer,
)

from aion.retrieval.corpus import Identity
from aion.retrieval.dense import DenseIndexError, DenseIndexManager
from aion.retrieval.results import (
    RankedDocumentHit,
    RankedRetrievalHit,
    RetrievalRequest,
)
from aion.retrieval.storage import (
    CorpusNotFoundError,
    LexicalIndexError,
    SQLiteCorpusStore,
)

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class HybridFusionConfiguration(BaseModel):
    """Semantic parameters for standard or weighted RRF."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    algorithm_id: Literal["rrf"] = "rrf"
    algorithm_version: Literal[1] = 1
    rank_constant: FiniteFloat = Field(default=60.0, gt=0)
    sparse_weight: FiniteFloat = Field(default=1.0, gt=0)
    dense_weight: FiniteFloat = Field(default=1.0, gt=0)
    sparse_depth: StrictInt = Field(default=100, ge=1, le=1000)
    dense_depth: StrictInt = Field(default=100, ge=1, le=1000)
    level: Literal["document", "passage"]
    tie_break_policy: Literal["canonical_provenance_ascending_v1"] = (
        "canonical_provenance_ascending_v1"
    )

    @property
    def configuration_id(self) -> str:
        payload = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        )
        return "hfc:" + hashlib.sha256(payload.encode()).hexdigest()


class FusionCandidateInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    identity: NonEmpty
    canonical_document_id: NonEmpty
    revision_id: NonEmpty
    rank: StrictInt = Field(ge=1)
    score: FiniteFloat
    score_direction: Literal["lower_is_better", "higher_is_better"]
    chunk: RankedRetrievalHit | None = None


class FusionComponentRanking(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    component: Literal["sparse", "dense"]
    query_identity: NonEmpty | None = None
    collection_id: Identity
    canonical_state_identity: NonEmpty | None = None
    representation_identity: NonEmpty
    retrieval_configuration_id: NonEmpty
    index_identity: NonEmpty
    query_policy_identity: str | None = None
    embedding_space_identity: str | None = None
    requested_depth: StrictInt = Field(ge=1, le=1000)
    candidates: tuple[FusionCandidateInput, ...]

    @property
    def actual_count(self) -> int:
        return len(self.candidates)


class FusionComponentProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    component: Literal["sparse", "dense"]
    rank: StrictInt = Field(ge=1)
    original_score: FiniteFloat
    score_direction: Literal["lower_is_better", "higher_is_better"]
    index_identity: NonEmpty
    retrieval_configuration_id: NonEmpty
    query_policy_identity: str | None = None
    embedding_space_identity: str | None = None
    weight: FiniteFloat = Field(gt=0)
    rank_constant: FiniteFloat = Field(gt=0)
    contribution: FiniteFloat
    winning_passage: RankedRetrievalHit | None = None

    @model_serializer(mode="wrap")
    def compact_optional_identity(self, handler):
        payload = handler(self)
        for name in ("query_policy_identity", "embedding_space_identity"):
            if payload[name] is None:
                payload.pop(name)
        return payload


class FusedCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rank: StrictInt = Field(ge=1)
    level: Literal["document", "passage"]
    identity: NonEmpty
    canonical_document_id: NonEmpty
    revision_id: NonEmpty
    section_id: str | None = None
    start_offset: int | None = Field(default=None, ge=0)
    end_offset: int | None = Field(default=None, gt=0)
    text_sha256: str | None = None
    fused_score: FiniteFloat
    sparse: FusionComponentProvenance | None = None
    dense: FusionComponentProvenance | None = None

    @model_serializer(mode="wrap")
    def compact_identity(self, handler):
        payload = handler(self)
        for name in ("section_id", "start_offset", "end_offset", "text_sha256"):
            if payload[name] is None:
                payload.pop(name)
        return payload


class HybridRetrievalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    query: NonEmpty
    collection_id: Identity
    sparse_configuration_id: NonEmpty
    sparse_expected_index_identity: NonEmpty | None = None
    sparse_query_policy_id: Literal["unicode_alnum_or_exact_dedup_v1"] = (
        "unicode_alnum_or_exact_dedup_v1"
    )
    dense_configuration_id: NonEmpty
    dense_expected_index_identity: NonEmpty | None = None
    fusion: HybridFusionConfiguration
    fused_depth: StrictInt = Field(default=10, ge=1, le=1000)


class HybridTimingObservations(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    query_embedding_seconds: FiniteFloat = Field(ge=0)
    sparse_execution_seconds: FiniteFloat = Field(ge=0)
    dense_execution_seconds: FiniteFloat = Field(ge=0)
    fusion_seconds: FiniteFloat = Field(ge=0)
    total_seconds: FiniteFloat = Field(ge=0)
    dense_snapshot_reused: bool | None = None
    dense_snapshot_build_seconds: FiniteFloat | None = Field(default=None, ge=0)


class HybridRetrievalResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request: HybridRetrievalRequest
    fusion_configuration_identity: NonEmpty
    hybrid_retrieval_configuration_identity: NonEmpty
    sparse_retrieval_configuration_identity: NonEmpty
    sparse_lexical_index_configuration_identity: NonEmpty
    sparse_index_identity: NonEmpty
    sparse_query_policy_identity: NonEmpty
    sparse_normalized_query_terms: tuple[NonEmpty, ...]
    dense_retrieval_configuration_identity: NonEmpty
    dense_index_identity: NonEmpty
    dense_embedding_space_identity: NonEmpty
    canonical_state_identity: NonEmpty
    sparse_requested_depth: StrictInt
    dense_requested_depth: StrictInt
    sparse_matching_candidate_count: StrictInt = Field(ge=0)
    sparse_matching_document_count: StrictInt | None = Field(default=None, ge=0)
    dense_eligible_candidate_count: StrictInt = Field(ge=0)
    sparse_returned_count: StrictInt = Field(ge=0)
    dense_returned_count: StrictInt = Field(ge=0)
    candidate_union_count: StrictInt = Field(ge=0)
    fused_requested_depth: StrictInt
    fused_returned_count: StrictInt = Field(ge=0)
    ranked: tuple[FusedCandidate, ...]
    timings: HybridTimingObservations
    fused_score_semantics: Literal[
        "reciprocal_rank_fusion_higher_is_better_not_probability"
    ] = "reciprocal_rank_fusion_higher_is_better_not_probability"


class HybridRetrievalFailure(RuntimeError):
    """Strict component failure; successful sibling results remain inspectable."""

    def __init__(
        self,
        component: str,
        category: str,
        message: str,
        *,
        sparse_result=None,
        dense_result=None,
    ):
        super().__init__(message)
        self.component = component
        self.category = category
        self.sparse_result = sparse_result
        self.dense_result = dense_result


class _EmbeddingProviderFailure(Exception):
    """Internal marker limited to the provider call itself."""


class _HybridPreparedQuery(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    space_identity: str
    vectors: tuple[tuple[float, ...], ...]
    provider_duration_seconds: float | None
    model_load_duration_seconds: float | None
    elapsed_seconds: float


def _canonical_sort_key(candidate: FusedCandidate) -> tuple:
    if candidate.level == "document":
        return (candidate.canonical_document_id, candidate.revision_id)
    return (
        candidate.canonical_document_id,
        candidate.revision_id,
        candidate.section_id or "",
        candidate.start_offset if candidate.start_offset is not None else -1,
        candidate.end_offset if candidate.end_offset is not None else -1,
        candidate.identity,
    )


def _component_map(
    ranking: FusionComponentRanking, level: str
) -> dict[str, FusionCandidateInput]:
    if len(ranking.candidates) > ranking.requested_depth:
        raise ValueError("component returned more candidates than its requested depth")
    output: dict[str, FusionCandidateInput] = {}
    previous = 0
    for candidate in ranking.candidates:
        if candidate.rank != previous + 1:
            raise ValueError("component ranks must be contiguous and one-based")
        previous = candidate.rank
        if candidate.identity in output:
            raise ValueError("duplicate candidate identity in component ranking")
        if not math.isfinite(candidate.score):
            raise ValueError("component score must be finite")
        if level == "passage":
            if candidate.chunk is None:
                raise ValueError("passage fusion candidate lacks exact canonical chunk")
            chunk = candidate.chunk.chunk
            if candidate.identity != chunk.chunk_id:
                raise ValueError(
                    "passage candidate identity differs from canonical chunk"
                )
            if (candidate.canonical_document_id, candidate.revision_id) != (
                chunk.document_id,
                chunk.revision_id,
            ):
                raise ValueError("passage candidate provenance is inconsistent")
            if chunk.chunking_config_id != ranking.representation_identity:
                raise ValueError("passage candidate has an incompatible representation")
        else:
            if candidate.identity != candidate.canonical_document_id:
                raise ValueError("document candidate identity must be its canonical ID")
            if candidate.chunk is not None:
                if candidate.chunk.chunk.document_id != candidate.canonical_document_id:
                    raise ValueError(
                        "document winning passage belongs to another document"
                    )
                if candidate.chunk.chunk.revision_id != candidate.revision_id:
                    raise ValueError(
                        "document winning passage has a different revision"
                    )
        output[candidate.identity] = candidate
    return output


def fuse_rankings(
    sparse: FusionComponentRanking,
    dense: FusionComponentRanking,
    configuration: HybridFusionConfiguration,
    *,
    final_depth: int,
) -> tuple[FusedCandidate, ...]:
    """Pure deterministic RRF over validated canonical component rankings."""
    if final_depth < 1 or final_depth > 1000:
        raise ValueError("final depth must be between 1 and 1000")
    if sparse.component != "sparse" or dense.component != "dense":
        raise ValueError("fusion requires one sparse and one dense ranking")
    if sparse.collection_id != dense.collection_id:
        raise ValueError("component collection identities differ")
    if (
        sparse.canonical_state_identity is not None
        and dense.canonical_state_identity is not None
        and sparse.canonical_state_identity != dense.canonical_state_identity
    ):
        raise ValueError("component canonical collection states differ")
    if sparse.requested_depth != configuration.sparse_depth:
        raise ValueError("sparse component depth differs from fusion configuration")
    if dense.requested_depth != configuration.dense_depth:
        raise ValueError("dense component depth differs from fusion configuration")
    if (
        configuration.level == "passage"
        and sparse.representation_identity != dense.representation_identity
    ):
        raise ValueError("passage fusion requires identical canonical representations")
    smap = _component_map(sparse, configuration.level)
    dmap = _component_map(dense, configuration.level)
    if any(item.score_direction != "lower_is_better" for item in smap.values()):
        raise ValueError("sparse component scores must be ascending BM25 scores")
    if any(item.score_direction != "higher_is_better" for item in dmap.values()):
        raise ValueError("dense component scores must be descending similarities")
    sparse_scores = [item.score for item in sparse.candidates]
    if any(left > right for left, right in itertools.pairwise(sparse_scores)):
        raise ValueError("sparse candidates are not ordered by ascending BM25 score")
    dense_scores = [item.score for item in dense.candidates]
    if any(left < right for left, right in itertools.pairwise(dense_scores)):
        raise ValueError("dense candidates are not ordered by descending similarity")
    union = set(smap) | set(dmap)
    fused: list[FusedCandidate] = []
    for identity in union:
        s = smap.get(identity)
        d = dmap.get(identity)
        if s is not None and d is not None:
            if (s.canonical_document_id, s.revision_id) != (
                d.canonical_document_id,
                d.revision_id,
            ):
                raise ValueError("components observed incompatible canonical revisions")
            if configuration.level == "passage":
                sc, dc = s.chunk.chunk, d.chunk.chunk
                if (
                    sc.chunk_id,
                    sc.document_id,
                    sc.revision_id,
                    sc.section_id,
                    sc.start_offset,
                    sc.end_offset,
                    sc.text_sha256,
                ) != (
                    dc.chunk_id,
                    dc.document_id,
                    dc.revision_id,
                    dc.section_id,
                    dc.start_offset,
                    dc.end_offset,
                    dc.text_sha256,
                ):
                    raise ValueError(
                        "shared passage identity has conflicting canonical provenance"
                    )
        base = s or d
        assert base is not None
        scontribution = (
            configuration.sparse_weight / (configuration.rank_constant + s.rank)
            if s
            else None
        )
        dcontribution = (
            configuration.dense_weight / (configuration.rank_constant + d.rank)
            if d
            else None
        )
        total = (scontribution or 0.0) + (dcontribution or 0.0)
        if (
            not math.isfinite(total)
            or (scontribution is not None and not math.isfinite(scontribution))
            or (dcontribution is not None and not math.isfinite(dcontribution))
        ):
            raise ValueError("RRF contribution is not finite")

        def provenance(component, item, weight, contribution):
            if item is None:
                return None
            return FusionComponentProvenance(
                component=component,
                rank=item.rank,
                original_score=item.score,
                score_direction=item.score_direction,
                index_identity=(
                    sparse if component == "sparse" else dense
                ).index_identity,
                retrieval_configuration_id=(
                    sparse if component == "sparse" else dense
                ).retrieval_configuration_id,
                query_policy_identity=(
                    sparse if component == "sparse" else dense
                ).query_policy_identity,
                embedding_space_identity=(
                    sparse if component == "sparse" else dense
                ).embedding_space_identity,
                weight=weight,
                rank_constant=configuration.rank_constant,
                contribution=contribution,
                winning_passage=item.chunk,
            )

        first = s or d
        chunk_hit = first.chunk
        chunk = chunk_hit.chunk if chunk_hit else None
        fused.append(
            FusedCandidate(
                rank=1,
                level=configuration.level,
                identity=identity,
                canonical_document_id=base.canonical_document_id,
                revision_id=base.revision_id,
                section_id=chunk.section_id
                if configuration.level == "passage" and chunk
                else None,
                start_offset=chunk.start_offset
                if configuration.level == "passage" and chunk
                else None,
                end_offset=chunk.end_offset
                if configuration.level == "passage" and chunk
                else None,
                text_sha256=chunk.text_sha256
                if configuration.level == "passage" and chunk
                else None,
                fused_score=total,
                sparse=provenance(
                    "sparse", s, configuration.sparse_weight, scontribution
                )
                if s
                else None,
                dense=provenance("dense", d, configuration.dense_weight, dcontribution)
                if d
                else None,
            )
        )
    ordered = sorted(
        fused, key=lambda item: (-item.fused_score, *_canonical_sort_key(item))
    )[:final_depth]
    return tuple(
        candidate.model_copy(update={"rank": rank})
        for rank, candidate in enumerate(ordered, 1)
    )


def _logical_identity(payload: object) -> str:
    value = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return "hrc:" + hashlib.sha256(value.encode()).hexdigest()


def _index_failure_category(component: str, error: Exception) -> str:
    message = str(error).casefold()
    if "expected" in message and "identity" in message:
        return "expected_index_identity_mismatch"
    if "stale" in message or "generation" in message:
        return f"stale_{component}_index"
    if "missing" in message:
        return f"missing_{component}_index"
    return f"incompatible_{component}_index"


def _fusion_failure_category(error: ValueError) -> str:
    message = str(error).casefold()
    if "representation" in message:
        return "incompatible_passage_representation"
    if "provenance" in message or "revision" in message:
        return "incompatible_canonical_provenance"
    return "invalid_component_ranking"


def _component_input_from_passage(
    hit: RankedRetrievalHit, component: str
) -> FusionCandidateInput:
    return FusionCandidateInput(
        identity=hit.chunk.chunk_id,
        canonical_document_id=hit.chunk.document_id,
        revision_id=hit.chunk.revision_id,
        rank=hit.rank,
        score=hit.score,
        score_direction="lower_is_better"
        if component == "sparse"
        else "higher_is_better",
        chunk=hit,
    )


def _component_input_from_document(
    hit: RankedDocumentHit, component: str
) -> FusionCandidateInput:
    return FusionCandidateInput(
        identity=hit.canonical_document_id,
        canonical_document_id=hit.canonical_document_id,
        revision_id=hit.best_chunk.chunk.revision_id,
        rank=hit.rank,
        score=hit.score,
        score_direction="lower_is_better"
        if component == "sparse"
        else "higher_is_better",
        chunk=hit.best_chunk,
    )


class HybridRetriever:
    """Sequential sparse+dense retrieval over one shared SQLite read snapshot."""

    def __init__(self, store: SQLiteCorpusStore, dense: DenseIndexManager):
        if dense.store is not store:
            raise ValueError("hybrid components must share the same SQLiteCorpusStore")
        self.store = store
        self.dense = dense

    def _prepare_dense_query(
        self, request: HybridRetrievalRequest
    ) -> _HybridPreparedQuery:
        descriptor = self.dense.get_descriptor(request.dense_configuration_id)
        if (
            request.dense_expected_index_identity
            and descriptor.index_identity != request.dense_expected_index_identity
        ):
            raise DenseIndexError("expected dense index identity does not match")
        configuration = descriptor.configuration
        space_row = self.store.connection.execute(
            "SELECT space_json FROM embedding_spaces WHERE embedding_space_id=?",
            (configuration.embedding_space_id,),
        ).fetchone()
        if space_row is None:
            raise DenseIndexError("dense index embedding space is missing")
        from aion.retrieval.embeddings import EmbeddingSpaceConfig

        space = EmbeddingSpaceConfig.model_validate_json(space_row[0])
        started = perf_counter()
        try:
            result = self.dense._provider_for_space(space).embed_query_result(
                request.query
            )
        except Exception as error:
            raise _EmbeddingProviderFailure from error
        elapsed = perf_counter() - started
        if result.embedding_space_id != space.identity or len(result.vectors) != 1:
            raise DenseIndexError("query embedding result is incompatible")
        return _HybridPreparedQuery(
            space_identity=space.identity,
            vectors=(tuple(float(value) for value in result.vectors[0]),),
            provider_duration_seconds=result.observation.provider_duration_seconds,
            model_load_duration_seconds=result.observation.model_load_duration_seconds,
            elapsed_seconds=elapsed,
        )

    def retrieve(self, request: HybridRetrievalRequest) -> HybridRetrievalResult:
        started = perf_counter()
        if self.store.connection.in_transaction:
            raise HybridRetrievalFailure(
                "hybrid",
                "incompatible_collection_state",
                "hybrid retrieval requires an idle shared SQLite connection; a transaction is already active",
            )
        try:
            prepared = self._prepare_dense_query(request)
        except DenseIndexError as error:
            category = _index_failure_category("dense", error)
            raise HybridRetrievalFailure(
                "dense", category, "dense index validation failed"
            ) from error
        except _EmbeddingProviderFailure as error:
            raise HybridRetrievalFailure(
                "dense", "embedding_provider_failure", "query embedding failed"
            ) from error
        except Exception as error:
            raise HybridRetrievalFailure(
                "dense",
                "unexpected_execution_failure",
                "dense query preparation failed",
            ) from error
        cfg = request.fusion
        passage_depth = cfg.sparse_depth if cfg.level == "passage" else 1
        sparse_request = RetrievalRequest(
            query=request.query,
            collection_id=request.collection_id,
            top_k=passage_depth,
            document_top_k=cfg.sparse_depth if cfg.level == "document" else None,
            configuration_id=request.sparse_configuration_id,
            expected_index_identity=request.sparse_expected_index_identity,
            query_policy_id=request.sparse_query_policy_id,
        )
        dense_request = RetrievalRequest(
            query=request.query,
            collection_id=request.collection_id,
            top_k=cfg.dense_depth if cfg.level == "passage" else 1,
            configuration_id=request.dense_configuration_id,
            expected_index_identity=request.dense_expected_index_identity,
        )
        sparse_result = dense_result = None
        connection = self.store.connection
        try:
            connection.execute("BEGIN")
            collection = self.store.get_collection(request.collection_id)
            sparse_result = self.store.retrieve_in_transaction(sparse_request)
            dense_result = self.dense.retrieve_in_transaction(
                dense_request,
                document_top_k=cfg.dense_depth if cfg.level == "document" else None,
                prepared_query=prepared,
            )
            state_rows = connection.execute(
                "SELECT cm.document_id,cm.revision_id,d.current_metadata_snapshot_id FROM collection_membership cm JOIN documents d ON d.document_id=cm.document_id WHERE cm.collection_id=? ORDER BY cm.document_id",
                (request.collection_id,),
            ).fetchall()
            canonical_state = _logical_identity(
                (
                    collection.collection_id,
                    [(row[0], row[1], row[2]) for row in state_rows],
                    sparse_result.chunking_configuration_id,
                    dense_result.chunking_configuration_id,
                    sparse_result.index_identity,
                    dense_result.index_identity,
                )
            )
            connection.commit()
        except LexicalIndexError as error:
            connection.rollback()
            raise HybridRetrievalFailure(
                "sparse",
                _index_failure_category("sparse", error),
                "sparse index validation failed",
                sparse_result=sparse_result,
                dense_result=dense_result,
            ) from error
        except DenseIndexError as error:
            connection.rollback()
            raise HybridRetrievalFailure(
                "dense",
                _index_failure_category("dense", error),
                "dense index validation failed",
                sparse_result=sparse_result,
                dense_result=dense_result,
            ) from error
        except CorpusNotFoundError as error:
            connection.rollback()
            raise HybridRetrievalFailure(
                "hybrid",
                "invalid_collection_eligibility",
                "collection eligibility could not be resolved",
                sparse_result=sparse_result,
                dense_result=dense_result,
            ) from error
        except HybridRetrievalFailure:
            if connection.in_transaction:
                connection.rollback()
            raise
        except Exception as error:
            if connection.in_transaction:
                connection.rollback()
            raise HybridRetrievalFailure(
                "hybrid",
                "unexpected_execution_failure",
                "hybrid retrieval execution failed",
                sparse_result=sparse_result,
                dense_result=dense_result,
            ) from error
        if sparse_result is None or dense_result is None:
            raise HybridRetrievalFailure(
                "hybrid",
                "unexpected_execution_failure",
                "component did not return a result",
                sparse_result=sparse_result,
                dense_result=dense_result,
            )
        if cfg.level == "document":
            sparse_hits = sparse_result.document_hits
            dense_hits = dense_result.document_hits
            s_candidates = tuple(
                _component_input_from_document(hit, "sparse") for hit in sparse_hits
            )
            d_candidates = tuple(
                _component_input_from_document(hit, "dense") for hit in dense_hits
            )
            s_rep = sparse_result.chunking_configuration_id or "whole_document"
            d_rep = dense_result.chunking_configuration_id or "whole_document"
        else:
            s_candidates = tuple(
                _component_input_from_passage(hit, "sparse")
                for hit in sparse_result.hits
            )
            d_candidates = tuple(
                _component_input_from_passage(hit, "dense") for hit in dense_result.hits
            )
            s_rep = sparse_result.chunking_configuration_id or "legacy"
            d_rep = dense_result.chunking_configuration_id or "legacy"
        sparse_rank = FusionComponentRanking(
            component="sparse",
            query_identity=_logical_identity(request.query),
            collection_id=request.collection_id,
            canonical_state_identity=canonical_state,
            representation_identity=s_rep,
            retrieval_configuration_id=sparse_result.retrieval_configuration_id
            or "legacy",
            index_identity=sparse_result.index_identity,
            query_policy_identity=sparse_result.query_policy_identity,
            requested_depth=cfg.sparse_depth,
            candidates=s_candidates,
        )
        dense_rank = FusionComponentRanking(
            component="dense",
            query_identity=_logical_identity(request.query),
            collection_id=request.collection_id,
            canonical_state_identity=canonical_state,
            representation_identity=d_rep,
            retrieval_configuration_id=request.dense_configuration_id,
            index_identity=dense_result.index_identity,
            embedding_space_identity=dense_result.embedding_space_identity,
            requested_depth=cfg.dense_depth,
            candidates=d_candidates,
        )
        fusion_started = perf_counter()
        try:
            ranked = fuse_rankings(
                sparse_rank, dense_rank, cfg, final_depth=request.fused_depth
            )
        except ValueError as error:
            raise HybridRetrievalFailure(
                "hybrid",
                _fusion_failure_category(error),
                "component rankings are incompatible with the requested fusion",
                sparse_result=sparse_result,
                dense_result=dense_result,
            ) from error
        fusion_duration = perf_counter() - fusion_started
        component_payload = {
            "fusion": cfg.configuration_id,
            "sparse_retrieval": sparse_rank.retrieval_configuration_id,
            "sparse_index": sparse_rank.index_identity,
            "sparse_policy": sparse_rank.query_policy_identity,
            "dense_retrieval": dense_rank.retrieval_configuration_id,
            "dense_index": dense_rank.index_identity,
            "dense_space": dense_rank.embedding_space_identity,
            "collection_state": canonical_state,
        }
        return HybridRetrievalResult(
            request=request,
            fusion_configuration_identity=cfg.configuration_id,
            hybrid_retrieval_configuration_identity=_logical_identity(
                component_payload
            ),
            sparse_retrieval_configuration_identity=sparse_rank.retrieval_configuration_id,
            sparse_lexical_index_configuration_identity=sparse_result.lexical_index_configuration_id
            or "legacy",
            sparse_index_identity=sparse_rank.index_identity,
            sparse_query_policy_identity=sparse_rank.query_policy_identity or "unknown",
            sparse_normalized_query_terms=sparse_result.query_terms,
            dense_retrieval_configuration_identity=dense_rank.retrieval_configuration_id,
            dense_index_identity=dense_rank.index_identity,
            dense_embedding_space_identity=dense_rank.embedding_space_identity
            or "unknown",
            canonical_state_identity=canonical_state,
            sparse_requested_depth=cfg.sparse_depth,
            dense_requested_depth=cfg.dense_depth,
            sparse_matching_candidate_count=sparse_result.candidate_count,
            sparse_matching_document_count=sparse_result.document_candidate_count,
            dense_eligible_candidate_count=dense_result.candidate_count,
            sparse_returned_count=len(s_candidates),
            dense_returned_count=len(d_candidates),
            candidate_union_count=len(
                {x.identity for x in s_candidates} | {x.identity for x in d_candidates}
            ),
            fused_requested_depth=request.fused_depth,
            fused_returned_count=len(ranked),
            ranked=ranked,
            timings=HybridTimingObservations(
                query_embedding_seconds=prepared.elapsed_seconds,
                sparse_execution_seconds=sparse_result.elapsed_seconds,
                dense_execution_seconds=dense_result.elapsed_seconds,
                fusion_seconds=fusion_duration,
                total_seconds=perf_counter() - started,
                dense_snapshot_reused=dense_result.stage_timings.snapshot_reused
                if dense_result.stage_timings
                else None,
                dense_snapshot_build_seconds=dense_result.stage_timings.snapshot_build_seconds
                if dense_result.stage_timings
                else None,
            ),
        )
