"""Deterministic candidate pools over existing AION retrieval results."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from time import perf_counter
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    model_validator,
)

from aion.retrieval.corpus import CorpusChunk
from aion.retrieval.hybrid import (
    FusedCandidate,
    FusionCandidateInput,
    FusionComponentProvenance,
    FusionComponentRanking,
    HybridFusionConfiguration,
    HybridRetrievalResult,
    fuse_rankings,
)
from aion.retrieval.reranking.contracts import (
    CanonicalCandidateReference,
    RerankingCandidate,
)
from aion.retrieval.results import (
    RankedDocumentHit,
    RankedRetrievalHit,
    RetrievalResult,
)

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
PoolMode = Literal[
    "sparse_only",
    "dense_only",
    "standard_rrf",
    "weighted_rrf",
    "round_robin_union",
    "rrf_ordered_union",
    "hybrid_ranked",
]


def _identity(prefix: str, payload: object) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return f"{prefix}:" + hashlib.sha256(encoded.encode()).hexdigest()


class CandidatePoolConfiguration(BaseModel):
    """Stable candidate construction settings, with no execution timestamps."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    mode: PoolMode
    level: Literal["document", "passage"]
    sparse_depth: int = Field(ge=1, le=1000)
    dense_depth: int = Field(ge=1, le=1000)
    candidate_cap: int | None = Field(default=100, ge=1, le=2000)
    union_ordering_policy: Literal[
        "sparse_first_round_robin_v1", "standard_rrf_v1", "component_rank_v1"
    ]
    fusion: HybridFusionConfiguration | None = None
    tie_break_policy: Literal[
        "component_order_then_canonical_identity_v1",
        "rrf_score_then_canonical_provenance_v1",
    ]
    text_representation_strategy: NonEmpty

    @model_validator(mode="after")
    def ordering_matches_pool_mode(self):
        expected = {
            "sparse_only": "component_rank_v1",
            "dense_only": "component_rank_v1",
            "standard_rrf": "standard_rrf_v1",
            "weighted_rrf": "standard_rrf_v1",
            "round_robin_union": "sparse_first_round_robin_v1",
            "rrf_ordered_union": "standard_rrf_v1",
            "hybrid_ranked": "component_rank_v1",
        }[self.mode]
        if self.union_ordering_policy != expected:
            raise ValueError("union ordering policy conflicts with pool mode")
        expected_tie_break = (
            "rrf_score_then_canonical_provenance_v1"
            if self.mode
            in {"standard_rrf", "weighted_rrf", "rrf_ordered_union", "hybrid_ranked"}
            else "component_order_then_canonical_identity_v1"
        )
        if self.tie_break_policy != expected_tie_break:
            raise ValueError("tie-break policy conflicts with pool ordering")
        if self.mode == "weighted_rrf" and self.fusion is None:
            raise ValueError("weighted_rrf requires explicit fusion settings")
        return self

    @property
    def configuration_identity(self) -> str:
        return _identity("rpcfg", self.model_dump(mode="json"))


class CandidateComponentProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    component: Literal["sparse", "dense"]
    original_rank: int = Field(ge=1)
    original_score: FiniteFloat
    score_direction: Literal["lower_is_better", "higher_is_better"]
    index_identity: NonEmpty
    retrieval_configuration_id: NonEmpty
    query_policy_identity: str | None = None
    embedding_space_identity: str | None = None
    winning_passage: RankedRetrievalHit | None = None


class PoolCandidate(BaseModel):
    """One exact canonical candidate with component provenance kept separately."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    identity: NonEmpty
    level: Literal["document", "passage"]
    canonical_document_id: NonEmpty
    revision_id: NonEmpty
    section_id: str | None = None
    start_offset: int | None = Field(default=None, ge=0)
    end_offset: int | None = Field(default=None, gt=0)
    text_representation_id: NonEmpty
    candidate: RerankingCandidate
    sparse: CandidateComponentProvenance | None = None
    dense: CandidateComponentProvenance | None = None
    fused_score: FiniteFloat | None = None
    pool_rank: int = Field(ge=1)


class CandidatePoolDiagnostics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    sparse_component_size: int = Field(ge=0)
    dense_component_size: int = Field(ge=0)
    full_union_size: int = Field(ge=0)
    pre_cap_size: int = Field(ge=0)
    excluded_before_cap: int = Field(ge=0)
    shared_count: int = Field(ge=0)
    sparse_exclusive_count: int = Field(ge=0)
    dense_exclusive_count: int = Field(ge=0)
    selected_count: int = Field(ge=0)
    excluded_by_cap: int = Field(ge=0)


class CandidatePoolResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    status: Literal["succeeded", "failed"]
    query: NonEmpty
    configuration: CandidatePoolConfiguration
    configuration_identity: NonEmpty
    candidates: tuple[PoolCandidate, ...] = ()
    diagnostics: CandidatePoolDiagnostics
    construction_seconds: FiniteFloat = Field(ge=0)
    text_resolution_seconds: FiniteFloat = Field(ge=0)
    failure_category: str | None = None
    failure_message: str | None = None


TextResolver = Callable[
    [Literal["document", "passage"], str, str, str, RankedRetrievalHit | None],
    tuple[str, str],
]


def sqlite_canonical_text_resolver(
    connection,
    *,
    whole_document_chunking_configuration_id: str,
    collection_id: str | None = None,
) -> TextResolver:
    """Resolve exact canonical text with a caller-supplied SQLite connection.

    Use a URI ``mode=ro`` connection for authoritative corpora; this function
    executes SELECT statements only and never constructs the mutable store.
    """
    if not whole_document_chunking_configuration_id:
        raise ValueError("whole-document chunking configuration identity is required")

    def resolve(level, identity, document_id, revision_id, winning_passage):
        if collection_id is not None:
            membership = connection.execute(
                "SELECT revision_id FROM collection_membership WHERE collection_id=? AND document_id=?",
                (collection_id, document_id),
            ).fetchone()
            if membership is None or membership["revision_id"] != revision_id:
                raise ValueError(
                    "canonical candidate revision is not selected in this collection"
                )
        if level == "passage":
            rows = connection.execute(
                "SELECT chunk_id, revision_id, document_id, section_id, chunk_json FROM chunks WHERE chunk_id=?",
                (identity,),
            ).fetchall()
            if len(rows) != 1:
                raise ValueError("canonical passage is missing or ambiguous")
            row = rows[0]
            chunk = CorpusChunk.model_validate_json(row["chunk_json"])
            if (
                chunk.chunk_id,
                chunk.revision_id,
                chunk.document_id,
                chunk.section_id,
            ) != (
                row["chunk_id"],
                row["revision_id"],
                row["document_id"],
                row["section_id"],
            ):
                raise ValueError("canonical passage storage identity is inconsistent")
            if (chunk.document_id, chunk.revision_id) != (document_id, revision_id):
                raise ValueError(
                    "resolved passage belongs to a different canonical revision"
                )
            if winning_passage is not None and chunk != winning_passage.chunk:
                raise ValueError("resolved passage conflicts with component provenance")
            return chunk.text, f"canonical_passage:{chunk.chunking_config_id}"
        rows = connection.execute(
            "SELECT chunk_id FROM chunks WHERE document_id=? AND revision_id=? AND section_id='whole_document' AND chunking_configuration_id=? ORDER BY chunk_id",
            (document_id, revision_id, whole_document_chunking_configuration_id),
        ).fetchall()
        if len(rows) != 1:
            raise ValueError(
                "canonical whole-document representation is missing or ambiguous"
            )
        chunk_rows = connection.execute(
            "SELECT chunk_id, revision_id, document_id, section_id, chunk_json FROM chunks WHERE chunk_id=?",
            (rows[0]["chunk_id"],),
        ).fetchall()
        if len(chunk_rows) != 1:
            raise ValueError("canonical whole-document chunk is missing")
        chunk_row = chunk_rows[0]
        chunk = CorpusChunk.model_validate_json(chunk_row["chunk_json"])
        if (chunk.chunk_id, chunk.revision_id, chunk.document_id, chunk.section_id) != (
            chunk_row["chunk_id"],
            chunk_row["revision_id"],
            chunk_row["document_id"],
            chunk_row["section_id"],
        ):
            raise ValueError(
                "canonical whole-document storage identity is inconsistent"
            )
        if chunk.text_sha256 != hashlib.sha256(chunk.text.encode("utf-8")).hexdigest():
            raise ValueError("canonical whole-document text fingerprint is invalid")
        return (
            chunk.text,
            f"canonical_whole_document:{whole_document_chunking_configuration_id}",
        )

    return resolve


def component_rankings_from_results(
    sparse_result: RetrievalResult,
    dense_result: RetrievalResult,
    *,
    level: Literal["document", "passage"],
    canonical_state_identity: str | None = None,
) -> tuple[FusionComponentRanking, FusionComponentRanking]:
    """Adapt native sparse/dense results to the already-used hybrid contract."""
    if sparse_result.request.query != dense_result.request.query:
        raise ValueError("component query identity differs")
    if sparse_result.request.collection_id != dense_result.request.collection_id:
        raise ValueError("component collection identities differ")
    query_id = _identity("hrc", sparse_result.request.query)
    if level == "document":
        s_hits, d_hits = sparse_result.document_hits, dense_result.document_hits
        s_candidates = tuple(_document_input(hit, "sparse") for hit in s_hits)
        d_candidates = tuple(_document_input(hit, "dense") for hit in d_hits)
    else:
        s_candidates = tuple(
            _passage_input(hit, "sparse") for hit in sparse_result.hits
        )
        d_candidates = tuple(_passage_input(hit, "dense") for hit in dense_result.hits)
    s_rep = sparse_result.chunking_configuration_id or "whole_document"
    d_rep = dense_result.chunking_configuration_id or "whole_document"
    return (
        FusionComponentRanking(
            component="sparse",
            query_identity=query_id,
            collection_id=sparse_result.request.collection_id,
            canonical_state_identity=canonical_state_identity,
            representation_identity=s_rep,
            retrieval_configuration_id=sparse_result.retrieval_configuration_id
            or sparse_result.request.configuration_id,
            index_identity=sparse_result.index_identity,
            query_policy_identity=sparse_result.query_policy_identity,
            requested_depth=(
                sparse_result.request.document_top_k
                if level == "document" and sparse_result.request.document_top_k
                else sparse_result.request.top_k
            ),
            candidates=s_candidates,
        ),
        FusionComponentRanking(
            component="dense",
            query_identity=query_id,
            collection_id=dense_result.request.collection_id,
            canonical_state_identity=canonical_state_identity,
            representation_identity=d_rep,
            retrieval_configuration_id=dense_result.retrieval_configuration_id
            or dense_result.request.configuration_id,
            index_identity=dense_result.index_identity,
            embedding_space_identity=dense_result.embedding_space_identity,
            requested_depth=(
                dense_result.request.document_top_k
                if level == "document" and dense_result.request.document_top_k
                else dense_result.request.top_k
            ),
            candidates=d_candidates,
        ),
    )


def _passage_input(hit: RankedRetrievalHit, component: str) -> FusionCandidateInput:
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


def _document_input(hit: RankedDocumentHit, component: str) -> FusionCandidateInput:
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


def build_candidate_pool(
    query: str,
    configuration: CandidatePoolConfiguration,
    *,
    sparse: FusionComponentRanking | None = None,
    dense: FusionComponentRanking | None = None,
    hybrid_result: HybridRetrievalResult | None = None,
    text_resolver: TextResolver | None = None,
) -> CandidatePoolResult:
    """Build a deterministic pool; relevance labels are not accepted here."""
    started = perf_counter()
    text_resolution_seconds = 0.0
    original_resolver = text_resolver
    if original_resolver is not None:

        def timed_resolver(*args):
            nonlocal text_resolution_seconds
            resolve_started = perf_counter()
            try:
                return original_resolver(*args)
            finally:
                text_resolution_seconds += perf_counter() - resolve_started

        text_resolver = timed_resolver
    try:
        if not query.strip():
            raise ValueError("query must be nonempty")
        if (
            configuration.mode in {"hybrid_ranked", "standard_rrf"}
            and hybrid_result is not None
        ):
            if hybrid_result is None:
                raise ValueError("hybrid_ranked mode requires a captured hybrid result")
            if configuration.mode == "standard_rrf" and (
                hybrid_result.request.fusion.sparse_weight != 1
                or hybrid_result.request.fusion.dense_weight != 1
                or hybrid_result.request.fusion.rank_constant != 60
            ):
                raise ValueError(
                    "standard_rrf requires rank constant 60 and equal weights"
                )
            candidates, sizes, full_union, pre_cap = _from_hybrid(
                query, configuration, hybrid_result, text_resolver
            )
            return _success(
                query,
                configuration,
                candidates,
                sizes,
                started,
                union=full_union,
                pre_cap_size=pre_cap,
                text_resolution_seconds=text_resolution_seconds,
            )
        if configuration.mode == "hybrid_ranked":
            raise ValueError("hybrid_ranked mode requires a captured hybrid result")
        if configuration.mode in {"sparse_only", "dense_only"}:
            selected = sparse if configuration.mode == "sparse_only" else dense
            if selected is None:
                raise ValueError(f"{configuration.mode} requires its component ranking")
            if selected.component != (
                "sparse" if configuration.mode == "sparse_only" else "dense"
            ):
                raise ValueError("component kind does not match pool mode")
            ranked = _validate_single(selected, query, configuration)
            ids = {item.identity for item in ranked}
            selected_ranked = ranked[: configuration.candidate_cap]
            candidates = _pool_rows(
                query,
                configuration,
                [_single_fused(selected, item) for item in selected_ranked],
                text_resolver,
            )
            return _success(
                query,
                configuration,
                candidates,
                (len(ranked), 0)
                if selected.component == "sparse"
                else (0, len(ranked)),
                started,
                union=len(ids),
                pre_cap_size=len(ranked),
                text_resolution_seconds=text_resolution_seconds,
            )
        if sparse is None or dense is None:
            raise ValueError("this pool mode requires sparse and dense rankings")
        _validate_pair(sparse, dense, query, configuration)
        smap, dmap = _component_maps(sparse, dense, configuration.level)
        union_size = len(set(smap) | set(dmap))
        if configuration.mode == "round_robin_union":
            ordered_ids = _round_robin(sparse, dense, smap, dmap)
            fused_map: dict[str, FusedCandidate] = {}
        else:
            fusion = _fusion_for(configuration)
            all_fused = fuse_rankings(
                sparse, dense, fusion, final_depth=union_size or 1
            )
            fused_map = {item.identity: item for item in all_fused}
            ordered_ids = [item.identity for item in all_fused]
        selected_ids = ordered_ids[: configuration.candidate_cap]
        rows = _pool_rows(
            query,
            configuration,
            [
                fused_map[item]
                if item in fused_map
                else _merged(
                    smap.get(item), dmap.get(item), configuration.level, sparse, dense
                )
                for item in selected_ids
            ],
            text_resolver,
        )
        return _success(
            query,
            configuration,
            rows,
            (len(smap), len(dmap)),
            started,
            union=union_size,
            text_resolution_seconds=text_resolution_seconds,
        )
    except (ValueError, KeyError, TypeError) as exc:
        message = str(exc)
        lowered = message.casefold()
        category = (
            "conflicting_canonical_revision"
            if "revision" in lowered
            else "conflicting_passage_provenance"
            if "provenance" in lowered or "passage identity" in lowered
            else "missing_canonical_content"
            if "missing" in lowered
            or "ambiguous" in lowered
            or "resolver is required" in lowered
            else "incompatible_components"
            if "differ" in lowered
            or "incompatible" in lowered
            or "collection" in lowered
            else "invalid_candidate_pool"
        )
        return CandidatePoolResult(
            status="failed",
            query=query or "invalid-query",
            configuration=configuration,
            configuration_identity=configuration.configuration_identity,
            diagnostics=CandidatePoolDiagnostics(
                sparse_component_size=len(sparse.candidates) if sparse else 0,
                dense_component_size=len(dense.candidates) if dense else 0,
                full_union_size=0,
                pre_cap_size=0,
                excluded_before_cap=0,
                shared_count=0,
                sparse_exclusive_count=0,
                dense_exclusive_count=0,
                selected_count=0,
                excluded_by_cap=0,
            ),
            construction_seconds=perf_counter() - started,
            text_resolution_seconds=text_resolution_seconds,
            failure_category=category,
            failure_message=message,
        )


def _fusion_for(configuration: CandidatePoolConfiguration) -> HybridFusionConfiguration:
    if configuration.mode == "weighted_rrf":
        if configuration.fusion is None:
            raise ValueError("weighted_rrf requires explicit fusion configuration")
        fusion = configuration.fusion
    elif configuration.mode in {"standard_rrf", "rrf_ordered_union"}:
        fusion = configuration.fusion or HybridFusionConfiguration(
            rank_constant=60,
            sparse_weight=1,
            dense_weight=1,
            sparse_depth=configuration.sparse_depth,
            dense_depth=configuration.dense_depth,
            level=configuration.level,
        )
        if (
            fusion.sparse_weight != 1
            or fusion.dense_weight != 1
            or fusion.rank_constant != 60
        ):
            raise ValueError("standard RRF requires rank constant 60 and equal weights")
    else:
        raise ValueError("fusion ordering is unsupported for this mode")
    if (fusion.sparse_depth, fusion.dense_depth, fusion.level) != (
        configuration.sparse_depth,
        configuration.dense_depth,
        configuration.level,
    ):
        raise ValueError("fusion settings differ from pool component depths or level")
    return fusion


def _validate_single(ranking, query, configuration):
    if ranking.query_identity and ranking.query_identity != _identity("hrc", query):
        raise ValueError("component query identity differs")
    depth = (
        configuration.sparse_depth
        if ranking.component == "sparse"
        else configuration.dense_depth
    )
    if ranking.requested_depth != depth or len(ranking.candidates) > depth:
        raise ValueError("component depth differs from pool configuration")
    seen, output = set(), []
    previous_score = None
    for expected_rank, item in enumerate(ranking.candidates, 1):
        if (
            item.rank != expected_rank
            or item.identity in seen
            or not math.isfinite(item.score)
        ):
            raise ValueError("component ranks, identities, or scores are invalid")
        seen.add(item.identity)
        expected_direction = (
            "lower_is_better" if ranking.component == "sparse" else "higher_is_better"
        )
        if item.score_direction != expected_direction:
            raise ValueError("component score direction is incompatible")
        if previous_score is not None and (
            (ranking.component == "sparse" and previous_score > item.score)
            or (ranking.component == "dense" and previous_score < item.score)
        ):
            raise ValueError("component candidates are not in retrieval rank order")
        previous_score = item.score
        output.append(item)
    return output


def _validate_pair(sparse, dense, query, configuration):
    if sparse.component != "sparse" or dense.component != "dense":
        raise ValueError("expected one sparse and one dense ranking")
    for item in (sparse, dense):
        _validate_single(item, query, configuration)
    _validate_revision_selection(sparse, dense)
    # Calling existing RRF validation checks rank order, revision compatibility,
    # representation compatibility, duplicate identities and score directions.
    if configuration.mode != "round_robin_union":
        fuse_rankings(sparse, dense, _fusion_for(configuration), final_depth=1)
    else:
        if sparse.collection_id != dense.collection_id:
            raise ValueError("component collection identities differ")
        if (
            sparse.query_identity
            and dense.query_identity
            and sparse.query_identity != dense.query_identity
        ):
            raise ValueError("component query identities differ")
        if (
            sparse.canonical_state_identity
            and dense.canonical_state_identity
            and sparse.canonical_state_identity != dense.canonical_state_identity
        ):
            raise ValueError("component canonical state identities differ")
        if (
            configuration.level == "passage"
            and sparse.representation_identity != dense.representation_identity
        ):
            raise ValueError("passage components have incompatible representations")
        smap, dmap = _component_maps(sparse, dense, configuration.level)
        for identity in smap.keys() & dmap.keys():
            if (smap[identity].canonical_document_id, smap[identity].revision_id) != (
                dmap[identity].canonical_document_id,
                dmap[identity].revision_id,
            ):
                raise ValueError("components observed incompatible canonical revisions")
            if (
                configuration.level == "passage"
                and smap[identity].chunk.chunk != dmap[identity].chunk.chunk
            ):
                raise ValueError(
                    "shared passage identity has conflicting canonical provenance"
                )


def _validate_revision_selection(sparse, dense):
    revisions = {}
    for ranking in (sparse, dense):
        component_revisions = {}
        for item in ranking.candidates:
            component_revision = component_revisions.setdefault(
                item.canonical_document_id, item.revision_id
            )
            if component_revision != item.revision_id:
                raise ValueError("component contains conflicting selected revisions")
            previous = revisions.setdefault(
                item.canonical_document_id, item.revision_id
            )
            if previous != item.revision_id:
                raise ValueError("components observed incompatible canonical revisions")


def _component_maps(sparse, dense, level):
    maps = []
    for ranking in (sparse, dense):
        out = {item.identity: item for item in ranking.candidates}
        for item in ranking.candidates:
            if level == "passage":
                if item.chunk is None or item.identity != item.chunk.chunk.chunk_id:
                    raise ValueError(
                        "passage candidate lacks exact canonical chunk provenance"
                    )
                if (
                    item.chunk.chunk.chunking_config_id
                    != ranking.representation_identity
                ):
                    raise ValueError("passage representation identity differs")
            elif item.identity != item.canonical_document_id:
                raise ValueError(
                    "document identity must be canonical logical document ID"
                )
        maps.append(out)
    return maps[0], maps[1]


def _round_robin(sparse, dense, smap, dmap):
    ordered, seen = [], set()
    sitems, ditems = sparse.candidates, dense.candidates
    for index in range(max(len(sitems), len(ditems))):
        for items in (sitems, ditems):
            if index < len(items) and items[index].identity not in seen:
                seen.add(items[index].identity)
                ordered.append(items[index].identity)
    return ordered


def _single_fused(ranking, item):
    return FusedCandidate(
        rank=item.rank,
        level="document" if item.identity == item.canonical_document_id else "passage",
        identity=item.identity,
        canonical_document_id=item.canonical_document_id,
        revision_id=item.revision_id,
        section_id=item.chunk.chunk.section_id if item.chunk else None,
        start_offset=item.chunk.chunk.start_offset if item.chunk else None,
        end_offset=item.chunk.chunk.end_offset if item.chunk else None,
        text_sha256=item.chunk.chunk.text_sha256 if item.chunk else None,
        fused_score=0,
        sparse=_provenance(item, "sparse", ranking)
        if ranking.component == "sparse"
        else None,
        dense=_provenance(item, "dense", ranking)
        if ranking.component == "dense"
        else None,
    )


def _merged(s, d, level, sparse_ranking, dense_ranking):
    base = s or d
    assert base is not None
    return FusedCandidate(
        rank=1,
        level=level,
        identity=base.identity,
        canonical_document_id=base.canonical_document_id,
        revision_id=base.revision_id,
        section_id=base.chunk.chunk.section_id if base.chunk else None,
        start_offset=base.chunk.chunk.start_offset if base.chunk else None,
        end_offset=base.chunk.chunk.end_offset if base.chunk else None,
        text_sha256=base.chunk.chunk.text_sha256 if base.chunk else None,
        fused_score=0.0,
        sparse=_provenance(s, "sparse", sparse_ranking) if s else None,
        dense=_provenance(d, "dense", dense_ranking) if d else None,
    )


def _provenance(item, component, ranking):
    if item is None:
        return None
    return FusionComponentProvenance(
        component=component,
        rank=item.rank,
        original_score=item.score,
        score_direction=item.score_direction,
        index_identity=ranking.index_identity,
        retrieval_configuration_id=ranking.retrieval_configuration_id,
        query_policy_identity=ranking.query_policy_identity,
        embedding_space_identity=ranking.embedding_space_identity,
        weight=1,
        rank_constant=60,
        contribution=0,
        winning_passage=item.chunk,
    )


def _pool_rows(query, configuration, ranked, text_resolver):
    output = []
    for rank, item in enumerate(ranked, 1):
        level = item.level
        sparse = item.sparse
        dense = item.dense
        winner = (sparse or dense).winning_passage
        if text_resolver is not None:
            text, representation = text_resolver(
                level,
                item.identity,
                item.canonical_document_id,
                item.revision_id,
                winner,
            )
        elif level == "passage" and winner is not None:
            text, representation = (
                winner.chunk.text,
                configuration.text_representation_strategy,
            )
        elif winner is not None and winner.chunk.section_id == "whole_document":
            if (
                sparse is not None
                and dense is not None
                and sparse.winning_passage is not None
                and dense.winning_passage is not None
                and sparse.winning_passage.chunk.chunk_id
                != dense.winning_passage.chunk.chunk_id
            ):
                raise ValueError(
                    "document components have different winning passages; canonical whole-document resolver is required"
                )
            text, representation = (
                winner.chunk.text,
                configuration.text_representation_strategy,
            )
        else:
            raise ValueError(
                "canonical scoring text resolver is required for this candidate"
            )
        if level == "passage" and winner is not None:
            chunk = winner.chunk
            if (
                item.identity,
                item.canonical_document_id,
                item.revision_id,
                item.section_id,
                item.start_offset,
                item.end_offset,
                item.text_sha256,
            ) != (
                chunk.chunk_id,
                chunk.document_id,
                chunk.revision_id,
                chunk.section_id,
                chunk.start_offset,
                chunk.end_offset,
                chunk.text_sha256,
            ):
                raise ValueError(
                    "passage canonical provenance conflicts with resolved text"
                )
        ref = CanonicalCandidateReference(
            document_id=item.canonical_document_id,
            revision_id=item.revision_id,
            chunk_id=item.identity if level == "passage" else None,
            section_id=item.section_id,
            start_offset=item.start_offset,
            end_offset=item.end_offset,
        )
        candidate = RerankingCandidate(
            candidate_id=item.identity,
            text=text,
            text_sha256=item.text_sha256 if level == "passage" else None,
            original_rank=rank,
            ranking_level=level,
            canonical_provenance=ref,
            text_representation_id=representation,
        )
        output.append(
            PoolCandidate(
                identity=item.identity,
                level=level,
                canonical_document_id=item.canonical_document_id,
                revision_id=item.revision_id,
                section_id=item.section_id,
                start_offset=item.start_offset,
                end_offset=item.end_offset,
                text_representation_id=representation,
                candidate=candidate,
                sparse=_candidate_provenance(sparse) if sparse else None,
                dense=_candidate_provenance(dense) if dense else None,
                fused_score=item.fused_score,
                pool_rank=rank,
            )
        )
    return output


def _candidate_provenance(item):
    return CandidateComponentProvenance(
        component=item.component,
        original_rank=item.rank,
        original_score=item.original_score,
        score_direction=item.score_direction,
        index_identity=item.index_identity,
        retrieval_configuration_id=item.retrieval_configuration_id,
        query_policy_identity=item.query_policy_identity,
        embedding_space_identity=item.embedding_space_identity,
        winning_passage=item.winning_passage,
    )


def _from_hybrid(query, configuration, result, resolver):
    if result.request.query != query:
        raise ValueError("hybrid query identity differs")
    if result.request.fusion.level != configuration.level:
        raise ValueError("hybrid ranking level differs")
    if (result.sparse_requested_depth, result.dense_requested_depth) != (
        configuration.sparse_depth,
        configuration.dense_depth,
    ):
        raise ValueError("hybrid component depths differ from pool configuration")
    if result.fusion_configuration_identity != result.request.fusion.configuration_id:
        raise ValueError("hybrid fusion identity is inconsistent")
    if (
        configuration.candidate_cap is not None
        and len(result.ranked) > configuration.candidate_cap
    ):
        ranked = result.ranked[: configuration.candidate_cap]
    else:
        ranked = result.ranked
    rows = _pool_rows(query, configuration, ranked, resolver)
    return (
        rows,
        (result.sparse_returned_count, result.dense_returned_count),
        result.candidate_union_count,
        len(result.ranked),
    )


def _success(
    query,
    configuration,
    rows,
    component_sizes,
    started,
    *,
    union=None,
    pre_cap_size=None,
    text_resolution_seconds=0.0,
):
    sparse_n, dense_n = component_sizes
    if union is None:
        union = sparse_n + dense_n
    if pre_cap_size is None:
        pre_cap_size = union
    shared = max(0, sparse_n + dense_n - union)
    selected = len(rows)
    return CandidatePoolResult(
        status="succeeded",
        query=query,
        configuration=configuration,
        configuration_identity=configuration.configuration_identity,
        candidates=tuple(rows),
        diagnostics=CandidatePoolDiagnostics(
            sparse_component_size=sparse_n,
            dense_component_size=dense_n,
            full_union_size=union,
            pre_cap_size=pre_cap_size,
            excluded_before_cap=max(0, union - pre_cap_size),
            shared_count=shared,
            sparse_exclusive_count=max(0, sparse_n - shared),
            dense_exclusive_count=max(0, dense_n - shared),
            selected_count=selected,
            excluded_by_cap=max(0, pre_cap_size - selected),
        ),
        construction_seconds=perf_counter() - started,
        text_resolution_seconds=text_resolution_seconds,
    )
