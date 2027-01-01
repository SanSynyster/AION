"""Injectable corpus retrieval and exact selected-passage evidence adapters."""

from __future__ import annotations

import hashlib
import json
from hashlib import sha256
from time import perf_counter
from typing import Protocol

from pydantic import ValidationError

from aion.evidence import (
    EvidenceRecord,
    PassageReference,
    content_sha256,
    evidence_identifier,
    make_evidence_record,
    source_identifier_from_reference,
)
from aion.evidence_ledger import EvidenceLedger, EvidenceReferenceError
from aion.plan_executor import (
    ActionExecutionContext,
    ActionOutcome,
    ContextCandidateProvenance,
    ContextSelectionDecisionObservation,
    CorpusRetrievalCandidatesOutput,
    ExpectedActionFailure,
    RegisteredRetrievalEvidence,
    RegisteredRetrievalEvidenceOutput,
    RetrievalActionResourceObservations,
    SelectedCanonicalContextSpan,
    StepResourceMeasurements,
)
from aion.research_plans import CorpusRetrievalInputs, ResolvedRetrievalEvidenceInputs
from aion.retrieval.corpus import CorpusChunk
from aion.retrieval.dense import DenseIndexError
from aion.retrieval.documents import ContentSection, InspectedSource
from aion.retrieval.hybrid import (
    FusionCandidateInput,
    FusionComponentRanking,
    HybridRetrievalFailure,
    HybridRetrievalRequest,
    HybridRetrievalResult,
    HybridRetriever,
)
from aion.retrieval.reranking.candidate_pool import (
    CandidatePoolConfiguration,
    build_candidate_pool,
    sqlite_canonical_text_resolver,
)
from aion.retrieval.reranking.engine import (
    RerankerProvider,
    rerank_candidate_pool,
)
from aion.retrieval.results import RetrievalRequest, RetrievalResult
from aion.retrieval.storage import CorpusNotFoundError, LexicalIndexError


class CorpusRetriever(Protocol):
    """Small retrieval capability injected into research action handlers."""

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult: ...


class DenseCorpusRetriever(Protocol):
    def retrieve(
        self, request: RetrievalRequest, *, document_top_k: int | None = None
    ) -> RetrievalResult: ...


class CanonicalCorpusResolver(Protocol):
    def get_chunk(self, chunk_id: str) -> CorpusChunk: ...

    def get_revision(self, revision_id: str): ...

    def get_metadata_snapshot(self, metadata_snapshot_id: str): ...


def _pool_configuration(
    inputs: CorpusRetrievalInputs, result
) -> CandidatePoolConfiguration:
    """Resolve one deterministic pool from the actual retrieval component depths."""
    if inputs.candidate_pool is not None:
        return inputs.candidate_pool
    if isinstance(result, HybridRetrievalResult):
        sparse_depth = result.request.fusion.sparse_depth
        dense_depth = result.request.fusion.dense_depth
        return CandidatePoolConfiguration(
            mode="hybrid_ranked",
            level=inputs.retrieval_level,
            sparse_depth=sparse_depth,
            dense_depth=dense_depth,
            candidate_cap=inputs.limit,
            union_ordering_policy="component_rank_v1",
            fusion=result.request.fusion,
            tie_break_policy="rrf_score_then_canonical_provenance_v1",
            text_representation_strategy="canonical_retrieval_text_v1",
        )
    depth = result.request.document_top_k or result.request.top_k
    mode = "dense_only" if inputs.retrieval_mode == "dense" else "sparse_only"
    return CandidatePoolConfiguration(
        mode=mode,
        level=inputs.retrieval_level,
        sparse_depth=depth,
        dense_depth=depth,
        candidate_cap=inputs.limit,
        union_ordering_policy="component_rank_v1",
        fusion=None,
        tie_break_policy="component_order_then_canonical_identity_v1",
        text_representation_strategy="canonical_retrieval_text_v1",
    )


def _single_component_ranking(
    result: RetrievalResult, component: str
) -> FusionComponentRanking:
    level = "document" if result.request.document_top_k is not None else "passage"
    hits = result.document_hits if level == "document" else result.hits
    candidates = tuple(
        FusionCandidateInput(
            identity=(
                item.canonical_document_id
                if level == "document"
                else item.chunk.chunk_id
            ),
            canonical_document_id=(
                item.canonical_document_id
                if level == "document"
                else item.chunk.document_id
            ),
            revision_id=(
                item.best_chunk.chunk.revision_id
                if level == "document"
                else item.chunk.revision_id
            ),
            rank=item.rank,
            score=item.score,
            score_direction="lower_is_better"
            if component == "sparse"
            else "higher_is_better",
            chunk=item.best_chunk if level == "document" else item,
        )
        for item in hits
    )
    return FusionComponentRanking(
        component=component,
        collection_id=result.request.collection_id,
        representation_identity=result.chunking_configuration_id or "whole_document",
        retrieval_configuration_id=result.retrieval_configuration_id
        or result.request.configuration_id,
        index_identity=result.index_identity,
        query_policy_identity=result.query_policy_identity,
        embedding_space_identity=result.embedding_space_identity,
        requested_depth=result.request.document_top_k or result.request.top_k,
        candidates=candidates,
    )


def _canonical_state_identity(
    resolver, collection_id: str, representation: str, index: str
) -> str:
    """Bind an action result to the exact selected collection state."""
    connection = getattr(resolver, "connection", None)
    if connection is None:
        return (
            "state:"
            + hashlib.sha256(
                json.dumps(
                    (collection_id, representation, index), separators=(",", ":")
                ).encode()
            ).hexdigest()
        )
    rows = connection.execute(
        "SELECT cm.document_id, cm.revision_id, d.current_metadata_snapshot_id "
        "FROM collection_membership cm JOIN documents d ON d.document_id=cm.document_id "
        "WHERE cm.collection_id=? ORDER BY cm.document_id",
        (collection_id,),
    ).fetchall()
    payload = (collection_id, tuple(tuple(row) for row in rows), representation, index)
    return (
        "state:"
        + hashlib.sha256(
            json.dumps(payload, separators=(",", ":")).encode()
        ).hexdigest()
    )


def _resolve_exact(
    resolver: CanonicalCorpusResolver,
    chunk_id: str,
    metadata_snapshot_id: str | None = None,
) -> tuple[CorpusChunk, InspectedSource, ContentSection]:
    try:
        chunk = resolver.get_chunk(chunk_id)
        revision = resolver.get_revision(chunk.revision_id)
    except (CorpusNotFoundError, KeyError) as error:
        raise ExpectedActionFailure("missing_historical_content", str(error)) from error
    except ValueError as error:
        raise ExpectedActionFailure(
            "provenance_mismatch", "canonical content failed identity verification"
        ) from error

    if (
        revision.revision_id != chunk.revision_id
        or revision.document_id != chunk.document_id
    ):
        raise ExpectedActionFailure(
            "provenance_mismatch", "chunk revision or document identity is inconsistent"
        )
    stored = next(
        (row for row in revision.sections if row.section_id == chunk.section_id), None
    )
    if stored is None:
        raise ExpectedActionFailure(
            "missing_historical_content", "chunk section is missing from its revision"
        )
    if (
        chunk.section_type != stored.section_type
        or chunk.heading != stored.heading
        or chunk.page_start != stored.page_start
        or chunk.page_end != stored.page_end
        or chunk.source_location_url != stored.source_location_url
    ):
        raise ExpectedActionFailure(
            "provenance_mismatch",
            "chunk section metadata differs from its canonical revision",
        )
    if stored.text[chunk.start_offset : chunk.end_offset] != chunk.text:
        raise ExpectedActionFailure(
            "provenance_mismatch",
            "chunk text does not equal its canonical section substring",
        )
    if (
        chunk.end_offset > len(stored.text)
        or chunk.start_offset < 0
        or chunk.end_offset <= chunk.start_offset
    ):
        raise ExpectedActionFailure(
            "provenance_mismatch", "chunk offsets are invalid for the canonical section"
        )
    if (
        stored.text_sha256 != chunk.section_sha256
        or chunk.text_sha256 != sha256(chunk.text.encode("utf-8")).hexdigest()
    ):
        raise ExpectedActionFailure(
            "provenance_mismatch", "stored passage fingerprint is inconsistent"
        )
    expected_chunk_id = CorpusChunk.identity(
        chunk.revision_id,
        chunk.section_id,
        chunk.start_offset,
        chunk.end_offset,
        chunk.chunking_config_id,
        chunk.text_sha256,
    )
    source = chunk.source
    if metadata_snapshot_id is not None:
        try:
            snapshot = resolver.get_metadata_snapshot(metadata_snapshot_id)
        except (AttributeError, CorpusNotFoundError, KeyError) as error:
            raise ExpectedActionFailure(
                "missing_historical_content", "captured metadata snapshot is missing"
            ) from error
        if snapshot.document_id != chunk.document_id:
            raise ExpectedActionFailure(
                "provenance_mismatch", "metadata snapshot belongs to another document"
            )
        source = snapshot.source
    if (
        expected_chunk_id != chunk.chunk_id
        or source.provider_scoped_identity != revision.source.provider_scoped_identity
    ):
        raise ExpectedActionFailure(
            "provenance_mismatch", "chunk identity or source provenance is inconsistent"
        )

    try:
        sections = tuple(
            ContentSection(
                section_id=row.section_id,
                section_type=row.section_type,
                text=row.text,
                heading=row.heading,
                page_start=row.page_start,
                page_end=row.page_end,
                source_location_url=row.source_location_url,
                truncated=row.truncated,
            )
            for row in revision.sections
        )
        types = {item.section_type for item in sections}
        has_document_text = bool(
            types
            & {
                "article_section",
                "document_text",
                "hotpotqa_candidate_sentence",
            }
        )
        if has_document_text:
            availability = "partial_document_content"
            complete = False
        elif "abstract" in types:
            availability = "abstract_available"
            complete = None
        elif "search_snippet" in types:
            availability = "search_excerpt_only"
            complete = None
        else:
            raise ExpectedActionFailure(
                "unsupported_content_availability",
                "description-only retained content has no truthful InspectedSource availability state",
            )
        inspected = InspectedSource(
            source=source,
            canonical_revision_id=revision.revision_id,
            retrieval_method="manual_entry",
            content_availability=availability,
            sections=sections,
            document_content_complete=complete,
            limitations=("Resolved from the canonical AION corpus revision.",),
        )
    except ValidationError as error:
        raise ExpectedActionFailure(
            "provenance_mismatch", "canonical sections violate source content contracts"
        ) from error
    section = next(item for item in sections if item.section_id == stored.section_id)
    return chunk, inspected, section


class CorpusRetrievalActionHandlers:
    """Build two handlers for the existing ``ResearchPlanExecutor``."""

    def __init__(
        self,
        *,
        retriever: CorpusRetriever,
        resolver: CanonicalCorpusResolver,
        ledger: EvidenceLedger,
        workspace=None,
        dense_retriever: DenseCorpusRetriever | None = None,
        hybrid_retriever: HybridRetriever | None = None,
        reranker_provider: RerankerProvider | None = None,
    ):
        self.retriever = retriever
        self.resolver = resolver
        self.ledger = ledger
        self.workspace = workspace
        self.dense_retriever = dense_retriever
        self.hybrid_retriever = hybrid_retriever
        self.reranker_provider = reranker_provider

    def _process_context(self, inputs, result):
        from aion.retrieval.context_expansion import (
            ContextChildReference,
            expand_ranked_children,
        )
        from aion.retrieval.context_selection import select_context

        processing_requested = inputs.context_expansion is not None
        if not processing_requested and not inputs.rerank_candidates:
            return None, None, (), None, 0, 0, 0
        if inputs.context_expansion is None or inputs.context_selection is None:
            raise ExpectedActionFailure(
                "context_configuration_incomplete",
                "context processing requires explicit expansion and selection configurations",
            )
        if inputs.rerank_candidates and self.reranker_provider is None:
            raise ExpectedActionFailure(
                "reranker_unavailable",
                "reranking was requested but no compatible reranker provider is configured",
            )
        pool_config = _pool_configuration(inputs, result)
        text_resolver = None
        if inputs.retrieval_level == "document":
            connection = getattr(self.resolver, "connection", None)
            if connection is not None:
                if isinstance(result, RetrievalResult):
                    whole_document_config = result.chunking_configuration_id
                else:
                    first = result.ranked[0] if result.ranked else None
                    winner = (
                        first.sparse.winning_passage
                        if first is not None and first.sparse is not None
                        else first.dense.winning_passage
                        if first is not None and first.dense is not None
                        else None
                    )
                    whole_document_config = (
                        winner.chunk.chunking_config_id if winner is not None else None
                    )
                if whole_document_config is not None:
                    text_resolver = sqlite_canonical_text_resolver(
                        connection,
                        whole_document_chunking_configuration_id=whole_document_config,
                        collection_id=inputs.collection_id,
                    )
        try:
            if isinstance(result, HybridRetrievalResult):
                pool = build_candidate_pool(
                    inputs.query,
                    pool_config,
                    hybrid_result=result,
                    text_resolver=text_resolver,
                )
            else:
                ranking = _single_component_ranking(
                    result, "dense" if inputs.retrieval_mode == "dense" else "sparse"
                )
                pool = build_candidate_pool(
                    inputs.query,
                    pool_config,
                    dense=ranking if ranking.component == "dense" else None,
                    sparse=ranking if ranking.component == "sparse" else None,
                    text_resolver=text_resolver,
                )
        except Exception as error:
            raise ExpectedActionFailure("invalid_candidate_pool", str(error)) from error
        if pool.status != "succeeded":
            raise ExpectedActionFailure(
                pool.failure_category or "candidate_pool_failed",
                pool.failure_message or "candidate pool construction failed",
            )
        reranking = None
        if inputs.rerank_candidates:
            assert self.reranker_provider is not None
            try:
                reranking = rerank_candidate_pool(
                    pool,
                    self.reranker_provider,
                    batch_size=inputs.reranking_batch_size,
                    final_depth=inputs.context_selection.candidate_depth,
                )
            except Exception as error:
                raise ExpectedActionFailure("reranking_failed", str(error)) from error
            if reranking.status != "succeeded":
                raise ExpectedActionFailure(
                    reranking.failure_category or "reranking_failed",
                    reranking.failure_message
                    or "reranker did not return a valid complete result",
                )
            ranked_candidates = tuple(
                (item.pool_candidate, item.original_pool_rank, item.final_rank, item)
                for item in reranking.ranked
            )
        else:
            ranked_candidates = tuple(
                (item, item.pool_rank, item.pool_rank, None)
                for item in pool.candidates[: inputs.context_selection.candidate_depth]
            )
        children = []
        for candidate, original_rank, ranking_rank, learned in ranked_candidates:
            component = candidate.sparse or candidate.dense
            if component is None or component.winning_passage is None:
                raise ExpectedActionFailure(
                    "missing_winning_passage",
                    "context expansion requires a canonical winning passage",
                )
            chunk = component.winning_passage.chunk
            provenance = {
                key: value.model_dump(mode="json")
                for key, value in (
                    ("sparse", candidate.sparse),
                    ("dense", candidate.dense),
                )
                if value is not None
            }
            children.append(
                ContextChildReference.from_chunk(
                    chunk,
                    original_rank=component.original_rank,
                    ranking_rank=ranking_rank,
                    reranker_rank=learned.final_rank if learned else None,
                    retrieval_configuration_id=component.retrieval_configuration_id,
                    retrieval_index_identity=component.index_identity,
                    retrieval_score=component.original_score,
                    reranker_model_identity=(
                        reranking.model_identity.model_id
                        if learned and reranking
                        else None
                    ),
                    reranker_configuration_identity=(
                        reranking.scoring_configuration_identity
                        if learned and reranking
                        else None
                    ),
                    reranker_score=learned.learned_score if learned else None,
                    reranker_score_semantics=learned.score_semantics
                    if learned
                    else None,
                    text_representation_id=candidate.text_representation_id,
                    component_provenance=provenance,
                )
            )
        try:
            expansion = expand_ranked_children(
                tuple(children), self.resolver, inputs.context_expansion
            )
        except Exception as error:
            raise ExpectedActionFailure(
                "context_expansion_failed", str(error)
            ) from error
        failed = [item for item in expansion.results if item.status != "succeeded"]
        if failed:
            raise ExpectedActionFailure(
                "context_expansion_failed",
                "; ".join(
                    item.failure_message or item.failure_code or "expansion failed"
                    for item in failed
                ),
            )
        try:
            selection = select_context(
                expansion.results, inputs.context_selection, self.resolver
            )
        except Exception as error:
            raise ExpectedActionFailure(
                "context_selection_failed", str(error)
            ) from error
        if selection.status != "succeeded":
            raise ExpectedActionFailure(
                selection.failure_code or "context_selection_failed",
                "canonical context selection failed",
            )
        requested_pairs = reranking.requested_candidate_count if reranking else None
        observed_pairs = reranking.newly_scored_pair_count if reranking else None
        return (
            reranking,
            selection,
            selection.assembled_spans,
            inputs.context_expansion.configuration_identity,
            requested_pairs,
            observed_pairs,
            len(children),
        )

    @property
    def handlers(self) -> dict[str, object]:
        return {
            "retrieve_corpus": self.retrieve,
            "register_retrieval_evidence": self.register_selected,
        }

    def retrieve(
        self, step, inputs: CorpusRetrievalInputs, context: ActionExecutionContext
    ) -> ActionOutcome:
        started = perf_counter()
        if inputs.profile == "adaptive":
            raise ExpectedActionFailure(
                "retrieval_profile_unavailable",
                "the adaptive profile remains deferred to AION-017E",
            )
        try:
            if inputs.retrieval_mode == "hybrid":
                if self.hybrid_retriever is None:
                    raise ExpectedActionFailure(
                        "hybrid_retriever_unavailable",
                        "hybrid retrieval was selected but no hybrid retriever is configured",
                    )
                assert inputs.hybrid_fusion is not None
                assert inputs.dense_configuration_id is not None
                result = self.hybrid_retriever.retrieve(
                    HybridRetrievalRequest(
                        query=inputs.query,
                        collection_id=inputs.collection_id,
                        sparse_configuration_id=inputs.retrieval_configuration_id,
                        sparse_expected_index_identity=inputs.expected_index_identity,
                        sparse_query_policy_id=inputs.query_policy_id,
                        dense_configuration_id=inputs.dense_configuration_id,
                        dense_expected_index_identity=inputs.dense_expected_index_identity,
                        fusion=inputs.hybrid_fusion,
                        fused_depth=inputs.limit,
                    )
                )
            elif inputs.retrieval_mode == "dense":
                if self.dense_retriever is None:
                    raise ExpectedActionFailure(
                        "dense_retriever_unavailable",
                        "dense retrieval was selected but no dense index manager is configured",
                    )
                request = RetrievalRequest(
                    query=inputs.query,
                    collection_id=inputs.collection_id,
                    top_k=inputs.limit if inputs.retrieval_level == "passage" else 1,
                    document_top_k=(
                        inputs.limit if inputs.retrieval_level == "document" else None
                    ),
                    configuration_id=inputs.dense_configuration_id,
                    expected_index_identity=inputs.dense_expected_index_identity,
                )
                result = self.dense_retriever.retrieve(
                    request,
                    document_top_k=(
                        inputs.limit if inputs.retrieval_level == "document" else None
                    ),
                )
            else:
                result = self.retriever.retrieve(
                    RetrievalRequest(
                        query=inputs.query,
                        collection_id=inputs.collection_id,
                        top_k=inputs.limit
                        if inputs.retrieval_level == "passage"
                        else 1,
                        document_top_k=(
                            inputs.limit
                            if inputs.retrieval_level == "document"
                            else None
                        ),
                        configuration_id=inputs.retrieval_configuration_id,
                        expected_index_identity=inputs.expected_index_identity,
                        query_policy_id=inputs.query_policy_id,
                    )
                )
        except CorpusNotFoundError as error:
            raise ExpectedActionFailure("missing_collection", str(error)) from error
        except LexicalIndexError as error:
            raise ExpectedActionFailure("index_unavailable", str(error)) from error
        except DenseIndexError as error:
            message = str(error)
            folded = message.casefold()
            category = (
                "stale_index"
                if "stale" in folded
                else "incompatible_embedding_space"
                if "embedding space" in folded or "provider is bound" in folded
                else "index_identity_mismatch"
                if "identity does not match" in folded
                else "index_unavailable"
            )
            raise ExpectedActionFailure(category, message) from error
        except HybridRetrievalFailure as error:
            raise ExpectedActionFailure(error.category, str(error)) from error
        except ExpectedActionFailure:
            raise
        except Exception as error:
            raise ExpectedActionFailure("retrieval_failed", str(error)) from error
        if isinstance(result, HybridRetrievalResult):
            if (
                result.request.query != inputs.query
                or result.request.collection_id != inputs.collection_id
                or result.request.sparse_configuration_id
                != inputs.retrieval_configuration_id
                or result.request.sparse_expected_index_identity
                != inputs.expected_index_identity
                or result.request.sparse_query_policy_id != inputs.query_policy_id
                or result.request.dense_configuration_id
                != inputs.dense_configuration_id
                or result.request.dense_expected_index_identity
                != inputs.dense_expected_index_identity
                or result.request.fusion != inputs.hybrid_fusion
                or result.request.fused_depth != inputs.limit
            ):
                raise ExpectedActionFailure(
                    "invalid_retriever_result",
                    "hybrid retriever returned a result for a different request",
                )
        elif (
            result.request.query != inputs.query
            or result.request.collection_id != inputs.collection_id
            or result.request.configuration_id
            != (
                inputs.dense_configuration_id
                if inputs.retrieval_mode == "dense"
                else inputs.retrieval_configuration_id
            )
            or (
                result.request.top_k
                != (inputs.limit if inputs.retrieval_level == "passage" else 1)
            )
            or (
                inputs.retrieval_mode == "sparse"
                and result.request.query_policy_id != inputs.query_policy_id
            )
            or result.request.document_top_k
            != (inputs.limit if inputs.retrieval_level == "document" else None)
        ):
            raise ExpectedActionFailure(
                "invalid_retriever_result",
                "retriever returned a result for a different request",
            )
        elif (
            inputs.expected_index_identity
            and result.index_identity != inputs.expected_index_identity
        ):
            raise ExpectedActionFailure(
                "index_identity_mismatch",
                "retrieval index identity differs from the requested identity",
            )
        (
            reranking,
            context_selection,
            selected_context_spans,
            expansion_configuration_identity,
            requested_reranking_pairs,
            observed_reranking_pairs,
            expansion_operations,
        ) = self._process_context(inputs, result)
        if isinstance(result, HybridRetrievalResult):
            returned = result.sparse_returned_count + result.dense_returned_count
            unique_count = result.candidate_union_count
            requested = result.sparse_requested_depth + result.dense_requested_depth
            backend_operations = 2
            query_embeddings = 1
            canonical_state_identity = result.canonical_state_identity
            index_identity = result.hybrid_retrieval_configuration_identity
        else:
            returned = (
                len(result.document_hits)
                if inputs.retrieval_level == "document"
                else len(result.hits)
            )
            unique_count = returned
            requested = inputs.limit
            backend_operations = 1
            query_embeddings = 1 if inputs.retrieval_mode == "dense" else 0
            representation_identity = (
                result.chunking_configuration_id or result.request.configuration_id
            )
            canonical_state_identity = _canonical_state_identity(
                self.resolver,
                inputs.collection_id,
                representation_identity,
                result.index_identity,
            )
            index_identity = result.index_identity
        effective_request = {
            "query": inputs.query,
            "collection_id": inputs.collection_id,
            "retrieval_mode": inputs.retrieval_mode,
            "retrieval_level": inputs.retrieval_level,
            "limit": inputs.limit,
            "profile": inputs.profile,
            "rerank_candidates": inputs.rerank_candidates,
            "reranking_batch_size": inputs.reranking_batch_size,
            "candidate_pool": (
                inputs.candidate_pool.model_dump(mode="json")
                if inputs.candidate_pool is not None
                else None
            ),
            "context_expansion": (
                inputs.context_expansion.model_dump(mode="json")
                if inputs.context_expansion is not None
                else None
            ),
            "context_selection": (
                inputs.context_selection.model_dump(mode="json")
                if inputs.context_selection is not None
                else None
            ),
        }
        if inputs.retrieval_mode in {"sparse", "hybrid"}:
            effective_request.update(
                {
                    "retrieval_configuration_id": inputs.retrieval_configuration_id,
                    "expected_index_identity": inputs.expected_index_identity,
                    "query_policy_id": inputs.query_policy_id,
                }
            )
        if inputs.retrieval_mode in {"dense", "hybrid"}:
            effective_request.update(
                {
                    "dense_configuration_id": inputs.dense_configuration_id,
                    "dense_expected_index_identity": inputs.dense_expected_index_identity,
                }
            )
        if inputs.retrieval_mode == "hybrid":
            effective_request["hybrid_fusion"] = inputs.hybrid_fusion.model_dump(
                mode="json"
            )
        effective_payload = {
            "request": effective_request,
            "index_identity": index_identity,
            "canonical_state_identity": canonical_state_identity,
        }
        if isinstance(result, HybridRetrievalResult):
            effective_payload["component_identities"] = {
                "sparse_index_identity": result.sparse_index_identity,
                "dense_index_identity": result.dense_index_identity,
                "fusion_configuration_identity": result.fusion_configuration_identity,
                "embedding_space_identity": result.dense_embedding_space_identity,
            }
        else:
            effective_payload["embedding_space_identity"] = (
                result.embedding_space_identity
            )
        effective_payload["postprocessing"] = {
            "candidate_pool_identity": _pool_configuration(
                inputs, result
            ).configuration_identity
            if inputs.context_expansion is not None or inputs.rerank_candidates
            else None,
            "reranker_model_identity": (
                reranking.model_identity.model_id if reranking else None
            ),
            "reranker_revision": (
                reranking.model_identity.revision if reranking else None
            ),
            "reranker_configuration_identity": (
                reranking.scoring_configuration_identity if reranking else None
            ),
            "context_expansion_configuration_identity": expansion_configuration_identity,
            "context_selection_configuration_identity": (
                context_selection.configuration_identity
                if context_selection is not None
                else None
            ),
        }
        effective_identity = (
            "rcfg:"
            + hashlib.sha256(
                json.dumps(
                    effective_payload, sort_keys=True, separators=(",", ":")
                ).encode()
            ).hexdigest()
        )
        effective_profile = inputs.profile or (
            "lexical" if inputs.retrieval_mode == "sparse" else inputs.retrieval_mode
        )
        resource_observations = RetrievalActionResourceObservations(
            retrieval_streams=1,
            backend_retrieval_operations=backend_operations,
            query_embedding_operations=query_embeddings,
            requested_candidate_occurrences=requested,
            returned_candidate_occurrences=returned,
            unique_canonical_candidates=unique_count,
            fused_requested_depth=(
                inputs.limit if inputs.retrieval_mode == "hybrid" else None
            ),
            elapsed_seconds=perf_counter() - started,
            requested_reranking_pairs=requested_reranking_pairs,
            observed_reranking_pairs=observed_reranking_pairs,
            reranker_invocations=(
                int(reranking.provider_result is not None)
                if reranking is not None
                else None
            ),
            context_expansion_operations=expansion_operations or None,
            assembled_canonical_characters=(
                context_selection.canonical_content_characters
                if context_selection is not None
                else None
            ),
            unique_canonical_characters=(
                context_selection.canonical_content_characters
                if context_selection is not None
                else None
            ),
            serialized_context_characters=(
                context_selection.serialized_characters
                if context_selection is not None
                else None
            ),
        )
        return ActionOutcome(
            output=CorpusRetrievalCandidatesOutput(
                output_type="corpus_retrieval_candidates",
                result=result,
                requested_profile=inputs.profile,
                effective_profile=effective_profile,
                effective_configuration_identity=effective_identity,
                effective_configuration=effective_payload,
                retrieval_level=inputs.retrieval_level,
                canonical_state_identity=canonical_state_identity,
                resources=resource_observations,
                reranking=reranking,
                context_selection_configuration_identity=(
                    context_selection.configuration_identity
                    if context_selection is not None
                    else None
                ),
                selected_context_spans=tuple(
                    SelectedCanonicalContextSpan(
                        canonical_evidence_id=item.canonical_evidence_id,
                        span_identity=item.span.span_id,
                        source_id=item.span.source_id,
                        document_id=item.span.document_id,
                        revision_id=item.span.revision_id,
                        section_id=item.span.section_id,
                        start_offset=item.span.start_offset,
                        end_offset=item.span.end_offset,
                        text=item.text,
                        text_sha256=item.span_fingerprint,
                        metadata_snapshot_id=self.resolver.get_chunk(
                            item.child_ids[0]
                        ).metadata_snapshot_id,
                        child_ids=item.child_ids,
                        source_span_ids=item.source_span_ids,
                        source_ranks=item.source_ranks,
                        candidate_provenance=tuple(
                            ContextCandidateProvenance(
                                child_id=selected.child.chunk_id,
                                original_rank=selected.child.original_rank,
                                ranking_rank=selected.child.ranking_rank,
                                retrieval_configuration_id=selected.child.retrieval_configuration_id,
                                retrieval_index_identity=selected.child.retrieval_index_identity,
                                retrieval_score=selected.child.retrieval_score,
                                reranker_rank=selected.child.reranker_rank,
                                reranker_score=selected.child.reranker_score,
                                reranker_score_semantics=selected.child.reranker_score_semantics,
                                reranker_configuration_identity=selected.child.reranker_configuration_identity,
                                reranker_model_identity=selected.child.reranker_model_identity,
                                component_provenance=selected.child.component_provenance,
                            )
                            for selected in (
                                context_selection.selected_candidates
                                if context_selection is not None
                                else ()
                            )
                            if selected.child.chunk_id in item.child_ids
                        ),
                    )
                    for item in selected_context_spans
                    if item.canonical_evidence_id is not None
                ),
                context_selection_decisions=(
                    tuple(
                        ContextSelectionDecisionObservation(
                            candidate_span_id=item.candidate_span_id,
                            child_id=item.child_id,
                            input_rank=item.input_rank,
                            status=item.status,
                            reason=item.reason,
                            resulting_cost=item.resulting_cost,
                            adapted_span_id=item.adapted_span_id,
                        )
                        for item in context_selection.decisions
                    )
                    if context_selection is not None
                    else ()
                ),
                context_expansion_configuration_identity=expansion_configuration_identity,
            ),
            resources=StepResourceMeasurements(
                tool_requests=1,
                http_requests=0,
                elapsed_ms=(perf_counter() - started) * 1000,
            ),
        )

    def register_selected(
        self,
        step,
        inputs: ResolvedRetrievalEvidenceInputs,
        context: ActionExecutionContext,
    ) -> ActionOutcome:
        ids = tuple(inputs.candidate_ids)
        references = context.resolved_references
        if len(ids) != len(references) or any(
            item.output_type
            not in {"corpus_retrieval_candidates", "adaptive_retrieval_result"}
            or item.selected_output_id != candidate_id
            or not item.collection_id
            or not item.retrieval_configuration_id
            or (
                item.output_type == "corpus_retrieval_candidates"
                and not (
                    item.index_identity or item.hybrid_retrieval_configuration_identity
                )
            )
            for candidate_id, item in zip(ids, references, strict=True)
        ):
            raise ExpectedActionFailure(
                "invalid_selection",
                "selection does not match an explicit returned retrieval candidate or context",
            )
        if len(set(ids)) != len(ids):
            raise ExpectedActionFailure(
                "invalid_selection", "duplicate retrieval candidate selection"
            )

        pending = []
        outputs = []
        for candidate_id, reference in zip(ids, references, strict=True):
            selected_span = reference.selected_context_span
            if selected_span is None:
                chunk, inspected, section = _resolve_exact(
                    self.resolver, candidate_id, reference.metadata_snapshot_id
                )
                start_offset, end_offset = chunk.start_offset, chunk.end_offset
                context_provenance = None
            else:
                from aion.evaluation.reference_spans import CanonicalReferenceSpan

                if (
                    selected_span.canonical_evidence_id != candidate_id
                    or not selected_span.child_ids
                ):
                    raise ExpectedActionFailure(
                        "invalid_selection",
                        "selected context reference identity is inconsistent",
                    )
                try:
                    child, inspected, _ = _resolve_exact(
                        self.resolver,
                        selected_span.child_ids[0],
                        reference.metadata_snapshot_id,
                    )
                    revision = self.resolver.get_revision(selected_span.revision_id)
                    stored_section = next(
                        row
                        for row in revision.sections
                        if row.section_id == selected_span.section_id
                    )
                    # The revision has already passed the canonical-store
                    # contract. Preserve its exact stored text here: ordinary
                    # ContentSection validation trims edge whitespace, while
                    # selected canonical offsets must remain byte-for-byte
                    # aligned with the stored revision.
                    section = ContentSection.model_construct(
                        section_id=stored_section.section_id,
                        section_type=stored_section.section_type,
                        text=stored_section.text,
                        heading=stored_section.heading,
                        page_start=stored_section.page_start,
                        page_end=stored_section.page_end,
                        source_location_url=stored_section.source_location_url,
                        truncated=stored_section.truncated,
                    )
                except (KeyError, StopIteration, CorpusNotFoundError) as error:
                    raise ExpectedActionFailure(
                        "missing_historical_content",
                        "selected canonical context span is unavailable",
                    ) from error
                span = selected_span
                start_offset, end_offset = span.start_offset, span.end_offset
                canonical_text = section.text[start_offset:end_offset]
                try:
                    authenticated_span = CanonicalReferenceSpan.from_revision(
                        revision, span.section_id, start_offset, end_offset
                    )
                except ValueError as error:
                    raise ExpectedActionFailure(
                        "provenance_mismatch", str(error)
                    ) from error
                provenance_errors = []
                if revision.document_id != span.document_id:
                    provenance_errors.append("revision_document")
                if child.document_id != span.document_id:
                    provenance_errors.append("child_document")
                if child.revision_id != span.revision_id:
                    provenance_errors.append("child_revision")
                if authenticated_span.source_id != span.source_id:
                    provenance_errors.append("source_identity")
                if not 0 <= start_offset < end_offset <= len(section.text):
                    provenance_errors.append("canonical_range")
                if (
                    canonical_text != selected_span.text
                    and canonical_text.strip() != selected_span.text
                ):
                    provenance_errors.append("canonical_text")
                if authenticated_span.span_id != span.span_identity:
                    provenance_errors.append("span_identity")
                if authenticated_span.text_sha256 != selected_span.text_sha256:
                    provenance_errors.append("selected_text_hash")
                if provenance_errors:
                    raise ExpectedActionFailure(
                        "provenance_mismatch",
                        "selected context does not match exact canonical source text: "
                        + ",".join(provenance_errors),
                    )
                chunk = child
                context_provenance = selected_span
            try:
                if context_provenance is None:
                    record = make_evidence_record(
                        inspected,
                        section,
                        start_offset,
                        end_offset,
                        acquisition_method="application_section",
                        presented_to_model=False,
                        limitations=(
                            "Selected from corpus retrieval; relevance is not claim support.",
                        ),
                        source_metadata_snapshot_id=reference.metadata_snapshot_id,
                    )
                else:
                    passage_text = section.text[start_offset:end_offset]
                    passage = PassageReference(
                        source_id=source_identifier_from_reference(inspected.source),
                        section_id=section.section_id,
                        section_type=section.section_type,
                        content_version_id=f"canonical-revision:{revision.revision_id}",
                        content_version_kind="canonical_revision",
                        source_location_url=section.source_location_url,
                        page_number=(
                            section.page_start
                            if section.page_start is not None
                            and section.page_start == section.page_end
                            else None
                        ),
                        start_offset=start_offset,
                        end_offset=end_offset,
                        section_sha256=content_sha256(section.text),
                        passage_sha256=content_sha256(passage_text),
                    )
                    record = EvidenceRecord(
                        evidence_id=evidence_identifier(passage),
                        passage=passage,
                        text=passage_text,
                        acquisition_method="application_section",
                        presented_to_model=False,
                        section_was_truncated=section.truncated,
                        continuation_available=end_offset < len(section.text),
                        limitations=(
                            "Selected from corpus retrieval; relevance is not claim support.",
                            "Canonical context was expanded and budget-selected from retrieved child passages.",
                        ),
                        source_metadata_snapshot_id=reference.metadata_snapshot_id,
                        source_metadata=inspected.source,
                    )
                # Register one atomic batch only after every selected passage resolves.
                pending.append((record, inspected, section, None))
                outputs.append(
                    (
                        candidate_id,
                        chunk,
                        inspected,
                        record,
                        reference,
                        context_provenance,
                    )
                )
            except (ValidationError, ValueError, EvidenceReferenceError) as error:
                raise ExpectedActionFailure(
                    "provenance_mismatch", str(error)
                ) from error

        try:
            evidence_ids = self.ledger.register_evidence_batch(tuple(pending))
        except (ValidationError, ValueError, EvidenceReferenceError) as error:
            raise ExpectedActionFailure(
                "evidence_registration_failed", str(error)
            ) from error
        if self.workspace is not None:
            for (
                _candidate_id,
                _chunk,
                inspected,
                record,
                reference,
                _context,
            ) in outputs:
                self.workspace.register_canonical_source(
                    inspected,
                    provenance={
                        "type": "authenticated_corpus_evidence",
                        "evidence_id": record.evidence_id,
                        "collection_id": reference.collection_id,
                        "retrieval_configuration_id": reference.retrieval_configuration_id,
                    },
                )
        acquisitions = tuple(
            RegisteredRetrievalEvidence(
                candidate_id=candidate_id,
                evidence_id=record.evidence_id,
                document_id=(
                    provenance.document_id if provenance else chunk.document_id
                ),
                revision_id=(
                    provenance.revision_id if provenance else chunk.revision_id
                ),
                section_id=(provenance.section_id if provenance else chunk.section_id),
                start_offset=(
                    provenance.start_offset if provenance else chunk.start_offset
                ),
                end_offset=(provenance.end_offset if provenance else chunk.end_offset),
                source_id=record.passage.source_id,
                retrieval_level=reference.retrieval_level,
                candidate_kind=reference.candidate_kind,
                hybrid_retrieval_configuration_identity=reference.hybrid_retrieval_configuration_identity,
                fusion_configuration_identity=reference.fusion_configuration_identity,
                sparse_index_identity=reference.sparse_index_identity,
                dense_index_identity=reference.dense_index_identity,
                hybrid_fused_candidate_identity=reference.hybrid_fused_candidate_identity,
                hybrid_fused_rank=reference.hybrid_fused_rank,
                hybrid_fused_score=reference.hybrid_fused_score,
                hybrid_selected_component=reference.hybrid_selected_component,
                hybrid_sparse_rank=reference.hybrid_sparse_rank,
                hybrid_sparse_score=reference.hybrid_sparse_score,
                hybrid_sparse_contribution=reference.hybrid_sparse_contribution,
                hybrid_dense_rank=reference.hybrid_dense_rank,
                hybrid_dense_score=reference.hybrid_dense_score,
                hybrid_dense_contribution=reference.hybrid_dense_contribution,
                context_span_identity=provenance.span_identity if provenance else None,
                context_selection_configuration_identity=(
                    reference.context_selection_configuration_identity
                ),
                context_child_ids=provenance.child_ids if provenance else (),
                context_source_span_ids=provenance.source_span_ids
                if provenance
                else (),
                reranker_configuration_identity=reference.reranker_configuration_identity,
                reranker_model_identity=reference.reranker_model_identity,
                context_candidate_provenance=(
                    provenance.candidate_provenance if provenance else ()
                ),
                adaptive_action_provenance=reference.adaptive_action_provenance,
            )
            for candidate_id, chunk, _source, record, reference, provenance in outputs
        )
        return ActionOutcome(
            output=RegisteredRetrievalEvidenceOutput(
                output_type="registered_evidence_ids",
                evidence_ids=evidence_ids,
                acquisitions=acquisitions,
            ),
            resources=StepResourceMeasurements(tool_requests=1, http_requests=0),
        )
