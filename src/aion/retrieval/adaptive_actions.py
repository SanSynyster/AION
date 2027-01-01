"""Production research-plan adapter for the existing AION-016 controller."""

from __future__ import annotations

import hashlib
import json
from time import perf_counter

from aion.adaptive_execution import (
    AdaptiveRetrievalExecutor,
    CanonicalEvidenceAuthenticator,
    ExistingRerankingActionAdapter,
)
from aion.adaptive_graph import AdaptiveRetrievalController
from aion.adaptive_retrieval import RetrievalGap
from aion.evidence_coverage import DeterministicStructuralAssessor
from aion.plan_executor import (
    ActionExecutionContext,
    ActionOutcome,
    AdaptiveRetrievalOutput,
    ContextCandidateProvenance,
    ExpectedActionFailure,
    RetrievalActionResourceObservations,
    SelectedCanonicalContextSpan,
    StepResourceMeasurements,
)
from aion.research_plans import AdaptiveCorpusRetrievalInputs
from aion.retrieval.reranking.candidate_pool import (
    CandidatePoolDiagnostics,
    CandidatePoolResult,
    PoolCandidate,
)
from aion.retrieval.reranking.contracts import (
    CanonicalCandidateReference,
    RerankingCandidate,
)
from aion.retrieval.storage import SQLiteCorpusStore


def _canonical_state_identity(store: SQLiteCorpusStore, collection_id: str) -> str:
    rows = store.connection.execute(
        "SELECT cm.document_id, cm.revision_id, d.current_metadata_snapshot_id "
        "FROM collection_membership cm JOIN documents d ON d.document_id=cm.document_id "
        "WHERE cm.collection_id=? ORDER BY cm.document_id",
        (collection_id,),
    ).fetchall()
    payload = (collection_id, tuple(tuple(row) for row in rows))
    encoded = json.dumps(payload, separators=(",", ":")).encode()
    return "adaptive-state:" + hashlib.sha256(encoded).hexdigest()


class AdaptiveResearchActionHandler:
    """Invoke AION-016 once within its request's child-resource limits."""

    def __init__(self, *, store, dense_index, hybrid_retriever, reranker_provider=None):
        self.store = store
        self.dense_index = dense_index
        self.hybrid_retriever = hybrid_retriever
        self.reranker_provider = reranker_provider

    def __call__(
        self,
        _step,
        inputs: AdaptiveCorpusRetrievalInputs,
        context: ActionExecutionContext,
    ) -> ActionOutcome:
        started = perf_counter()
        request = inputs.request
        if request.collection_id not in {
            row[0]
            for row in self.store.connection.execute(
                "SELECT collection_id FROM collections"
            ).fetchall()
        }:
            raise ExpectedActionFailure(
                "missing_collection", "adaptive collection is unavailable"
            )

        state_identity = _canonical_state_identity(self.store, request.collection_id)
        if (
            request.expected_canonical_state_identity is not None
            and request.expected_canonical_state_identity != state_identity
        ):
            raise ExpectedActionFailure(
                "canonical_state_incompatible",
                "adaptive request canonical state differs from the current collection",
            )
        authenticator = CanonicalEvidenceAuthenticator(
            store=self.store,
            resolver=self.store,
            current_state_identity=lambda collection: _canonical_state_identity(
                self.store, collection
            ),
        )
        mechanisms = {}
        if self.reranker_provider is not None and inputs.candidate_pool is not None:
            mechanisms["rerank_candidates"] = ExistingRerankingActionAdapter(
                pool_factory=lambda proposal, state: self._candidate_pool(
                    proposal, state, inputs
                ),
                provider=self.reranker_provider,
                batch_size=inputs.reranking_batch_size,
                final_depth=inputs.context_selection.candidate_depth
                if inputs.context_selection
                else None,
            )
        executor = AdaptiveRetrievalExecutor(
            authenticator=authenticator,
            sparse_store=self.store,
            dense_index=self.dense_index,
            hybrid_retriever=self.hybrid_retriever,
            coverage_assessor=DeterministicStructuralAssessor(),
            context_resolver=self.store,
            context_expansion=inputs.context_expansion,
            context_selection=inputs.context_selection,
            mechanisms=mechanisms,
        )

        def requested_context_gap(adaptive_state):
            if (
                inputs.select_context_for_handoff
                and adaptive_state.context is None
                and adaptive_state.candidates
                and not any(
                    item.proposal.action_type == "select_context"
                    for item in adaptive_state.action_history
                )
            ):
                return (
                    RetrievalGap(
                        category="context_omission",
                        reason="The research plan explicitly requested a selected canonical context for its evidence handoff.",
                        evidence_ids=tuple(
                            item.candidate.passage_reference.evidence_id
                            for item in adaptive_state.candidates
                            if item.candidate.passage_reference is not None
                        ),
                    ),
                )
            return ()

        terminal = AdaptiveRetrievalController(
            executor=executor,
            gap_assessor=requested_context_gap
            if inputs.select_context_for_handoff
            else None,
        ).invoke(request, canonical_state_identity=state_identity)
        adaptive_state = terminal.state
        spans = ()
        selection_identity = None
        index_identity = None
        observations = RetrievalActionResourceObservations()
        if adaptive_state is not None:
            selected_context = adaptive_state.context
            if selected_context is not None:
                selection_identity = selected_context.selection_configuration_identity
                spans = tuple(
                    self._selected_span(reference, adaptive_state)
                    for reference in selected_context.evidence_references
                )
            consumed = adaptive_state.resource_state.consumed
            observations = RetrievalActionResourceObservations(
                retrieval_streams=sum(
                    item.proposal.action_type
                    in {
                        "initial_retrieval",
                        "increase_depth",
                        "sparse_retrieval",
                        "hybrid_retrieval",
                    }
                    for item in adaptive_state.action_history
                ),
                backend_retrieval_operations=consumed.retrieval_operations,
                query_embedding_operations=consumed.embedding_operations,
                requested_candidate_occurrences=adaptive_state.resource_state.requested.candidate_depth,
                returned_candidate_occurrences=sum(
                    item.candidate_accounting.returned_candidate_occurrences
                    for item in adaptive_state.action_history
                    if item.candidate_accounting is not None
                ),
                unique_canonical_candidates=len(adaptive_state.candidates),
                elapsed_seconds=consumed.elapsed_seconds,
                reranker_invocations=consumed.reranking_operations,
                assembled_canonical_characters=(
                    selected_context.actual_characters
                    if selected_context is not None
                    else None
                ),
                serialized_context_characters=consumed.context_characters,
            )
            available_indices = tuple(
                item.index_identity
                for item in request.capabilities
                if item.index_identity is not None
            )
            if len(available_indices) == 1:
                index_identity = available_indices[0]
            elif available_indices:
                index_identity = (
                    "adaptive-indices:"
                    + hashlib.sha256(
                        json.dumps(sorted(available_indices)).encode()
                    ).hexdigest()
                )

        configuration_payload = {
            "request": request.model_dump(mode="json"),
            "policy": terminal.final_decision.model_dump(mode="json")
            if terminal.final_decision
            else None,
            "context_expansion": inputs.context_expansion.model_dump(mode="json")
            if inputs.context_expansion
            else None,
            "context_selection": inputs.context_selection.model_dump(mode="json")
            if inputs.context_selection
            else None,
            "canonical_state_identity": state_identity,
        }
        effective_identity = (
            "adaptive-config:"
            + hashlib.sha256(
                json.dumps(
                    configuration_payload, sort_keys=True, separators=(",", ":")
                ).encode()
            ).hexdigest()
        )
        trace_items = [
            {"decision": item.model_dump(mode="json")}
            for item in terminal.decision_traces
        ]
        if adaptive_state is not None:
            trace_items.extend(
                {
                    "action_id": entry.proposal.action_id,
                    "action_type": entry.proposal.action_type,
                    "status": entry.status,
                    "provider_invocation_status": entry.provider_invocation_status,
                    "requested_resources": entry.requested_resources.model_dump(
                        mode="json"
                    ),
                    "observed_resources": entry.observed_resources.model_dump(
                        mode="json"
                    )
                    if entry.observed_resources
                    else None,
                    "failure_category": entry.failure_category,
                    "failure_message": entry.failure_message,
                    "execution_provenance": entry.execution_provenance,
                    "proposal": entry.proposal.model_dump(mode="json"),
                }
                for entry in adaptive_state.action_history
            )
        return ActionOutcome(
            output=AdaptiveRetrievalOutput(
                output_type="adaptive_retrieval_result",
                collection_id=request.collection_id,
                adaptive_request_id=request.request_id,
                original_query_id=request.original_query.query_id,
                exact_input_id=request.original_query.exact_input_id,
                effective_configuration_identity=effective_identity,
                canonical_state_identity=state_identity,
                terminal_outcome=terminal.outcome,
                terminal_reason=(
                    "; ".join(terminal.final_decision.trace.reasons)
                    if terminal.final_decision is not None
                    else terminal.failure
                    or "Adaptive controller terminated without a decision."
                ),
                requirement_set_id=terminal.requirement_set_id,
                requirement_completeness=terminal.requirement_completeness,
                sufficiency_decision=(
                    terminal.sufficiency.decision if terminal.sufficiency else None
                ),
                adaptive_action_trace=tuple(trace_items),
                failure=terminal.failure,
                context_selection_configuration_identity=selection_identity,
                index_identity=index_identity,
                selected_context_spans=spans,
                resources=observations,
            ),
            limitations=(
                "Adaptive terminal outcomes are retrieval assessments, not answer sufficiency or semantic verification.",
                "Structural coverage does not establish semantic support.",
            ),
            resources=StepResourceMeasurements(
                model_invocations=0,
                tool_requests=0,
                http_requests=0,
                input_tokens=0,
                output_tokens=0,
                elapsed_ms=(perf_counter() - started) * 1000,
            ),
        )

    def _candidate_pool(self, proposal, state, inputs):
        configuration = inputs.candidate_pool
        if configuration is None:
            raise ValueError("adaptive reranking has no candidate-pool configuration")
        target_ids = set(proposal.requested_parameters.get("candidate_ids", ()))
        aggregates = [
            aggregate
            for aggregate in state.candidates
            if not target_ids
            or (
                aggregate.candidate.passage_reference is not None
                and aggregate.candidate.passage_reference.evidence_id in target_ids
            )
        ]
        rows = []
        for rank, aggregate in enumerate(aggregates, 1):
            candidate = aggregate.candidate
            reference = candidate.passage_reference
            if reference is None:
                continue
            chunk = self.store.get_chunk(candidate.canonical_candidate_id)
            text = chunk.text
            reranking_candidate = RerankingCandidate(
                candidate_id=chunk.chunk_id,
                text=text,
                original_rank=candidate.origin.rank,
                ranking_level="passage",
                canonical_provenance=CanonicalCandidateReference(
                    document_id=chunk.document_id,
                    revision_id=chunk.revision_id,
                    chunk_id=chunk.chunk_id,
                    section_id=chunk.section_id,
                    start_offset=chunk.start_offset,
                    end_offset=chunk.end_offset,
                ),
                text_representation_id=configuration.text_representation_strategy,
            )
            rows.append(
                PoolCandidate(
                    identity=chunk.chunk_id,
                    level="passage",
                    canonical_document_id=chunk.document_id,
                    revision_id=chunk.revision_id,
                    section_id=chunk.section_id,
                    start_offset=chunk.start_offset,
                    end_offset=chunk.end_offset,
                    text_representation_id=configuration.text_representation_strategy,
                    candidate=reranking_candidate,
                    pool_rank=rank,
                )
            )
        rows = rows[: configuration.candidate_cap]
        return CandidatePoolResult(
            status="succeeded",
            query=state.request.original_query.text,
            configuration=configuration,
            configuration_identity=configuration.configuration_identity,
            candidates=tuple(rows),
            diagnostics=CandidatePoolDiagnostics(
                sparse_component_size=len(rows)
                if configuration.mode == "sparse_only"
                else 0,
                dense_component_size=len(rows)
                if configuration.mode == "dense_only"
                else 0,
                full_union_size=len(rows),
                pre_cap_size=len(rows),
                excluded_before_cap=0,
                shared_count=0,
                sparse_exclusive_count=len(rows)
                if configuration.mode == "sparse_only"
                else 0,
                dense_exclusive_count=len(rows)
                if configuration.mode == "dense_only"
                else 0,
                selected_count=len(rows),
                excluded_by_cap=0,
            ),
            construction_seconds=0,
            text_resolution_seconds=0,
        )

    def _selected_span(self, reference, adaptive_state):
        span = reference.span
        revision = self.store.get_revision(span.revision_id)
        section = next(
            (item for item in revision.sections if item.section_id == span.section_id),
            None,
        )
        if section is None:
            raise ExpectedActionFailure(
                "selected_context_unavailable",
                "adaptive selected section is unavailable",
            )
        text = section.text[span.start_offset : span.end_offset]
        fingerprint = hashlib.sha256(text.encode()).hexdigest()
        if fingerprint != span.text_sha256:
            raise ExpectedActionFailure(
                "selected_context_invalid", "adaptive selected span hash is invalid"
            )
        child_ids = (reference.chunk_id,) if reference.chunk_id else ()
        metadata_row = self.store.connection.execute(
            "SELECT current_metadata_snapshot_id FROM documents WHERE document_id=?",
            (span.document_id,),
        ).fetchone()
        if metadata_row is None:
            raise ExpectedActionFailure(
                "selected_context_invalid", "adaptive selected document is unavailable"
            )
        candidate_provenance = tuple(
            ContextCandidateProvenance(
                child_id=aggregate.candidate.canonical_candidate_id,
                original_rank=origin.rank,
                ranking_rank=origin.rank,
                retrieval_configuration_id=origin.configuration_id,
                retrieval_score=origin.raw_score,
                component_provenance={
                    "backend": origin.backend,
                    "action_id": origin.retrieval_action_id,
                    "score_semantics": origin.score_semantics,
                },
            )
            for aggregate in adaptive_state.candidates
            if aggregate.candidate.passage_reference is not None
            and aggregate.candidate.passage_reference.evidence_id
            == reference.evidence_id
            for origin in aggregate.origins
        )
        return SelectedCanonicalContextSpan(
            canonical_evidence_id=reference.evidence_id,
            span_identity=span.span_id,
            source_id=span.source_id,
            document_id=span.document_id,
            revision_id=span.revision_id,
            section_id=span.section_id,
            start_offset=span.start_offset,
            end_offset=span.end_offset,
            text=text,
            text_sha256=fingerprint,
            metadata_snapshot_id=metadata_row["current_metadata_snapshot_id"],
            child_ids=child_ids,
            source_span_ids=(span.span_id,),
            source_ranks=tuple(
                origin.rank
                for aggregate in adaptive_state.candidates
                if aggregate.candidate.passage_reference
                and aggregate.candidate.passage_reference.evidence_id
                == reference.evidence_id
                for origin in aggregate.origins
            )
            or (1,),
            candidate_provenance=candidate_provenance,
        )
