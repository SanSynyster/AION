"""Execution adapters for AION's adaptive retrieval policy.

The module applies one already selected proposal. It does not select a strategy,
run a loop, or persist state. Provider and corpus objects are injected here and
never stored in :mod:`aion.adaptive_retrieval` state.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from time import perf_counter
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aion.adaptive_retrieval import (
    ActionHistoryEntry,
    ActionProposal,
    AdaptiveRetrievalState,
    CandidateAccounting,
    CandidateAggregate,
    CandidateOccurrence,
    CandidateOrigin,
    ContextState,
    ResourceAllocation,
    ResourceMeasurements,
    RetrievalGap,
    aggregate_candidates,
    assess_progress,
    hybrid_fusion_for_depth,
    make_multi_query_expansion_request,
    multi_query_resource_allocation,
    record_action_result,
)
from aion.evaluation.reference_spans import (
    CanonicalReferenceSpan,
    CanonicalSpanResolver,
    validate_reference_span,
)
from aion.evidence_coverage import (
    AssessmentInput,
    AssessmentScope,
    CanonicalEvidenceReference,
    CoverageAssessmentResult,
    EvidenceCoverageAssessor,
    SufficiencyAssessment,
    evaluate_sufficiency,
    validate_assessment_input,
    validate_assessment_result,
)
from aion.retrieval.context_expansion import (
    ContextChildReference,
    ContextExpansionConfig,
    expand_ranked_children,
)
from aion.retrieval.context_selection import (
    ContextSelectionConfig,
    select_context,
)
from aion.retrieval.corpus import CorpusChunk, Identity
from aion.retrieval.decomposition import (
    DecompositionLimits,
    IntermediateResolver,
    RequestFactory,
    execute_decomposition,
)
from aion.retrieval.dense import DenseIndexManager
from aion.retrieval.hybrid import (
    HybridFusionConfiguration,
    HybridRetrievalRequest,
    HybridRetriever,
)
from aion.retrieval.multi_query import (
    MultiQueryRetriever,
    multi_query_observed_backend_operation_count,
)
from aion.retrieval.reranking.candidate_pool import CandidatePoolResult
from aion.retrieval.reranking.engine import RerankerProvider, rerank_candidate_pool
from aion.retrieval.results import RetrievalRequest, RetrievalResult
from aion.retrieval.storage import SQLiteCorpusStore

FailureStage = Literal[
    "local_validation",
    "provider_invocation",
    "response_validation",
    "post_response_processing",
    "assessment",
]
ExecutionStatus = Literal[
    "succeeded", "partial", "failed", "rejected", "unavailable", "incompatible"
]
InvocationStatus = Literal[
    "known_invoked", "known_not_invoked", "unknown", "not_applicable"
]


def _stable_id(prefix: str, payload: object) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(encoded).hexdigest()}"


def evidence_identity(reference: CanonicalEvidenceReference) -> str:
    """Identity for an exact span, independent of retrieval rank or backend."""
    return _stable_id(
        "adaptive_evidence",
        {"span_id": reference.span.span_id, "chunk_id": reference.chunk_id},
    )


def candidate_order_key(candidate: CandidateOccurrence) -> str:
    return f"{candidate.granularity}:{candidate.canonical_candidate_id}"


class ExecutionFailure(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    category: str
    stage: FailureStage
    message: str
    provider_invocation_status: InvocationStatus


class ActionExecutionResult(BaseModel):
    """One action's observed result, bound to the state it was proposed for."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal: ActionProposal
    state_identity_before: str
    canonical_state_identity: str
    status: ExecutionStatus
    attempted: bool
    provider_invocation_status: InvocationStatus
    incoming_candidates: tuple[CandidateOccurrence, ...] = ()
    returned_candidate_order: tuple[str, ...] = ()
    ordering_changed: bool = False
    context: ContextState | None = None
    assessment_scope: AssessmentScope | None = None
    coverage_assessment: CoverageAssessmentResult | None = None
    sufficiency_assessment: SufficiencyAssessment | None = None
    candidate_accounting: CandidateAccounting | None = None
    requested_resources: ResourceAllocation
    observed_resources: ResourceMeasurements | None = None
    failure: ExecutionFailure | None = None
    reassessment_required: bool = False
    execution_provenance: Mapping[str, object] = Field(default_factory=dict)
    result_identity: str | None = None

    @model_validator(mode="after")
    def result_integrity(self):
        if self.attempted != (self.status in {"succeeded", "partial", "failed"}):
            raise ValueError("execution status and attempted flag disagree")
        if self.proposal.requested_resources != self.requested_resources:
            raise ValueError("execution allocation differs from its proposal")
        if (
            self.status == "succeeded"
            and self.provider_invocation_status == "known_not_invoked"
        ):
            raise ValueError(
                "successful provider-backed action cannot report no invocation"
            )
        if self.status in {
            "partial",
            "failed",
            "rejected",
            "unavailable",
            "incompatible",
        }:
            if self.failure is None:
                raise ValueError("unsuccessful execution needs explicit failure")
        elif self.failure is not None:
            raise ValueError("successful execution cannot carry failure")
        if not self.attempted and self.incoming_candidates:
            raise ValueError("unattempted action cannot return candidates")
        expected = _stable_id(
            "adaptive_execution",
            {
                "proposal_id": self.proposal.action_id,
                "before": self.state_identity_before,
                "canonical_state": self.canonical_state_identity,
                "status": self.status,
                "attempted": self.attempted,
                "candidate_ids": [
                    item.canonical_candidate_id for item in self.incoming_candidates
                ],
                "candidate_order": self.returned_candidate_order,
                "ordering_changed": self.ordering_changed,
                "provider_invocation_status": self.provider_invocation_status,
                "candidate_accounting": self.candidate_accounting.model_dump(
                    mode="json"
                )
                if self.candidate_accounting
                else None,
                "context": self.context.model_dump(mode="json")
                if self.context
                else None,
                "scope": self.assessment_scope.model_dump(mode="json")
                if self.assessment_scope
                else None,
                "coverage_id": self.coverage_assessment.assessment_id
                if self.coverage_assessment
                else None,
                "failure": self.failure.model_dump(mode="json")
                if self.failure
                else None,
            },
        )
        if self.result_identity is not None and self.result_identity != expected:
            raise ValueError("execution result identity mismatch")
        object.__setattr__(self, "result_identity", expected)
        return self


class ActionMechanism(Protocol):
    """Adapter for an existing mechanism not directly owned by this executor."""

    def execute(
        self, proposal: ActionProposal, state: AdaptiveRetrievalState
    ) -> ActionExecutionResult: ...


class ExistingRerankingActionAdapter:
    """Run AION's existing candidate-pool reranker with injected pool inputs."""

    def __init__(
        self,
        *,
        pool_factory: Callable[
            [ActionProposal, AdaptiveRetrievalState], CandidatePoolResult
        ],
        provider: RerankerProvider,
        batch_size: int = 8,
        final_depth: int | None = None,
    ) -> None:
        self.pool_factory = pool_factory
        self.provider = provider
        self.batch_size = batch_size
        self.final_depth = final_depth

    def execute(
        self, proposal: ActionProposal, state: AdaptiveRetrievalState
    ) -> ActionExecutionResult:
        try:
            pool = self.pool_factory(proposal, state)
        except Exception as error:  # noqa: BLE001 - local pool preparation precedes scoring
            return ActionExecutionResult(
                proposal=proposal,
                state_identity_before=state.state_identity,
                canonical_state_identity=state.canonical_state_identity,
                status="rejected",
                attempted=False,
                provider_invocation_status="known_not_invoked",
                requested_resources=proposal.requested_resources,
                failure=ExecutionFailure(
                    category="candidate_pool_preparation_failed",
                    stage="local_validation",
                    message=str(error),
                    provider_invocation_status="known_not_invoked",
                ),
            )
        if pool.query != state.request.original_query.text:
            return ActionExecutionResult(
                proposal=proposal,
                state_identity_before=state.state_identity,
                canonical_state_identity=state.canonical_state_identity,
                status="incompatible",
                attempted=False,
                provider_invocation_status="known_not_invoked",
                requested_resources=proposal.requested_resources,
                failure=ExecutionFailure(
                    category="candidate_pool_query_mismatch",
                    stage="local_validation",
                    message="Candidate pool query differs from the exact adaptive original query.",
                    provider_invocation_status="known_not_invoked",
                ),
            )
        if pool.status != "succeeded":
            return ActionExecutionResult(
                proposal=proposal,
                state_identity_before=state.state_identity,
                canonical_state_identity=state.canonical_state_identity,
                status="rejected",
                attempted=False,
                provider_invocation_status="known_not_invoked",
                requested_resources=proposal.requested_resources,
                observed_resources=ResourceMeasurements(
                    reranking_operations=0,
                    elapsed_seconds=pool.construction_seconds,
                ),
                failure=ExecutionFailure(
                    category=pool.failure_category or "candidate_pool_failed",
                    stage="local_validation",
                    message=pool.failure_message
                    or "Candidate pool construction failed.",
                    provider_invocation_status="known_not_invoked",
                ),
                execution_provenance={
                    "candidate_pool_configuration": pool.configuration_identity,
                    "input_candidate_count": len(pool.candidates),
                },
            )
        compatible = {
            (
                aggregate.candidate.granularity,
                aggregate.candidate.canonical_candidate_id,
            ): aggregate
            for aggregate in state.candidates
        }
        pool_keys = set()
        for row in pool.candidates:
            candidate_id = (
                row.identity if row.level == "passage" else row.canonical_document_id
            )
            key = (row.level, candidate_id)
            aggregate = compatible.get(key)
            if aggregate is None or aggregate.candidate.revision_id != row.revision_id:
                return ActionExecutionResult(
                    proposal=proposal,
                    state_identity_before=state.state_identity,
                    canonical_state_identity=state.canonical_state_identity,
                    status="incompatible",
                    attempted=False,
                    provider_invocation_status="known_not_invoked",
                    requested_resources=proposal.requested_resources,
                    failure=ExecutionFailure(
                        category="candidate_pool_state_mismatch",
                        stage="local_validation",
                        message="Reranking pool contains evidence outside the current canonical candidate state.",
                        provider_invocation_status="known_not_invoked",
                    ),
                    execution_provenance={
                        "candidate_pool_configuration": pool.configuration_identity
                    },
                )
            pool_keys.add(key)
        result = rerank_candidate_pool(
            pool,
            self.provider,
            batch_size=self.batch_size,
            final_depth=self.final_depth,
        )

        ranked_keys = tuple(
            (
                row.pool_candidate.level,
                row.pool_candidate.identity
                if row.pool_candidate.level == "passage"
                else row.pool_candidate.canonical_document_id,
            )
            for row in result.ranked
        )
        if result.status == "succeeded" and any(
            key not in pool_keys for key in ranked_keys
        ):
            raise ValueError("reranker returned a candidate outside its input pool")
        by_key = {
            (
                aggregate.candidate.granularity,
                aggregate.candidate.canonical_candidate_id,
            ): candidate_order_key(aggregate.candidate)
            for aggregate in state.candidates
        }
        order = tuple(
            [by_key[key] for key in ranked_keys]
            + [
                key
                for key in state.candidate_order
                if key not in {by_key[k] for k in ranked_keys}
            ]
        )
        succeeded = result.status == "succeeded"
        invocation: InvocationStatus = (
            "known_invoked"
            if result.newly_scored_pair_count > 0
            else "not_applicable"
            if succeeded
            else "unknown"
        )
        accounting = CandidateAccounting(
            requested_candidate_budget=len(pool.candidates),
            allocated_candidate_depth=len(pool.candidates),
            attempted_retrieval_depth=None,
            returned_candidate_occurrences=len(pool.candidates),
            unique_returned_candidates=len(pool.candidates),
            previously_seen_candidates=len(pool.candidates),
            newly_acquired_candidates=0,
            duplicate_candidate_occurrences=0,
            retained_after_reranking=result.returned_depth,
            unique_returned_documents=len(
                {row.canonical_document_id for row in pool.candidates}
            ),
        )
        return ActionExecutionResult(
            proposal=proposal,
            state_identity_before=state.state_identity,
            canonical_state_identity=state.canonical_state_identity,
            status="succeeded" if succeeded else "failed",
            attempted=True,
            provider_invocation_status=invocation,
            returned_candidate_order=order if succeeded else (),
            ordering_changed=succeeded and order != state.candidate_order,
            candidate_accounting=accounting,
            requested_resources=proposal.requested_resources,
            observed_resources=ResourceMeasurements(
                reranking_operations=1,
                elapsed_seconds=result.timing.engine_total_seconds,
            ),
            failure=None
            if succeeded
            else ExecutionFailure(
                category=result.failure_category or "reranking_failed",
                stage="provider_invocation",
                message=result.failure_message or "Existing reranking failed.",
                provider_invocation_status=invocation,
            ),
            execution_provenance={
                "pool_configuration_identity": result.pool_configuration_identity,
                "model_identity": result.model_identity.model_dump(mode="json"),
                "scoring_configuration_identity": result.scoring_configuration_identity,
                "input_candidate_count": result.requested_candidate_count,
                "scored_candidate_count": result.newly_scored_pair_count,
                "reused_score_count": result.reused_score_count,
                "retained_candidate_count": result.returned_depth,
                "engine_seconds": result.timing.engine_total_seconds,
            },
        )


class ExistingDecompositionActionAdapter:
    """Execute a supplied v2 plan through AION's existing decomposition engine."""

    def __init__(
        self,
        *,
        retriever: MultiQueryRetriever,
        request_factory: RequestFactory,
        resolver: IntermediateResolver,
        canonical_resolver: CanonicalSpanResolver,
        limits: DecompositionLimits | None = None,
    ) -> None:
        self.retriever = retriever
        self.request_factory = request_factory
        self.resolver = resolver
        self.canonical_resolver = canonical_resolver
        self.limits = limits

    def execute(
        self, proposal: ActionProposal, state: AdaptiveRetrievalState
    ) -> ActionExecutionResult:
        plan = state.request.supplied_decomposition
        if (
            plan is None
            or plan.identity_version != "decomposition_plan_v2"
            or plan.plan_id != proposal.decomposition_plan_id
            or plan.original_query_id != state.request.original_query.query_id
            or plan.original_exact_input_id
            != state.request.original_query.exact_input_id
        ):
            return ActionExecutionResult(
                proposal=proposal,
                state_identity_before=state.state_identity,
                canonical_state_identity=state.canonical_state_identity,
                status="rejected",
                attempted=False,
                provider_invocation_status="known_not_invoked",
                requested_resources=proposal.requested_resources,
                failure=ExecutionFailure(
                    category="decomposition_plan_incompatible",
                    stage="local_validation",
                    message="Supplied decomposition is absent or incompatible with the exact original input.",
                    provider_invocation_status="known_not_invoked",
                ),
            )
        try:
            configured_limits = self.limits or DecompositionLimits()
            bounded_limits = configured_limits.model_copy(
                update={
                    "maximum_retrieval_operations": min(
                        configured_limits.maximum_retrieval_operations,
                        proposal.requested_resources.retrieval_operations,
                    ),
                    "maximum_embedding_operations": min(
                        configured_limits.maximum_embedding_operations,
                        proposal.requested_resources.embedding_operations,
                    ),
                    "maximum_total_candidate_budget": min(
                        configured_limits.maximum_total_candidate_budget,
                        proposal.requested_resources.candidate_depth,
                    ),
                }
            )
            result = execute_decomposition(
                plan,
                self.retriever,
                self.request_factory,
                self.resolver,
                original_query=state.request.original_query,
                limits=bounded_limits,
                candidate_budget_mode="equal_total",
                total_candidate_budget=proposal.requested_resources.candidate_depth,
            )
            incoming = []
            for outcome in result.outcomes:
                if outcome.retrieval is None:
                    continue
                for candidate in outcome.retrieval.candidates:
                    if (
                        candidate.granularity != "passage"
                        or candidate.winning_passage is None
                    ):
                        raise ValueError(
                            "adaptive decomposition adapter requires passage results with canonical winning spans"
                        )
                    contribution = candidate.contributions[0]
                    incoming.append(
                        _occurrence_for_chunk(
                            candidate.winning_passage.chunk,
                            self.canonical_resolver,
                            proposal=proposal,
                            backend="decomposition",
                            configuration_id=contribution.retrieval_configuration_identity,
                            canonical_state_identity=state.canonical_state_identity,
                            rank=candidate.rank,
                            raw_score=candidate.cross_query_score,
                            score_semantics=(
                                "decomposition_multi_query_fusion_score_higher_is_better_not_probability"
                            ),
                        )
                    )
            incoming_rows = tuple(incoming)
            _, summary = aggregate_candidates(
                state.candidates,
                incoming_rows,
                canonical_state_identity=state.canonical_state_identity,
            )
            refs = _candidate_refs(state.candidates, incoming_rows)
            old_scope = state.assessment_scope
            scope = AssessmentScope(
                candidate_evidence=refs,
                selected_context_evidence_ids=(
                    old_scope.selected_context_evidence_ids if old_scope else ()
                ),
                supplied_evidence_ids=(
                    old_scope.supplied_evidence_ids if old_scope else ()
                ),
                excluded_evidence_ids=(
                    old_scope.excluded_evidence_ids if old_scope else ()
                ),
                explicit_requirement_mappings=(
                    old_scope.explicit_requirement_mappings if old_scope else {}
                ),
                canonical_state_identity=state.canonical_state_identity,
                retrieval_failures=old_scope.retrieval_failures if old_scope else (),
            )
            status = (
                "succeeded"
                if result.status == "completed"
                else "partial"
                if result.status == "incomplete"
                else "failed"
            )
            failure = None
            if status != "succeeded":
                failure = ExecutionFailure(
                    category=(result.failure.category if result.failure else status),
                    stage="post_response_processing",
                    message=(
                        result.failure.message
                        if result.failure
                        else "Decomposition execution did not complete all planned work."
                    ),
                    provider_invocation_status="unknown",
                )
            embedding_observations = tuple(
                outcome.retrieval.diagnostics.embedding_call_count
                for outcome in result.outcomes
                if outcome.retrieval is not None
            )
            observed_embeddings = (
                None
                if any(value is None for value in embedding_observations)
                else sum(value or 0 for value in embedding_observations)
            )
            return ActionExecutionResult(
                proposal=proposal,
                state_identity_before=state.state_identity,
                canonical_state_identity=state.canonical_state_identity,
                status=status,
                attempted=True,
                provider_invocation_status="unknown",
                incoming_candidates=incoming_rows,
                returned_candidate_order=tuple(
                    dict.fromkeys(candidate_order_key(item) for item in incoming_rows)
                ),
                assessment_scope=scope,
                candidate_accounting=CandidateAccounting(
                    requested_candidate_budget=result.total_allocated_budget,
                    allocated_candidate_depth=result.total_allocated_budget,
                    attempted_retrieval_depth=result.total_consumed_budget,
                    returned_candidate_occurrences=summary.returned_occurrences,
                    unique_returned_candidates=summary.unique_returned_candidates,
                    previously_seen_candidates=summary.previously_seen_candidates,
                    newly_acquired_candidates=summary.newly_acquired_candidates,
                    duplicate_candidate_occurrences=summary.duplicate_occurrences,
                    retained_after_fusion=len(result.global_candidate_identities),
                    unique_returned_documents=summary.unique_returned_documents,
                    new_unique_documents=summary.new_unique_documents,
                ),
                requested_resources=proposal.requested_resources,
                observed_resources=ResourceMeasurements(
                    retrieval_operations=result.retrieval_operation_count,
                    candidate_depth=result.total_consumed_budget,
                    embedding_operations=observed_embeddings,
                    elapsed_seconds=result.total_elapsed_seconds,
                ),
                failure=failure,
                reassessment_required=summary.newly_acquired_candidates > 0,
                execution_provenance={
                    "decomposition_result_id": result.result_id,
                    "plan_id": plan.plan_id,
                    "outcomes": [
                        {
                            "subquestion_id": row.subquestion_id,
                            "status": row.status,
                            "candidate_count": row.returned_candidate_count,
                            "resolved_query": row.provenance.resolved_query,
                        }
                        for row in result.outcomes
                    ],
                    "retrieval_operations": result.retrieval_operation_count,
                    "retrieval_operation_charge": result.retrieval_operation_charge,
                    "intermediate_resolution_calls": result.intermediate_resolution_call_count,
                },
            )
        except Exception as error:  # noqa: BLE001 - keep the invoked adapter failure typed
            return ActionExecutionResult(
                proposal=proposal,
                state_identity_before=state.state_identity,
                canonical_state_identity=state.canonical_state_identity,
                status="failed",
                attempted=True,
                provider_invocation_status="unknown",
                requested_resources=proposal.requested_resources,
                observed_resources=ResourceMeasurements(
                    retrieval_operations=None,
                    candidate_depth=None,
                    elapsed_seconds=None,
                ),
                failure=ExecutionFailure(
                    category="decomposition_execution_failed",
                    stage="post_response_processing",
                    message=str(error),
                    provider_invocation_status="unknown",
                ),
                execution_provenance={"plan_id": plan.plan_id},
            )


class CanonicalEvidenceAuthenticator:
    """Authenticate spans using AION's canonical resolver and collection state."""

    def __init__(
        self,
        *,
        store: SQLiteCorpusStore,
        resolver: CanonicalSpanResolver,
        current_state_identity: Callable[[str], str],
    ) -> None:
        self.store = store
        self.resolver = resolver
        self.current_state_identity = current_state_identity

    def authenticate(
        self,
        reference: CanonicalEvidenceReference,
        *,
        collection_id: Identity,
        expected_state_identity: str,
    ) -> bool:
        if self.current_state_identity(collection_id) != expected_state_identity:
            return False
        try:
            validate_reference_span(reference.span, self.resolver)
            if reference.chunk_id is not None:
                chunk = self.resolver.get_chunk(reference.chunk_id)
                if (
                    chunk.document_id != reference.span.document_id
                    or chunk.revision_id != reference.span.revision_id
                    or chunk.section_id != reference.span.section_id
                    or chunk.start_offset < reference.span.start_offset
                    or chunk.end_offset > reference.span.end_offset
                ):
                    return False
        except (ValueError, LookupError):
            return False
        if reference.evidence_id != evidence_identity(reference):
            return False
        row = self.store.connection.execute(
            "SELECT revision_id FROM collection_membership "
            "WHERE collection_id=? AND document_id=?",
            (collection_id, reference.span.document_id),
        ).fetchone()
        return row is not None and row["revision_id"] == reference.span.revision_id


def _reference_for_chunk(
    chunk: CorpusChunk,
    resolver: CanonicalSpanResolver,
    *,
    provenance: str,
) -> CanonicalEvidenceReference:
    revision = resolver.get_revision(chunk.revision_id)
    span = CanonicalReferenceSpan.from_revision(
        revision, chunk.section_id, chunk.start_offset, chunk.end_offset
    )
    reference = CanonicalEvidenceReference(
        evidence_id="pending",
        span=span,
        chunk_id=chunk.chunk_id,
        provenance=provenance,
    )
    return reference.model_copy(update={"evidence_id": evidence_identity(reference)})


def _occurrence_for_chunk(
    chunk: CorpusChunk,
    resolver: CanonicalSpanResolver,
    *,
    proposal: ActionProposal,
    backend: Literal["dense", "sparse", "hybrid", "query_expansion", "decomposition"],
    configuration_id: str,
    canonical_state_identity: str,
    rank: int,
    raw_score: float | None = None,
    score_semantics: str | None = None,
) -> CandidateOccurrence:
    reference = _reference_for_chunk(
        chunk, resolver, provenance=f"canonical_chunk:{chunk.chunk_id}"
    )
    return CandidateOccurrence(
        canonical_state_identity=canonical_state_identity,
        granularity="passage",
        canonical_candidate_id=chunk.chunk_id,
        canonical_document_id=chunk.document_id,
        revision_id=chunk.revision_id,
        passage_reference=reference,
        origin=CandidateOrigin(
            retrieval_action_id=proposal.action_id,
            backend=backend,
            configuration_id=configuration_id,
            rank=rank,
            raw_score=raw_score,
            score_semantics=score_semantics,
        ),
    )


def _candidate_refs(
    current: tuple[CandidateAggregate, ...],
    incoming: tuple[CandidateOccurrence, ...],
) -> tuple[CanonicalEvidenceReference, ...]:
    by_id: dict[str, CanonicalEvidenceReference] = {}
    for aggregate in current:
        if aggregate.candidate.passage_reference is not None:
            by_id[aggregate.candidate.passage_reference.evidence_id] = (
                aggregate.candidate.passage_reference
            )
    for candidate in incoming:
        if candidate.passage_reference is not None:
            by_id[candidate.passage_reference.evidence_id] = candidate.passage_reference
    return tuple(by_id[key] for key in sorted(by_id))


class AdaptiveRetrievalExecutor:
    """Dispatch one proposal through injected existing AION mechanisms."""

    def __init__(
        self,
        *,
        authenticator: CanonicalEvidenceAuthenticator,
        sparse_store: SQLiteCorpusStore | None = None,
        dense_index: DenseIndexManager | None = None,
        hybrid_retriever: HybridRetriever | None = None,
        multi_query_retriever: MultiQueryRetriever | None = None,
        coverage_assessor: EvidenceCoverageAssessor | None = None,
        context_resolver=None,
        context_expansion: ContextExpansionConfig | None = None,
        context_selection: ContextSelectionConfig | None = None,
        mechanisms: Mapping[str, ActionMechanism] | None = None,
    ) -> None:
        self.authenticator = authenticator
        self.sparse_store = sparse_store
        self.dense_index = dense_index
        self.hybrid_retriever = hybrid_retriever
        self.multi_query_retriever = multi_query_retriever
        self.coverage_assessor = coverage_assessor
        self.context_resolver = context_resolver
        self.context_expansion = context_expansion
        self.context_selection = context_selection
        self.mechanisms = dict(mechanisms or {})

    def execute(
        self, state: AdaptiveRetrievalState, proposal: ActionProposal
    ) -> ActionExecutionResult:
        started = perf_counter()
        try:
            self._validate_preconditions(state, proposal)
        except Exception as error:  # noqa: BLE001 - validation is returned as a typed rejection
            return self._failure_result(
                state,
                proposal,
                status="rejected",
                attempted=False,
                invocation="known_not_invoked",
                category="action_precondition_failed",
                stage="local_validation",
                message=str(error),
            )

        if proposal.action_type == "reassess_evidence":
            return self._execute_reassessment(state, proposal, started)
        if proposal.action_type in {
            "initial_retrieval",
            "increase_depth",
            "sparse_retrieval",
            "hybrid_retrieval",
        }:
            return self._execute_retrieval(state, proposal, started)
        if proposal.action_type in {"expand_canonical_context", "select_context"}:
            return self._execute_context(state, proposal, started)
        if proposal.action_type == "query_expansion":
            return self._execute_query_expansion(state, proposal, started)
        mechanism = self.mechanisms.get(proposal.action_type)
        if mechanism is None:
            return self._failure_result(
                state,
                proposal,
                status="unavailable",
                attempted=False,
                invocation="known_not_invoked",
                category="mechanism_unavailable",
                stage="local_validation",
                message=f"No injected existing mechanism for {proposal.action_type}.",
            )
        try:
            result = mechanism.execute(proposal, state)
        except Exception as error:  # noqa: BLE001 - adapter invocation status is unknown
            return self._failure_result(
                state,
                proposal,
                status="failed",
                attempted=True,
                invocation="unknown",
                category="mechanism_adapter_failed",
                stage="provider_invocation",
                message=str(error),
            )
        if result.proposal.action_id != proposal.action_id:
            return self._failure_result(
                state,
                proposal,
                status="failed",
                attempted=result.attempted,
                invocation=result.provider_invocation_status,
                category="invalid_adapter_result",
                stage="response_validation",
                message="Injected mechanism returned a result for another action.",
                observed=result.observed_resources,
            )
        if (
            result.state_identity_before != state.state_identity
            or result.canonical_state_identity != state.canonical_state_identity
        ):
            return self._failure_result(
                state,
                proposal,
                status="failed",
                attempted=result.attempted,
                invocation=result.provider_invocation_status,
                category="incompatible_adapter_state",
                stage="response_validation",
                message="Injected mechanism returned a result for an incompatible state.",
                observed=result.observed_resources,
            )
        try:
            for candidate in result.incoming_candidates:
                if candidate.canonical_state_identity != state.canonical_state_identity:
                    raise ValueError(
                        "returned candidate has an incompatible canonical state"
                    )
                if candidate.origin.retrieval_action_id != proposal.action_id:
                    raise ValueError(
                        "returned candidate has another originating action"
                    )
                if (
                    candidate.passage_reference is not None
                    and not self.authenticator.authenticate(
                        candidate.passage_reference,
                        collection_id=state.request.collection_id,
                        expected_state_identity=state.canonical_state_identity,
                    )
                ):
                    raise ValueError(
                        "returned candidate reference is not authenticated"
                    )
            for reference in (
                result.context.evidence_references if result.context else ()
            ):
                if not self.authenticator.authenticate(
                    reference,
                    collection_id=state.request.collection_id,
                    expected_state_identity=state.canonical_state_identity,
                ):
                    raise ValueError("returned context reference is not authenticated")
        except (ValueError, LookupError, KeyError) as error:
            return self._failure_result(
                state,
                proposal,
                status="failed" if result.attempted else "rejected",
                attempted=result.attempted,
                invocation=result.provider_invocation_status,
                category="unauthenticated_adapter_result",
                stage="response_validation",
                message=str(error),
                observed=result.observed_resources,
            )
        return result

    def _validate_preconditions(
        self, state: AdaptiveRetrievalState, proposal: ActionProposal
    ) -> None:
        request = state.request
        if proposal.original_query_id != request.original_query.query_id:
            raise ValueError("action normalized query identity is incompatible")
        if proposal.exact_input_id != request.original_query.exact_input_id:
            raise ValueError("action exact original input is incompatible")
        if proposal.evidence_scope_identity != (
            state.current_scope_identity or "assessment-scope:not-yet-created"
        ):
            raise ValueError("action was proposed for a stale evidence scope")
        if proposal.action_id is None:
            raise ValueError("action has no deterministic identity")
        if state.reassessment_required and proposal.action_type != "reassess_evidence":
            raise ValueError("current evidence scope requires reassessment first")
        if any(
            item.proposal.action_id == proposal.action_id
            for item in state.action_history
        ):
            raise ValueError(
                "action result was already applied or action already attempted"
            )
        if request.expected_canonical_state_identity not in {
            None,
            state.canonical_state_identity,
        }:
            raise ValueError("request canonical state is incompatible")
        if (
            self.authenticator.current_state_identity(request.collection_id)
            != state.canonical_state_identity
        ):
            raise ValueError("canonical collection state changed since policy decision")
        if proposal.required_capability is not None:
            capability = request.capability(proposal.required_capability)
            if capability is None or capability.status != "available":
                raise ValueError("required capability is not available")
            if proposal.retrieval_configuration_id and (
                proposal.retrieval_configuration_id != capability.configuration_id
            ):
                raise ValueError("retrieval configuration changed since proposal")
            if (
                capability.index_identity
                and capability.expected_index_identity
                and (capability.index_identity != capability.expected_index_identity)
            ):
                raise ValueError("configured index identity is incompatible")
            if proposal.required_capability == "hybrid":
                requested_fusion = proposal.requested_parameters.get(
                    "hybrid_fusion_configuration"
                )
                requested_fusion_id = proposal.requested_parameters.get(
                    "hybrid_fusion_configuration_id"
                )
                requested_fused_depth = proposal.requested_parameters.get(
                    "hybrid_fused_depth"
                )
                expected_fusion, expected_fused_depth = hybrid_fusion_for_depth(
                    capability,
                    int(requested_fused_depth)
                    if requested_fused_depth is not None
                    else None,
                )
                if (
                    requested_fusion != expected_fusion.model_dump(mode="json")
                    or requested_fusion_id != expected_fusion.configuration_id
                    or requested_fused_depth != expected_fused_depth
                ):
                    raise ValueError(
                        "hybrid proposal is not bound to the compatible effective fusion configuration"
                    )
                expected_allocation = ResourceAllocation(
                    retrieval_operations=2,
                    candidate_depth=(
                        expected_fusion.sparse_depth + expected_fusion.dense_depth
                    ),
                    embedding_operations=1,
                )
                if proposal.requested_resources != expected_allocation:
                    raise ValueError(
                        "hybrid proposal resource allocation differs from bound component depths"
                    )
            corrective_types = {
                "increase_depth",
                "sparse_retrieval",
                "hybrid_retrieval",
                "rerank_candidates",
                "expand_canonical_context",
                "select_context",
                "query_expansion",
                "supplied_decomposition",
            }
            if (
                proposal.action_type in corrective_types
                and state.action_history
                and proposal.required_capability
                not in request.permitted_corrective_capabilities
            ):
                raise ValueError("caller did not permit this corrective capability")
        if proposal.action_type in {
            "initial_retrieval",
            "increase_depth",
            "sparse_retrieval",
            "hybrid_retrieval",
            "query_expansion",
            "supplied_decomposition",
        }:
            self._check_allocation(state, proposal.requested_resources)
        if (
            proposal.action_type
            in {
                "initial_retrieval",
                "increase_depth",
                "sparse_retrieval",
                "hybrid_retrieval",
                "query_expansion",
            }
            and proposal.required_capability != "hybrid"
            and proposal.requested_resources.candidate_depth > 1000
        ):
            raise ValueError(
                "existing retrieval APIs cap one action at 1,000 candidates"
            )
        if proposal.action_type in {
            "rerank_candidates",
            "expand_canonical_context",
            "select_context",
            "reassess_evidence",
        }:
            self._check_allocation(state, proposal.requested_resources)
        if proposal.action_type == "query_expansion":
            variant = next(
                (
                    item
                    for item in request.accepted_query_variants
                    if item.variant_id == proposal.transformation_id
                ),
                None,
            )
            if variant is None or (
                variant.parent_query_id != request.original_query.query_id
                or variant.parent_exact_input_id
                != request.original_query.exact_input_id
            ):
                raise ValueError(
                    "accepted expansion is missing or exact-input incompatible"
                )
            backend = proposal.requested_parameters.get("backend")
            total_budget = proposal.requested_parameters.get(
                "multi_query_candidate_budget"
            )
            if backend not in {"sparse", "dense", "hybrid"} or not isinstance(
                total_budget, int
            ):
                raise ValueError("query expansion lacks a bound retrieval mode/budget")
            request_for_allocation = make_multi_query_expansion_request(
                state,
                variant=variant,
                backend=backend,
                total_candidate_budget=total_budget,
            )
            if (
                multi_query_resource_allocation(request_for_allocation)
                != proposal.requested_resources
            ):
                raise ValueError(
                    "query expansion allocation differs from actual participating streams"
                )
        if proposal.action_type == "supplied_decomposition":
            plan = request.supplied_decomposition
            if (
                plan is None
                or plan.identity_version != "decomposition_plan_v2"
                or plan.plan_id != proposal.decomposition_plan_id
                or plan.original_query_id != request.original_query.query_id
                or plan.original_exact_input_id != request.original_query.exact_input_id
            ):
                raise ValueError("supplied decomposition is missing or incompatible")
        if proposal.action_type in {
            "rerank_candidates",
            "expand_canonical_context",
            "select_context",
            "reassess_evidence",
        }:
            self._check_allocation(state, proposal.requested_resources)

    @staticmethod
    def _check_allocation(
        state: AdaptiveRetrievalState, allocation: ResourceAllocation
    ) -> None:
        limits = state.request.resource_limits
        mapping = {
            "retrieval_operations": limits.retrieval_operations,
            "candidate_depth": limits.cumulative_candidate_depth,
            "embedding_operations": limits.embedding_operations,
            "generation_operations": limits.generation_operations,
            "reranking_operations": limits.reranking_operations,
            "context_characters": limits.context_characters,
        }
        for name, limit in mapping.items():
            requested = getattr(allocation, name)
            remaining = state.resource_state.remaining(limit, name)
            if remaining is None and requested:
                raise ValueError(f"remaining {name} is unknown")
            if remaining is not None and requested > remaining:
                raise ValueError(f"requested {name} exceeds remaining budget")

    def _execute_retrieval(
        self,
        state: AdaptiveRetrievalState,
        proposal: ActionProposal,
        started: float,
    ) -> ActionExecutionResult:
        backend = proposal.required_capability
        depth = int(
            proposal.requested_parameters.get(
                "depth", proposal.requested_resources.candidate_depth
            )
        )
        request = state.request
        config = request.capability(backend) if backend else None
        if config is None or not config.configuration_id:
            return self._failure_result(
                state,
                proposal,
                status="unavailable",
                attempted=False,
                invocation="known_not_invoked",
                category="capability_unavailable",
                stage="local_validation",
                message="Retrieval configuration is not available.",
            )
        backend_result = None
        backend_invocation_started = False
        try:
            if backend == "sparse":
                if self.sparse_store is None:
                    raise _NotInvoked("sparse store is not injected")
                backend_invocation_started = True
                result = self.sparse_store.retrieve(
                    RetrievalRequest(
                        query=request.original_query.text,
                        collection_id=request.collection_id,
                        top_k=depth,
                        configuration_id=config.configuration_id,
                        expected_index_identity=config.expected_index_identity,
                        query_policy_id="unicode_alnum_or_exact_dedup_v1",
                    )
                )
                backend_result = result
                incoming = self._from_retrieval_result(
                    result, state, proposal, "sparse", config.configuration_id
                )
                elapsed = result.elapsed_seconds
                embedding_calls: int | None = 0
                invocation: InvocationStatus = "not_applicable"
                physical_index = result.index_identity
            elif backend == "dense":
                if self.dense_index is None:
                    raise _NotInvoked("dense index manager is not injected")
                backend_invocation_started = True
                result = self.dense_index.retrieve(
                    RetrievalRequest(
                        query=request.original_query.text,
                        collection_id=request.collection_id,
                        top_k=depth,
                        configuration_id=config.configuration_id,
                        expected_index_identity=config.expected_index_identity,
                    )
                )
                backend_result = result
                incoming = self._from_retrieval_result(
                    result, state, proposal, "dense", config.configuration_id
                )
                elapsed = result.elapsed_seconds
                embedding_calls = 1
                invocation = "known_invoked"
                physical_index = result.index_identity
            elif backend == "hybrid":
                if self.hybrid_retriever is None:
                    raise _NotInvoked("hybrid retriever is not injected")
                fusion = HybridFusionConfiguration.model_validate(
                    proposal.requested_parameters["hybrid_fusion_configuration"]
                )
                fused_depth = int(proposal.requested_parameters["hybrid_fused_depth"])
                components = dict(config.component_configuration_ids)
                sparse_config = request.capability("sparse")
                dense_config = request.capability("dense")
                backend_invocation_started = True
                result = self.hybrid_retriever.retrieve(
                    HybridRetrievalRequest(
                        query=request.original_query.text,
                        collection_id=request.collection_id,
                        sparse_configuration_id=components["sparse"],
                        sparse_expected_index_identity=(
                            sparse_config.expected_index_identity
                            if sparse_config
                            else None
                        ),
                        dense_configuration_id=components["dense"],
                        dense_expected_index_identity=(
                            dense_config.expected_index_identity
                            if dense_config
                            else None
                        ),
                        fusion=fusion,
                        fused_depth=fused_depth,
                    )
                )
                if (
                    result.request.fusion != fusion
                    or result.request.fused_depth != fused_depth
                    or result.fusion_configuration_identity != fusion.configuration_id
                    or result.sparse_requested_depth != fusion.sparse_depth
                    or result.dense_requested_depth != fusion.dense_depth
                ):
                    raise ValueError(
                        "hybrid result configuration differs from the bound proposal"
                    )
                backend_result = result
                incoming = self._from_hybrid_result(
                    result, state, proposal, config.configuration_id
                )
                elapsed = result.timings.total_seconds
                embedding_calls = 1
                invocation = "known_invoked"
                physical_index = result.hybrid_retrieval_configuration_identity
            else:
                return self._failure_result(
                    state,
                    proposal,
                    status="unavailable",
                    attempted=False,
                    invocation="known_not_invoked",
                    category="unsupported_backend",
                    stage="local_validation",
                    message=f"Unsupported retrieval backend: {backend}.",
                )
        except _NotInvoked as error:
            return self._failure_result(
                state,
                proposal,
                status="unavailable",
                attempted=False,
                invocation="known_not_invoked",
                category="mechanism_unavailable",
                stage="local_validation",
                message=str(error),
            )
        except Exception as error:  # noqa: BLE001 - backend failures retain stage and measurements
            returned = backend_result is not None
            observed_depth = (
                len(backend_result.hits)
                if isinstance(backend_result, RetrievalResult)
                else backend_result.fused_returned_count
                if backend_result is not None
                else None
            )
            elapsed_observed = (
                backend_result.elapsed_seconds
                if isinstance(backend_result, RetrievalResult)
                else backend_result.timings.total_seconds
                if backend_result is not None
                else max(0.0, perf_counter() - started)
            )
            return self._failure_result(
                state,
                proposal,
                status="failed",
                attempted=True,
                invocation=(
                    "not_applicable"
                    if backend == "sparse"
                    else "known_invoked"
                    if backend_invocation_started
                    else "known_not_invoked"
                ),
                category="retrieval_execution_failed",
                stage="post_response_processing" if returned else "provider_invocation",
                message=str(error),
                observed=ResourceMeasurements(
                    retrieval_operations=(
                        (2 if backend == "hybrid" else 1)
                        if backend_invocation_started and backend != "hybrid"
                        else 2
                        if returned and backend == "hybrid"
                        else None
                    ),
                    candidate_depth=observed_depth,
                    embedding_operations=(
                        1
                        if returned and backend in {"dense", "hybrid"}
                        else None
                        if backend in {"dense", "hybrid"}
                        else 0
                    ),
                    elapsed_seconds=elapsed_observed,
                ),
            )

        _, summary = aggregate_candidates(
            state.candidates,
            incoming,
            canonical_state_identity=state.canonical_state_identity,
        )
        old_scope = state.assessment_scope
        by_evidence_id = {
            item.evidence_id: item
            for item in (
                *(old_scope.candidate_evidence if old_scope else ()),
                *_candidate_refs(state.candidates, incoming),
            )
        }
        refs = tuple(by_evidence_id[key] for key in sorted(by_evidence_id))
        scope = AssessmentScope(
            candidate_evidence=refs,
            selected_context_evidence_ids=(
                old_scope.selected_context_evidence_ids if old_scope else ()
            ),
            supplied_evidence_ids=old_scope.supplied_evidence_ids if old_scope else (),
            excluded_evidence_ids=old_scope.excluded_evidence_ids if old_scope else (),
            explicit_requirement_mappings=(
                old_scope.explicit_requirement_mappings if old_scope else {}
            ),
            canonical_state_identity=state.canonical_state_identity,
            retrieval_failures=old_scope.retrieval_failures if old_scope else (),
        )
        accounting = CandidateAccounting(
            requested_candidate_budget=proposal.requested_resources.candidate_depth,
            allocated_candidate_depth=proposal.requested_resources.candidate_depth,
            attempted_retrieval_depth=depth,
            returned_candidate_occurrences=len(incoming),
            unique_returned_candidates=summary.unique_returned_candidates,
            previously_seen_candidates=summary.previously_seen_candidates,
            newly_acquired_candidates=summary.newly_acquired_candidates,
            duplicate_candidate_occurrences=summary.duplicate_occurrences,
            retained_after_fusion=len(incoming) if backend == "hybrid" else None,
            unique_returned_documents=summary.unique_returned_documents,
            new_unique_documents=summary.new_unique_documents,
        )
        result = ActionExecutionResult(
            proposal=proposal,
            state_identity_before=state.state_identity,
            canonical_state_identity=state.canonical_state_identity,
            status="succeeded",
            attempted=True,
            provider_invocation_status=invocation,
            incoming_candidates=incoming,
            returned_candidate_order=tuple(
                candidate_order_key(item) for item in incoming
            ),
            candidate_accounting=accounting,
            assessment_scope=scope,
            requested_resources=proposal.requested_resources,
            observed_resources=ResourceMeasurements(
                retrieval_operations=2 if backend == "hybrid" else 1,
                candidate_depth=(
                    backend_result.sparse_requested_depth
                    + backend_result.dense_requested_depth
                    if backend == "hybrid"
                    else len(incoming)
                ),
                embedding_operations=embedding_calls,
                elapsed_seconds=elapsed,
            ),
            execution_provenance={
                "backend": backend,
                "configuration_id": config.configuration_id,
                "physical_index_identity": physical_index,
                "requested_depth": depth,
                "hybrid_fusion_configuration_id": (
                    backend_result.fusion_configuration_identity
                    if backend == "hybrid"
                    else None
                ),
                "hybrid_fused_depth": (
                    backend_result.fused_requested_depth
                    if backend == "hybrid"
                    else None
                ),
                "actual_returned_depth": len(incoming),
            },
            reassessment_required=summary.newly_acquired_candidates > 0,
        )
        return result

    def _from_retrieval_result(
        self,
        result: RetrievalResult,
        state: AdaptiveRetrievalState,
        proposal: ActionProposal,
        backend: Literal["dense", "sparse"],
        config_id: str,
    ) -> tuple[CandidateOccurrence, ...]:
        if result.request.query != state.request.original_query.text:
            raise ValueError("retriever returned a result for another query")
        if result.request.collection_id != state.request.collection_id:
            raise ValueError("retriever returned a result for another collection")
        if result.request.configuration_id != config_id:
            raise ValueError("retriever returned a result for another configuration")
        rows = []
        for hit in result.hits:
            occurrence = _occurrence_for_chunk(
                hit.chunk,
                self.authenticator.resolver,
                proposal=proposal,
                backend=backend,
                configuration_id=config_id,
                canonical_state_identity=state.canonical_state_identity,
                rank=hit.rank,
                raw_score=hit.score,
                score_semantics=hit.score_semantics,
            )
            if (
                occurrence.passage_reference is None
                or not self.authenticator.authenticate(
                    occurrence.passage_reference,
                    collection_id=state.request.collection_id,
                    expected_state_identity=state.canonical_state_identity,
                )
            ):
                raise ValueError(
                    "retrieval result contains unauthenticated canonical evidence"
                )
            rows.append(occurrence)
        if result.index_identity != (
            state.request.capability(backend).expected_index_identity
            or result.index_identity
        ):
            raise ValueError("retrieval result index identity is incompatible")
        return tuple(rows)

    def _from_hybrid_result(
        self,
        result,
        state: AdaptiveRetrievalState,
        proposal: ActionProposal,
        config_id: str,
    ) -> tuple[CandidateOccurrence, ...]:
        if (
            result.request.query != state.request.original_query.text
            or result.request.collection_id != state.request.collection_id
        ):
            raise ValueError("hybrid result query or collection is incompatible")
        rows = []
        for fused in result.ranked:
            if fused.level == "passage":
                revision = self.authenticator.resolver.get_revision(fused.revision_id)
                if fused.start_offset is None or fused.end_offset is None:
                    raise ValueError("hybrid passage lacks canonical offsets")
                span = CanonicalReferenceSpan.from_revision(
                    revision, fused.section_id, fused.start_offset, fused.end_offset
                )
                reference = CanonicalEvidenceReference(
                    evidence_id="pending",
                    span=span,
                    chunk_id=fused.identity,
                    provenance=f"hybrid:{config_id}:rank={fused.rank}",
                )
                reference = reference.model_copy(
                    update={"evidence_id": evidence_identity(reference)}
                )
                rows.append(
                    CandidateOccurrence(
                        canonical_state_identity=state.canonical_state_identity,
                        granularity="passage",
                        canonical_candidate_id=fused.identity,
                        canonical_document_id=fused.canonical_document_id,
                        revision_id=fused.revision_id,
                        passage_reference=reference,
                        origin=CandidateOrigin(
                            retrieval_action_id=proposal.action_id,
                            backend="hybrid",
                            configuration_id=config_id,
                            rank=fused.rank,
                            raw_score=fused.fused_score,
                            score_semantics=result.fused_score_semantics,
                        ),
                    )
                )
            else:
                rows.append(
                    CandidateOccurrence(
                        canonical_state_identity=state.canonical_state_identity,
                        granularity="document",
                        canonical_candidate_id=fused.canonical_document_id,
                        canonical_document_id=fused.canonical_document_id,
                        revision_id=fused.revision_id,
                        origin=CandidateOrigin(
                            retrieval_action_id=proposal.action_id,
                            backend="hybrid",
                            configuration_id=config_id,
                            rank=fused.rank,
                            raw_score=fused.fused_score,
                            score_semantics=result.fused_score_semantics,
                        ),
                    )
                )
        for row in rows:
            if (
                row.passage_reference is not None
                and not self.authenticator.authenticate(
                    row.passage_reference,
                    collection_id=state.request.collection_id,
                    expected_state_identity=state.canonical_state_identity,
                )
            ):
                raise ValueError(
                    "hybrid result contains unauthenticated canonical evidence"
                )
        for capability_name, observed_identity in (
            ("sparse", result.sparse_index_identity),
            ("dense", result.dense_index_identity),
        ):
            capability = state.request.capability(capability_name)
            if (
                capability is not None
                and capability.expected_index_identity is not None
                and capability.expected_index_identity != observed_identity
            ):
                raise ValueError(
                    f"hybrid {capability_name} index identity is incompatible"
                )
        return tuple(rows)

    def _execute_context(
        self, state: AdaptiveRetrievalState, proposal: ActionProposal, started: float
    ) -> ActionExecutionResult:
        if self.context_resolver is None or self.context_selection is None:
            return self._failure_result(
                state,
                proposal,
                status="unavailable",
                attempted=False,
                invocation="known_not_invoked",
                category="context_mechanism_unavailable",
                stage="local_validation",
                message="Canonical context resolver or selection configuration is not injected.",
            )
        return self._execute_context_body(state, proposal, started)

    def _execute_query_expansion(
        self, state: AdaptiveRetrievalState, proposal: ActionProposal, started: float
    ) -> ActionExecutionResult:
        if self.multi_query_retriever is None:
            return self._failure_result(
                state,
                proposal,
                status="unavailable",
                attempted=False,
                invocation="known_not_invoked",
                category="multi_query_unavailable",
                stage="local_validation",
                message="Existing multi-query retriever is not injected.",
            )
        backend = proposal.requested_parameters.get("backend")
        if backend not in {"dense", "sparse", "hybrid"}:
            return self._failure_result(
                state,
                proposal,
                status="unavailable",
                attempted=False,
                invocation="known_not_invoked",
                category="multi_query_backend_unavailable",
                stage="local_validation",
                message="No previously selected compatible retrieval backend is available.",
            )
        variant = next(
            item
            for item in state.request.accepted_query_variants
            if item.variant_id == proposal.transformation_id
        )
        depth = int(proposal.requested_parameters["multi_query_candidate_budget"])
        multi_request = make_multi_query_expansion_request(
            state,
            variant=variant,
            backend=backend,
            total_candidate_budget=depth,
        )
        try:
            result = self.multi_query_retriever.retrieve(multi_request)
            if result.status != "succeeded":
                return self._failure_result(
                    state,
                    proposal,
                    status="failed" if result.status == "failed" else "partial",
                    attempted=True,
                    invocation="unknown" if backend != "sparse" else "not_applicable",
                    category=(
                        result.failure.category
                        if result.failure
                        else "incomplete_multi_query"
                    ),
                    stage="provider_invocation",
                    message=(
                        result.failure.message
                        if result.failure
                        else "Multi-query execution was incomplete."
                    ),
                    observed=ResourceMeasurements(
                        retrieval_operations=multi_query_observed_backend_operation_count(
                            result
                        ),
                        candidate_depth=None,
                        embedding_operations=result.diagnostics.embedding_call_count,
                        elapsed_seconds=result.timings.total_execution_seconds,
                    ),
                )
            incoming: list[CandidateOccurrence] = []
            for candidate in result.candidates:
                if candidate.granularity == "passage" and candidate.winning_passage:
                    incoming.append(
                        _occurrence_for_chunk(
                            candidate.winning_passage.chunk,
                            self.authenticator.resolver,
                            proposal=proposal,
                            backend="query_expansion",
                            configuration_id=proposal.retrieval_configuration_id
                            or "multi-query",
                            canonical_state_identity=state.canonical_state_identity,
                            rank=candidate.rank,
                            raw_score=candidate.cross_query_score,
                            score_semantics=(
                                "multi_query_cross_query_fusion_score_higher_is_better_not_probability"
                            ),
                        )
                    )
            incoming_rows = tuple(incoming)
            _, summary = aggregate_candidates(
                state.candidates,
                incoming_rows,
                canonical_state_identity=state.canonical_state_identity,
            )
            observed_indices = {
                identity
                for execution in result.query_executions
                for identity in execution.physical_index_identities
            }
            for component_name in (
                ("sparse", "dense") if backend == "hybrid" else (backend,)
            ):
                component = state.request.capability(component_name)
                if (
                    component is not None
                    and component.expected_index_identity is not None
                    and component.expected_index_identity not in observed_indices
                ):
                    raise ValueError(
                        f"multi-query {component_name} index identity is incompatible"
                    )
            refs = _candidate_refs(state.candidates, incoming_rows)
            if any(
                row.passage_reference is not None
                and not self.authenticator.authenticate(
                    row.passage_reference,
                    collection_id=state.request.collection_id,
                    expected_state_identity=state.canonical_state_identity,
                )
                for row in incoming_rows
            ):
                raise ValueError("multi-query result contains unauthenticated evidence")
            scope = AssessmentScope(
                candidate_evidence=refs,
                canonical_state_identity=state.canonical_state_identity,
            )
            accounting = CandidateAccounting(
                requested_candidate_budget=proposal.requested_resources.candidate_depth,
                allocated_candidate_depth=proposal.requested_resources.candidate_depth,
                attempted_retrieval_depth=sum(
                    item.allocated_depth
                    for item in result.query_executions
                    if item.status == "succeeded"
                )
                * (2 if backend == "hybrid" else 1),
                returned_candidate_occurrences=len(incoming_rows),
                unique_returned_candidates=summary.unique_returned_candidates,
                previously_seen_candidates=summary.previously_seen_candidates,
                newly_acquired_candidates=summary.newly_acquired_candidates,
                duplicate_candidate_occurrences=summary.duplicate_occurrences,
                retained_after_fusion=len(result.candidates),
                unique_returned_documents=summary.unique_returned_documents,
                new_unique_documents=summary.new_unique_documents,
            )
            return ActionExecutionResult(
                proposal=proposal,
                state_identity_before=state.state_identity,
                canonical_state_identity=state.canonical_state_identity,
                status="succeeded",
                attempted=True,
                provider_invocation_status="known_invoked"
                if backend != "sparse"
                else "not_applicable",
                incoming_candidates=incoming_rows,
                returned_candidate_order=tuple(
                    candidate_order_key(item) for item in incoming_rows
                ),
                candidate_accounting=accounting,
                assessment_scope=scope,
                requested_resources=proposal.requested_resources,
                observed_resources=ResourceMeasurements(
                    retrieval_operations=multi_query_observed_backend_operation_count(
                        result
                    ),
                    candidate_depth=(
                        sum(item.allocated_depth for item in result.query_executions)
                        * (2 if backend == "hybrid" else 1)
                    ),
                    embedding_operations=result.diagnostics.embedding_call_count,
                    elapsed_seconds=result.timings.total_execution_seconds,
                ),
                execution_provenance={
                    "multi_query_result_identity": result.result_identity,
                    "requested_total_budget": depth,
                    "allocated_stream_depths": [
                        item.allocated_depth for item in result.query_executions
                    ],
                    "attempted_streams": [
                        item.query.query_identity
                        for item in result.query_executions
                        if item.status == "succeeded"
                    ],
                    "final_fused_depth": len(result.candidates),
                    "backend": backend,
                    "backend_canonical_state_identity": result.canonical_state_identity,
                },
                reassessment_required=summary.newly_acquired_candidates > 0,
            )
        except Exception as error:  # noqa: BLE001 - preserve multi-query failure as typed result
            return self._failure_result(
                state,
                proposal,
                status="failed",
                attempted=True,
                invocation="unknown" if backend != "sparse" else "not_applicable",
                category="multi_query_execution_failed",
                stage="provider_invocation",
                message=str(error),
                observed=ResourceMeasurements(
                    retrieval_operations=None,
                    candidate_depth=None,
                    embedding_operations=None if backend != "sparse" else 0,
                    elapsed_seconds=max(0.0, perf_counter() - started),
                ),
            )

    def _execute_context_body(
        self, state: AdaptiveRetrievalState, proposal: ActionProposal, started: float
    ) -> ActionExecutionResult:
        try:
            children = self._context_children(state)
            if proposal.action_type == "expand_canonical_context":
                if self.context_expansion is None:
                    raise ValueError(
                        "no canonical context expansion configuration is injected"
                    )
                config = self.context_expansion
                target_ids = set(proposal.requested_parameters.get("evidence_ids", ()))
                target_chunk_ids = {
                    aggregate.candidate.canonical_candidate_id
                    for aggregate in state.candidates
                    if (reference := aggregate.candidate.passage_reference) is not None
                    and reference.evidence_id in target_ids
                }
                children = tuple(
                    item
                    for item in children
                    if not target_ids or item.chunk_id in target_chunk_ids
                )
            else:
                config = ContextExpansionConfig(strategy="child_only")
            if not children:
                raise ValueError(
                    "no compatible passage candidates are available for context"
                )
            if proposal.requested_resources.context_characters < 1:
                raise ValueError("context action has no allocated context budget")
            if (
                self.context_selection.budget
                > proposal.requested_resources.context_characters
            ):
                raise ValueError("context selection budget exceeds action allocation")
            expanded = expand_ranked_children(children, self.context_resolver, config)
            if expanded.diagnostics.failed_expansions:
                raise ValueError("one or more canonical context expansions failed")
            selected = select_context(
                expanded.results, self.context_selection, self.context_resolver
            )
            if selected.status != "succeeded":
                raise ValueError(selected.failure_code or "context selection failed")
            refs = tuple(
                CanonicalEvidenceReference(
                    evidence_id=evidence_identity(
                        CanonicalEvidenceReference(
                            evidence_id="pending",
                            span=item.span,
                            chunk_id=item.child.chunk_id,
                            provenance=f"canonical_chunk:{item.child.chunk_id}",
                        )
                    ),
                    span=item.span,
                    chunk_id=item.child.chunk_id,
                    provenance=f"canonical_chunk:{item.child.chunk_id}",
                )
                for item in selected.selected_candidates
                if item.span is not None
            )
            context = ContextState(
                canonical_state_identity=state.canonical_state_identity,
                evidence_references=refs,
                excluded_evidence_ids=tuple(
                    item.evidence_id
                    for item in (
                        state.assessment_scope.candidate_evidence
                        if state.assessment_scope
                        else ()
                    )
                    if item.evidence_id not in {ref.evidence_id for ref in refs}
                ),
                selection_configuration_identity=selected.configuration_identity,
                expansion_configuration_identity=expanded.configuration_identity,
                actual_characters=selected.canonical_content_characters,
                authentication_status="authenticated",
            )
            current_refs = _candidate_refs(state.candidates, ())
            scope = AssessmentScope(
                candidate_evidence=tuple(
                    {item.evidence_id: item for item in (*current_refs, *refs)}.values()
                ),
                selected_context_evidence_ids=tuple(item.evidence_id for item in refs),
                supplied_evidence_ids=tuple(item.evidence_id for item in refs),
                excluded_evidence_ids=context.excluded_evidence_ids,
                explicit_requirement_mappings=(
                    state.assessment_scope.explicit_requirement_mappings
                    if state.assessment_scope
                    else {}
                ),
                canonical_state_identity=state.canonical_state_identity,
                retrieval_failures=(
                    state.assessment_scope.retrieval_failures
                    if state.assessment_scope
                    else ()
                ),
            )
            for ref in refs:
                if not self.authenticator.authenticate(
                    ref,
                    collection_id=state.request.collection_id,
                    expected_state_identity=state.canonical_state_identity,
                ):
                    raise ValueError("expanded context failed canonical authentication")
            return ActionExecutionResult(
                proposal=proposal,
                state_identity_before=state.state_identity,
                canonical_state_identity=state.canonical_state_identity,
                status="succeeded",
                attempted=True,
                provider_invocation_status="not_applicable",
                context=context,
                assessment_scope=scope,
                requested_resources=proposal.requested_resources,
                observed_resources=ResourceMeasurements(
                    retrieval_operations=0,
                    context_characters=selected.serialized_characters,
                    elapsed_seconds=max(0.0, perf_counter() - started),
                ),
                execution_provenance={
                    "expansion_configuration": expanded.configuration_identity,
                    "selection_configuration": selected.configuration_identity,
                    "selected_candidates": selected.selected_candidate_count,
                    "serialized_characters": selected.serialized_characters,
                },
                reassessment_required=True,
            )
        except Exception as error:  # noqa: BLE001 - context failures retain explicit stage
            return self._failure_result(
                state,
                proposal,
                status="failed",
                attempted=True,
                invocation="not_applicable",
                category="context_execution_failed",
                stage="post_response_processing",
                message=str(error),
                observed=ResourceMeasurements(
                    retrieval_operations=0,
                    context_characters=None,
                    elapsed_seconds=max(0.0, perf_counter() - started),
                ),
            )

    def _context_children(
        self, state: AdaptiveRetrievalState
    ) -> tuple[ContextChildReference, ...]:
        rows = []
        for aggregate in state.candidates:
            candidate = aggregate.candidate
            ref = candidate.passage_reference
            if ref is None:
                continue
            origin = candidate.origin
            chunk = self.authenticator.resolver.get_chunk(
                candidate.canonical_candidate_id
            )
            rows.append(
                ContextChildReference(
                    chunk_id=candidate.canonical_candidate_id,
                    document_id=candidate.canonical_document_id,
                    revision_id=candidate.revision_id,
                    section_id=ref.span.section_id,
                    start_offset=ref.span.start_offset,
                    end_offset=ref.span.end_offset,
                    text_sha256=ref.span.text_sha256,
                    chunking_configuration_id=chunk.chunking_config_id,
                    original_rank=origin.rank,
                    ranking_rank=origin.rank,
                    retrieval_configuration_id=origin.configuration_id,
                )
            )
        return tuple(rows)

    def _execute_reassessment(
        self, state: AdaptiveRetrievalState, proposal: ActionProposal, started: float
    ) -> ActionExecutionResult:
        if self.coverage_assessor is None:
            return self._failure_result(
                state,
                proposal,
                status="unavailable",
                attempted=False,
                invocation="known_not_invoked",
                category="assessment_unavailable",
                stage="assessment",
                message="No coverage assessor is injected.",
            )
        refs = _candidate_refs(state.candidates, ())
        context_refs = state.context.evidence_references if state.context else ()
        all_refs = tuple(
            {item.evidence_id: item for item in (*refs, *context_refs)}.values()
        )
        selected_ids = tuple(item.evidence_id for item in context_refs)
        supplied_ids = selected_ids
        scope = AssessmentScope(
            candidate_evidence=all_refs,
            selected_context_evidence_ids=selected_ids,
            supplied_evidence_ids=supplied_ids,
            excluded_evidence_ids=state.context.excluded_evidence_ids
            if state.context
            else (),
            explicit_requirement_mappings=(
                state.assessment_scope.explicit_requirement_mappings
                if state.assessment_scope
                else {}
            ),
            canonical_state_identity=state.canonical_state_identity,
            retrieval_failures=state.assessment_scope.retrieval_failures
            if state.assessment_scope
            else (),
        )
        assessment_invocation_started = False
        try:
            for reference in scope.candidate_evidence:
                if not self.authenticator.authenticate(
                    reference,
                    collection_id=state.request.collection_id,
                    expected_state_identity=state.canonical_state_identity,
                ):
                    raise ValueError(
                        "assessment evidence failed canonical authentication"
                    )
            assessment_input = AssessmentInput(
                original_query=state.request.original_query,
                requirement_set=state.request.resolved_requirement_set,
                scope=scope,
            )
            validated_input = validate_assessment_input(
                assessment_input,
                _ScopeResolver(
                    scope.candidate_evidence,
                    state.canonical_state_identity,
                    self.authenticator,
                    state.request.collection_id,
                ),
            )
            assessment_invocation_started = True
            coverage = self.coverage_assessor.assess(validated_input)
            assessment_configuration = state.request.assessment_configuration
            if (
                coverage.assessor_id != assessment_configuration.assessor_id
                or coverage.policy_version != assessment_configuration.policy_version
            ):
                raise ValueError(
                    "coverage assessor identity or policy differs from the requested assessment configuration"
                )
            if (
                any(
                    item.basis == "injected_semantic_assessment"
                    for item in coverage.assessments
                )
                and not assessment_configuration.semantic_assessment_permitted
            ):
                raise ValueError(
                    "semantic assessment was not permitted by the adaptive request"
                )
            coverage = validate_assessment_result(validated_input, coverage)
            sufficiency = evaluate_sufficiency(
                state.request.resolved_requirement_set, coverage
            )
            return ActionExecutionResult(
                proposal=proposal,
                state_identity_before=state.state_identity,
                canonical_state_identity=state.canonical_state_identity,
                status="succeeded",
                attempted=True,
                provider_invocation_status="not_applicable",
                assessment_scope=scope,
                coverage_assessment=coverage,
                sufficiency_assessment=sufficiency,
                requested_resources=proposal.requested_resources,
                observed_resources=ResourceMeasurements(
                    generation_operations=coverage.resources.invocations,
                    elapsed_seconds=(
                        coverage.resources.elapsed_seconds
                        if coverage.resources.elapsed_seconds is not None
                        else max(0.0, perf_counter() - started)
                    ),
                ),
                execution_provenance={
                    "assessor_id": coverage.assessor_id,
                    "policy_version": coverage.policy_version,
                    "assessment_id": coverage.assessment_id,
                },
                reassessment_required=False,
            )
        except Exception as error:  # noqa: BLE001 - assessment errors remain explicit
            return self._failure_result(
                state,
                proposal,
                status="failed",
                attempted=True,
                invocation=(
                    "unknown" if assessment_invocation_started else "known_not_invoked"
                ),
                category=(
                    "assessment_execution_failed"
                    if assessment_invocation_started
                    else "assessment_preparation_failed"
                ),
                stage=(
                    "assessment"
                    if assessment_invocation_started
                    else "local_validation"
                ),
                message=str(error),
                observed=ResourceMeasurements(
                    generation_operations=(
                        None if assessment_invocation_started else 0
                    ),
                    elapsed_seconds=max(0.0, perf_counter() - started),
                ),
            )

    def _failure_result(
        self,
        state: AdaptiveRetrievalState,
        proposal: ActionProposal,
        *,
        status: ExecutionStatus,
        attempted: bool,
        invocation: InvocationStatus,
        category: str,
        stage: FailureStage,
        message: str,
        observed: ResourceMeasurements | None = None,
    ) -> ActionExecutionResult:
        return ActionExecutionResult(
            proposal=proposal,
            state_identity_before=state.state_identity,
            canonical_state_identity=state.canonical_state_identity,
            status=status,
            attempted=attempted,
            provider_invocation_status=invocation,
            requested_resources=proposal.requested_resources,
            observed_resources=observed,
            failure=ExecutionFailure(
                category=category,
                stage=stage,
                message=message,
                provider_invocation_status=invocation,
            ),
        )


class _NotInvoked(RuntimeError):
    pass


class _ScopeResolver:
    def __init__(self, references, state_identity, authenticator, collection_id):
        self.references = {item.evidence_id: item for item in references}
        self.canonical_state_identity = state_identity
        self.authenticator = authenticator
        self.collection_id = collection_id

    def resolve(self, evidence_id: str) -> CanonicalEvidenceReference:
        reference = self.references[evidence_id]
        if not self.authenticator.authenticate(
            reference,
            collection_id=self.collection_id,
            expected_state_identity=self.canonical_state_identity,
        ):
            raise KeyError(evidence_id)
        return reference


def apply_execution_result(
    state: AdaptiveRetrievalState, result: ActionExecutionResult
) -> AdaptiveRetrievalState:
    """Apply one result once and return the validated next state."""
    if result.state_identity_before != state.state_identity:
        raise ValueError("execution result was produced for a stale adaptive state")
    if result.canonical_state_identity != state.canonical_state_identity:
        raise ValueError("execution result canonical state is incompatible")
    if any(
        item.execution_result_id == result.result_identity
        for item in state.action_history
    ):
        raise ValueError("execution result was already applied")
    history_status = (
        result.status
        if result.status in {"rejected", "unavailable", "incompatible"}
        else "not_attempted"
        if not result.attempted
        else result.status
        if result.status in {"succeeded", "partial", "failed"}
        else "unknown"
    )
    history = ActionHistoryEntry(
        proposal=result.proposal,
        status=history_status,
        provider_invocation_status=result.provider_invocation_status,
        requested_resources=result.requested_resources,
        observed_resources=result.observed_resources,
        candidate_accounting=result.candidate_accounting,
        returned_candidate_order=result.returned_candidate_order,
        ordering_changed=result.ordering_changed,
        execution_result_id=result.result_identity,
        execution_provenance=dict(result.execution_provenance),
        failure_category=result.failure.category if result.failure else None,
        failure_message=result.failure.message if result.failure else None,
    )
    if not result.attempted:
        next_state = state.model_copy(
            update={"action_history": (*state.action_history, history)}
        )
    else:
        next_state = record_action_result(
            state,
            history_entry=history,
            incoming_candidates=result.incoming_candidates,
            candidate_order=result.returned_candidate_order or None,
            context=result.context,
            assessment_scope=result.assessment_scope,
            coverage_assessment=result.coverage_assessment,
            sufficiency_assessment=result.sufficiency_assessment,
        )
    retrieval_action = result.proposal.action_type in {
        "initial_retrieval",
        "increase_depth",
        "sparse_retrieval",
        "hybrid_retrieval",
        "query_expansion",
        "supplied_decomposition",
    }
    if result.status == "failed" and retrieval_action:
        failure_gap = RetrievalGap(
            category="retrieval_failure",
            reason=(
                result.failure.message
                if result.failure
                else "A retrieval action failed without a detailed failure message."
            ),
            requirement_ids=result.proposal.target_requirement_ids,
        )
        next_state = next_state.model_copy(
            update={
                "gaps": tuple(
                    item
                    for item in next_state.gaps
                    if item.category != "retrieval_failure"
                )
                + (failure_gap,)
            }
        )
    elif result.status == "succeeded" and retrieval_action:
        next_state = next_state.model_copy(
            update={
                "gaps": tuple(
                    item
                    for item in next_state.gaps
                    if item.category != "retrieval_failure"
                )
            }
        )
    progress = assess_progress(
        state,
        next_state,
        retrieval_failure_recovered=(
            result.status == "succeeded"
            and any(item.status == "failed" for item in state.action_history)
        ),
    )
    history = history.model_copy(update={"progress": progress})
    return next_state.model_copy(
        update={
            "action_history": (*next_state.action_history[:-1], history),
            "progress_history": (*next_state.progress_history, progress),
        }
    )


def execute_and_apply(
    executor: AdaptiveRetrievalExecutor,
    state: AdaptiveRetrievalState,
    proposal: ActionProposal,
) -> tuple[ActionExecutionResult, AdaptiveRetrievalState]:
    result = executor.execute(state, proposal)
    return result, apply_execution_result(state, result)
