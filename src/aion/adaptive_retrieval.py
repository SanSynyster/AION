"""Serializable adaptive retrieval contracts and deterministic next-step policy.

This module proposes actions only. It does not invoke retrieval, models, graph
orchestration, corpus mutation, or external services.
"""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    model_serializer,
    model_validator,
)

from aion.evidence_coverage import (
    AssessmentInput,
    AssessmentScope,
    CanonicalEvidenceReference,
    CoverageAssessmentResult,
    EvidenceRequirementSet,
    SufficiencyAssessment,
    evaluate_sufficiency,
)
from aion.query_understanding import OriginalQuery, QueryUnderstandingResult
from aion.retrieval.corpus import Identity
from aion.retrieval.decomposition import DecompositionPlan
from aion.retrieval.hybrid import HybridFusionConfiguration
from aion.retrieval.multi_query import (
    EqualTotalCandidateBudget,
    GeneratedQueryVariant,
    MultiQueryRetrievalRequest,
)

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

CapabilityName = Literal[
    "dense",
    "sparse",
    "hybrid",
    "reranker",
    "context_expansion",
    "context_selection",
    "query_expansion",
    "decomposition",
]
CapabilityStatus = Literal[
    "available", "disabled_by_caller", "unavailable", "incompatible", "exhausted"
]
ActionType = Literal[
    "initial_retrieval",
    "increase_depth",
    "sparse_retrieval",
    "hybrid_retrieval",
    "rerank_candidates",
    "expand_canonical_context",
    "select_context",
    "query_expansion",
    "supplied_decomposition",
    "reassess_evidence",
]
TerminalOutcome = Literal[
    "sufficient_evidence",
    "clarification_required",
    "insufficient_evidence",
    "assessment_unavailable",
    "budget_exhausted",
    "no_meaningful_progress",
    "unrecoverable_retrieval_failure",
    "unsupported_request",
    "invalid_or_incompatible_state",
    "resource_state_unknown",
]
ProviderInvocationStatus = Literal[
    "known_invoked", "known_not_invoked", "unknown", "not_applicable"
]


def _stable_id(prefix: str, payload: object) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(encoded).hexdigest()}"


class CapabilityConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    capability: CapabilityName
    status: CapabilityStatus
    configuration_id: NonEmpty | None = None
    component_configuration_ids: tuple[tuple[NonEmpty, NonEmpty], ...] = ()
    hybrid_fusion_configuration: HybridFusionConfiguration | None = None
    hybrid_fused_depth: int | None = Field(default=None, ge=1, le=1000)
    index_identity: NonEmpty | None = None
    expected_index_identity: NonEmpty | None = None
    reason: NonEmpty | None = None

    @model_validator(mode="after")
    def configuration_matches_status(self):
        component_names = [name for name, _ in self.component_configuration_ids]
        if len(component_names) != len(set(component_names)):
            raise ValueError("component retrieval configurations must be unique")
        if self.status == "available" and not self.configuration_id:
            raise ValueError("available capability needs a configuration identity")
        if self.status == "available" and self.capability == "hybrid":
            components = dict(self.component_configuration_ids)
            if set(components) != {"sparse", "dense"}:
                raise ValueError(
                    "available hybrid capability needs sparse and dense configuration identities"
                )
            if (
                self.hybrid_fusion_configuration is None
                or self.hybrid_fused_depth is None
            ):
                raise ValueError(
                    "available hybrid capability needs a bound fusion configuration and fused depth"
                )
        elif (
            self.hybrid_fusion_configuration is not None
            or self.hybrid_fused_depth is not None
        ):
            raise ValueError(
                "hybrid fusion settings are valid only for a hybrid capability"
            )
        if (
            self.status == "available"
            and self.expected_index_identity
            and self.index_identity
            and self.expected_index_identity != self.index_identity
        ):
            raise ValueError("available capability index identity is incompatible")
        if self.status != "available" and not self.reason:
            raise ValueError("unavailable capability needs a reason")
        return self


class RetrievalResourceLimits(BaseModel):
    """Explicit local bounds; a nullable elapsed limit is unenforced."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    retrieval_operations: int = Field(default=4, ge=1, le=100)
    corrective_iterations: int = Field(default=3, ge=0, le=20)
    cumulative_candidate_depth: int = Field(default=100, ge=1, le=100_000)
    embedding_operations: int = Field(default=4, ge=0, le=100)
    generation_operations: int = Field(default=0, ge=0, le=100)
    reranking_operations: int = Field(default=1, ge=0, le=100)
    context_characters: int = Field(default=6_000, ge=0, le=1_000_000)
    elapsed_seconds: float | None = Field(default=900.0, gt=0, le=86_400)


class AssessmentConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    assessor_id: NonEmpty = "aion_structural_coverage_v1"
    policy_version: NonEmpty = "structural_coverage_policy_v1"
    semantic_assessment_permitted: bool = False


class ClarificationNeed(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    target_id: NonEmpty
    affected_requirement_ids: tuple[NonEmpty, ...] = ()
    missing_user_information: NonEmpty
    why_it_changes_retrieval: NonEmpty
    clarification_text: NonEmpty
    material: bool = True
    user_resolvable: bool = True


class AdaptiveRetrievalRequest(BaseModel):
    """Serializable request; runtime provider/index objects are injected later."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    original_query: OriginalQuery
    requirement_set: EvidenceRequirementSet | None = None
    query_analysis: QueryUnderstandingResult | None = None
    collection_id: Identity
    retrieval_scope: NonEmpty = "selected_collection"
    evidence_authentication_mode: Literal["operational", "offline_fixture"] = (
        "operational"
    )
    expected_canonical_state_identity: NonEmpty | None = None
    capabilities: tuple[CapabilityConfiguration, ...] = ()
    caller_initial_strategy: Literal["automatic", "dense", "sparse", "hybrid"] = (
        "automatic"
    )
    allow_strategy_fallback: bool = False
    permitted_corrective_capabilities: tuple[CapabilityName, ...] = ()
    resource_limits: RetrievalResourceLimits = Field(
        default_factory=RetrievalResourceLimits
    )
    assessment_configuration: AssessmentConfiguration = Field(
        default_factory=AssessmentConfiguration
    )
    accepted_query_variants: tuple[GeneratedQueryVariant, ...] = ()
    supplied_decomposition: DecompositionPlan | None = None
    clarification_needs: tuple[ClarificationNeed, ...] = ()
    request_id: NonEmpty | None = None

    @model_validator(mode="after")
    def validate_compatibility(self):
        if self.requirement_set is None and self.query_analysis is None:
            raise ValueError("request needs a requirement set or query analysis")
        if self.requirement_set is not None and (
            self.requirement_set.query_id != self.original_query.query_id
            or self.requirement_set.exact_input_id != self.original_query.exact_input_id
        ):
            raise ValueError("requirement set is bound to an incompatible exact query")
        if self.query_analysis is not None and (
            self.query_analysis.original_query.query_id != self.original_query.query_id
            or self.query_analysis.original_query.exact_input_id
            != self.original_query.exact_input_id
        ):
            raise ValueError("query analysis is bound to an incompatible exact query")
        capability_names = [item.capability for item in self.capabilities]
        if len(capability_names) != len(set(capability_names)):
            raise ValueError("capability declarations must be unique")
        if len(self.permitted_corrective_capabilities) != len(
            set(self.permitted_corrective_capabilities)
        ):
            raise ValueError("permitted corrective capabilities must be unique")
        for variant in self.accepted_query_variants:
            if (
                variant.parent_query_id != self.original_query.query_id
                or variant.parent_exact_input_id != self.original_query.exact_input_id
            ):
                raise ValueError(
                    "accepted query variant belongs to an incompatible exact query"
                )
        variant_ids = [item.variant_id for item in self.accepted_query_variants]
        if len(variant_ids) != len(set(variant_ids)):
            raise ValueError("accepted query variant identities must be unique")
        if self.supplied_decomposition is not None:
            plan = self.supplied_decomposition
            if plan.identity_version != "decomposition_plan_v2":
                raise ValueError(
                    "operational supplied decomposition requires plan identity v2"
                )
            if (
                plan.original_query_id != self.original_query.query_id
                or plan.original_exact_input_id != self.original_query.exact_input_id
            ):
                raise ValueError(
                    "decomposition plan is bound to an incompatible exact query"
                )
        known_requirement_ids = {
            item.requirement_id for item in self.resolved_requirement_set.requirements
        }
        for need in self.clarification_needs:
            if set(need.affected_requirement_ids) - known_requirement_ids:
                raise ValueError(
                    "clarification target references an unknown requirement"
                )
        expected = _stable_id(
            "adaptive_request",
            self.model_dump(mode="json", exclude={"request_id"}),
        )
        if self.request_id is not None and self.request_id != expected:
            raise ValueError("adaptive request identity mismatch")
        object.__setattr__(self, "request_id", expected)
        return self

    @property
    def resolved_requirement_set(self) -> EvidenceRequirementSet:
        if self.requirement_set is not None:
            return self.requirement_set
        assert self.query_analysis is not None
        interpretation = self.query_analysis.interpretation
        entries = tuple(
            {
                "requirement": requirement,
                "required": True,
                "requiredness_source": "compatibility_default",
                "provenance": "adapted_query_analysis",
            }
            for requirement in (
                interpretation.evidence_requirements if interpretation else ()
            )
        )
        completeness = (
            "possibly_incomplete"
            if self.query_analysis.status != "model_failed"
            and interpretation is not None
            else "unavailable"
        )
        return EvidenceRequirementSet(
            original_query=self.original_query,
            requirements=tuple(entries),
            provenance="adapted_query_analysis"
            if entries
            else "unavailable_or_unverified",
            completeness=completeness,
        )

    def capability(self, name: CapabilityName) -> CapabilityConfiguration | None:
        return next(
            (item for item in self.capabilities if item.capability == name), None
        )


class CandidateOrigin(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    retrieval_action_id: NonEmpty
    backend: Literal["dense", "sparse", "hybrid", "query_expansion", "decomposition"]
    configuration_id: NonEmpty
    rank: int = Field(ge=1)
    raw_score: FiniteFloat | None = None
    score_semantics: NonEmpty | None = None

    @model_validator(mode="after")
    def score_has_semantics(self):
        if (self.raw_score is None) != (self.score_semantics is None):
            raise ValueError("raw candidate scores require their score semantics")
        return self


class CandidateOccurrence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    canonical_state_identity: NonEmpty
    granularity: Literal["document", "passage"]
    canonical_candidate_id: NonEmpty
    canonical_document_id: Identity
    revision_id: Identity
    passage_reference: CanonicalEvidenceReference | None = None
    origin: CandidateOrigin

    @model_validator(mode="after")
    def granularity_matches_reference(self):
        if self.granularity == "document":
            if self.passage_reference is not None:
                raise ValueError("document candidate cannot carry a passage reference")
            if self.canonical_candidate_id != self.canonical_document_id:
                raise ValueError(
                    "document candidate identity must be its canonical document ID"
                )
        if self.granularity == "passage":
            if self.passage_reference is None:
                raise ValueError(
                    "passage candidate requires canonical passage reference"
                )
            span = self.passage_reference.span
            if (span.document_id, span.revision_id) != (
                self.canonical_document_id,
                self.revision_id,
            ):
                raise ValueError(
                    "passage reference document or revision is incompatible"
                )
            expected_id = (
                self.passage_reference.chunk_id or self.passage_reference.evidence_id
            )
            if self.canonical_candidate_id != expected_id:
                raise ValueError(
                    "passage candidate identity must match its canonical chunk or evidence ID"
                )
        return self

    @property
    def identity_key(self) -> tuple[str, str]:
        return self.granularity, self.canonical_candidate_id


class CandidateAggregate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    canonical_state_identity: NonEmpty
    candidate: CandidateOccurrence
    origins: tuple[CandidateOrigin, ...]

    @model_validator(mode="after")
    def aggregate_integrity(self):
        if self.candidate.canonical_state_identity != self.canonical_state_identity:
            raise ValueError("candidate and aggregate canonical states differ")
        if not self.origins:
            raise ValueError("candidate aggregate needs at least one origin")
        if len(set(self.origins)) != len(self.origins):
            raise ValueError("candidate origins must be unique")
        return self


class CandidateAggregationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    returned_occurrences: int = Field(ge=0)
    unique_returned_candidates: int = Field(ge=0)
    previously_seen_candidates: int = Field(ge=0)
    newly_acquired_candidates: int = Field(ge=0)
    duplicate_occurrences: int = Field(ge=0)
    unique_returned_documents: int = Field(ge=0)
    new_unique_documents: int = Field(ge=0)

    @model_validator(mode="after")
    def counts_reconcile(self):
        if (
            self.previously_seen_candidates + self.newly_acquired_candidates
            != self.unique_returned_candidates
        ):
            raise ValueError("candidate accounting unique counts do not reconcile")
        if (
            self.unique_returned_candidates + self.duplicate_occurrences
            != self.returned_occurrences
        ):
            raise ValueError("candidate occurrence counts do not reconcile")
        if self.unique_returned_documents > self.unique_returned_candidates:
            raise ValueError(
                "unique document count cannot exceed unique candidate count"
            )
        return self


class CandidateAccounting(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requested_candidate_budget: int = Field(ge=0)
    allocated_candidate_depth: int = Field(ge=0)
    attempted_retrieval_depth: int | None = Field(default=None, ge=0)
    returned_candidate_occurrences: int = Field(ge=0)
    unique_returned_candidates: int = Field(ge=0)
    previously_seen_candidates: int = Field(ge=0)
    newly_acquired_candidates: int = Field(ge=0)
    duplicate_candidate_occurrences: int = Field(ge=0)
    retained_after_fusion: int | None = Field(default=None, ge=0)
    retained_after_reranking: int | None = Field(default=None, ge=0)
    selected_context_candidates: int = Field(default=0, ge=0)
    unique_returned_documents: int = Field(default=0, ge=0)
    new_unique_documents: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def counts_reconcile(self):
        if self.allocated_candidate_depth > self.requested_candidate_budget:
            raise ValueError("allocated depth cannot exceed requested candidate budget")
        if (
            self.attempted_retrieval_depth is not None
            and self.attempted_retrieval_depth > self.allocated_candidate_depth
        ):
            raise ValueError("attempted depth cannot exceed allocated depth")
        if (
            self.previously_seen_candidates + self.newly_acquired_candidates
            != self.unique_returned_candidates
        ):
            raise ValueError("candidate unique counts do not reconcile")
        if (
            self.unique_returned_candidates + self.duplicate_candidate_occurrences
            != self.returned_candidate_occurrences
        ):
            raise ValueError("candidate occurrence counts do not reconcile")
        return self


class ContextState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    canonical_state_identity: NonEmpty
    evidence_references: tuple[CanonicalEvidenceReference, ...] = ()
    excluded_evidence_ids: tuple[NonEmpty, ...] = ()
    selection_configuration_identity: NonEmpty | None = None
    expansion_configuration_identity: NonEmpty | None = None
    actual_characters: int | None = Field(default=None, ge=0)
    authentication_status: Literal[
        "unverified", "authenticated", "invalid", "incompatible"
    ] = "unverified"

    @model_validator(mode="after")
    def unique_context(self):
        ids = [item.evidence_id for item in self.evidence_references]
        if len(ids) != len(set(ids)):
            raise ValueError("context evidence IDs must be unique")
        if set(ids) & set(self.excluded_evidence_ids):
            raise ValueError("context evidence cannot be both selected and excluded")
        return self

    @property
    def authenticated(self) -> bool:
        return self.authentication_status == "authenticated"


class ResourceAllocation(BaseModel):
    """Requested upper bounds; retrieval_operations counts backend invocations.

    Top-level controller actions are represented by action history. A hybrid
    controller action can therefore allocate two retrieval operations.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    retrieval_operations: int = Field(default=0, ge=0)
    candidate_depth: int = Field(default=0, ge=0)
    embedding_operations: int = Field(default=0, ge=0)
    generation_operations: int = Field(default=0, ge=0)
    reranking_operations: int = Field(default=0, ge=0)
    context_characters: int = Field(default=0, ge=0)


class ResourceMeasurements(BaseModel):
    """Observed measurements; None means unavailable, never zero by inference."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    retrieval_operations: int | None = Field(default=None, ge=0)
    candidate_depth: int | None = Field(default=None, ge=0)
    embedding_operations: int | None = Field(default=None, ge=0)
    generation_operations: int | None = Field(default=None, ge=0)
    reranking_operations: int | None = Field(default=None, ge=0)
    context_characters: int | None = Field(default=None, ge=0)
    elapsed_seconds: float | None = Field(default=None, ge=0)


class ResourceState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requested: ResourceAllocation = Field(default_factory=ResourceAllocation)
    consumed: ResourceMeasurements = Field(
        default_factory=lambda: ResourceMeasurements(
            retrieval_operations=0,
            candidate_depth=0,
            embedding_operations=0,
            generation_operations=0,
            reranking_operations=0,
            context_characters=0,
            elapsed_seconds=0.0,
        )
    )

    def remaining(self, limit: float | None, resource: str) -> int | float | None:
        if limit is None:
            return None
        consumed = getattr(self.consumed, resource)
        if resource == "candidate_depth" and consumed is None:
            # Candidate depth limits bound requested allocation. An attempted
            # backend may leave actual returned depth unknown, but the reserved
            # request is still a known finite budget charge.
            consumed = self.requested.candidate_depth
        if consumed is None:
            return None
        if resource == "candidate_depth":
            consumed = max(consumed, self.requested.candidate_depth)
        return max(0, limit - consumed)


class RetrievalGap(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    category: Literal[
        "context_omission",
        "surrounding_context_needed",
        "candidate_depth_limited",
        "exact_lexical_constraint",
        "ranking_limitation",
        "complementary_retrieval_needed",
        "accepted_expansion_targets_gap",
        "supplied_decomposition_targets_gap",
        "material_user_ambiguity",
        "semantic_assessment_unavailable",
        "retrieval_failure",
        "unsupported_scope",
    ]
    reason: NonEmpty
    requirement_ids: tuple[NonEmpty, ...] = ()
    evidence_ids: tuple[NonEmpty, ...] = ()
    user_resolvable: bool = False


class ProgressObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    structural: Literal["observed", "none", "unavailable"] = "none"
    semantic: Literal["observed", "none", "unavailable"] = "unavailable"
    dimensions: tuple[
        Literal[
            "new_canonical_candidates",
            "new_unique_documents",
            "new_evidence_spans",
            "candidate_order_changed",
            "context_changed",
            "newly_supported_requirement",
            "improved_partial_requirement",
            "resolved_constraint",
            "resolved_dependency",
            "reduced_material_ambiguity",
            "retrieval_failure_recovered",
            "material_conflict_identified",
        ],
        ...,
    ] = ()
    rationale: NonEmpty


class NoProgressAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal[
        "meaningful_progress",
        "no_structural_progress",
        "no_semantic_progress",
        "semantic_progress_unavailable",
        "bounded_no_progress",
    ]
    consecutive_no_progress_actions: int = Field(ge=0)
    reason: NonEmpty


class ActionProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action_type: ActionType
    original_query_id: NonEmpty
    exact_input_id: NonEmpty
    target_requirement_ids: tuple[NonEmpty, ...] = ()
    gap_category: str | None = None
    required_capability: CapabilityName | None = None
    retrieval_configuration_id: NonEmpty | None = None
    evidence_scope_identity: NonEmpty
    requested_parameters: dict[str, object] = Field(default_factory=dict)
    requested_resources: ResourceAllocation = Field(default_factory=ResourceAllocation)
    preconditions: tuple[NonEmpty, ...] = ()
    rationale: NonEmpty
    previous_action_ids: tuple[NonEmpty, ...] = ()
    transformation_id: NonEmpty | None = None
    decomposition_plan_id: NonEmpty | None = None
    action_id: NonEmpty | None = None

    @model_validator(mode="after")
    def identity_and_references(self):
        if len(self.target_requirement_ids) != len(set(self.target_requirement_ids)):
            raise ValueError("action target requirements must be unique")
        expected = _stable_id(
            "adaptive_action",
            self.model_dump(
                mode="json",
                exclude={
                    "action_id",
                    "previous_action_ids",
                    "rationale",
                    "preconditions",
                },
            ),
        )
        if self.action_id is not None and self.action_id != expected:
            raise ValueError("action identity mismatch")
        object.__setattr__(self, "action_id", expected)
        if self.action_type == "query_expansion" and not self.transformation_id:
            raise ValueError(
                "query expansion action needs an accepted transformation identity"
            )
        if (
            self.action_type == "supplied_decomposition"
            and not self.decomposition_plan_id
        ):
            raise ValueError("decomposition action needs a supplied plan identity")
        return self


class ActionHistoryEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal: ActionProposal
    status: Literal[
        "proposed",
        "not_attempted",
        "rejected",
        "unavailable",
        "incompatible",
        "succeeded",
        "partial",
        "failed",
        "cancelled",
        "unknown",
    ]
    provider_invocation_status: ProviderInvocationStatus = "not_applicable"
    requested_resources: ResourceAllocation
    observed_resources: ResourceMeasurements | None = None
    candidate_accounting: CandidateAccounting | None = None
    returned_candidate_order: tuple[NonEmpty, ...] = ()
    ordering_changed: bool = False
    execution_result_id: NonEmpty | None = None
    execution_provenance: dict[str, object] = Field(default_factory=dict)
    failure_category: NonEmpty | None = None
    failure_message: str | None = None
    progress: ProgressObservation | None = None
    assessment_id_after_action: NonEmpty | None = None

    @model_serializer(mode="wrap")
    def preserve_historical_history_shape(self, handler):
        payload = handler(self)
        if not self.execution_provenance:
            payload.pop("execution_provenance", None)
        return payload

    @property
    def attempted(self) -> bool:
        return self.status in {
            "succeeded",
            "partial",
            "failed",
            "cancelled",
            "unknown",
        }

    @model_validator(mode="after")
    def failure_semantics(self):
        if self.requested_resources != self.proposal.requested_resources:
            raise ValueError("action history request differs from proposed allocation")
        failed_statuses = {
            "failed",
            "partial",
            "rejected",
            "unavailable",
            "incompatible",
        }
        if self.status in failed_statuses and not self.failure_category:
            raise ValueError(
                "failed or partial action must preserve a failure category"
            )
        if self.status not in failed_statuses and self.failure_category is not None:
            raise ValueError("failure category is only valid for a failed action")
        return self


class AdaptiveDecisionTrace(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    state_identity: NonEmpty
    assessment_id: NonEmpty | None = None
    unresolved_requirement_ids: tuple[NonEmpty, ...] = ()
    considered_action_types: tuple[str, ...] = ()
    selected_action_id: NonEmpty | None = None
    terminal_outcome: TerminalOutcome | None = None
    reasons: tuple[NonEmpty, ...]
    rejected_alternatives: tuple[NonEmpty, ...] = ()
    available_resource_summary: dict[str, int | float | None] = Field(
        default_factory=dict
    )
    progress_dimensions: tuple[str, ...] = ()
    policy_id: NonEmpty


class AdaptivePolicyDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["action", "terminal"]
    action: ActionProposal | None = None
    terminal_outcome: TerminalOutcome | None = None
    sufficiency: SufficiencyAssessment | None = None
    clarification: ClarificationNeed | None = None
    trace: AdaptiveDecisionTrace

    @model_validator(mode="after")
    def decision_shape(self):
        if (self.kind == "action") != (self.action is not None):
            raise ValueError("action decision must carry exactly one action")
        if (self.kind == "terminal") != (self.terminal_outcome is not None):
            raise ValueError(
                "terminal decision must carry exactly one terminal outcome"
            )
        if self.kind == "terminal" and self.action is not None:
            raise ValueError("terminal decision cannot carry an action")
        if (
            self.terminal_outcome == "clarification_required"
            and self.clarification is None
        ):
            raise ValueError("clarification terminal needs a structured clarification")
        return self


class AdaptiveRetrievalState(BaseModel):
    """Validated serializable state; large evidence text and runtime objects stay out."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request: AdaptiveRetrievalRequest
    canonical_state_identity: NonEmpty
    candidates: tuple[CandidateAggregate, ...] = ()
    candidate_order: tuple[NonEmpty, ...] = ()
    context: ContextState | None = None
    assessment_scope: AssessmentScope | None = None
    coverage_assessment: CoverageAssessmentResult | None = None
    sufficiency_assessment: SufficiencyAssessment | None = None
    reassessment_required: bool = False
    gaps: tuple[RetrievalGap, ...] = ()
    action_history: tuple[ActionHistoryEntry, ...] = ()
    candidate_accounting: CandidateAccounting | None = None
    candidate_aggregation_history: tuple[CandidateAggregationSummary, ...] = ()
    resource_state: ResourceState = Field(default_factory=ResourceState)
    corrective_iteration_count: int = Field(default=0, ge=0)
    progress_history: tuple[ProgressObservation, ...] = ()
    current_decision: AdaptivePolicyDecision | None = None
    terminal_outcome: TerminalOutcome | None = None

    @model_validator(mode="after")
    def compatible_state(self):
        expected_state = self.request.expected_canonical_state_identity
        if (
            expected_state is not None
            and expected_state != self.canonical_state_identity
        ):
            raise ValueError("adaptive state canonical identity differs from request")
        candidate_keys = [item.candidate.identity_key for item in self.candidates]
        if len(candidate_keys) != len(set(candidate_keys)):
            raise ValueError("adaptive state candidate identities must be unique")
        for item in self.candidates:
            if item.canonical_state_identity != self.canonical_state_identity:
                raise ValueError("candidate uses an incompatible canonical state")
        known_action_ids = {
            item.proposal.action_id for item in self.action_history if item.attempted
        }
        for item in self.candidates:
            for origin in item.origins:
                if origin.retrieval_action_id not in known_action_ids:
                    raise ValueError(
                        "candidate provenance references an unattempted action"
                    )
        known_order_keys = {
            f"{item.candidate.granularity}:{item.candidate.canonical_candidate_id}"
            for item in self.candidates
        }
        if self.candidates and not self.candidate_order:
            object.__setattr__(
                self,
                "candidate_order",
                tuple(
                    f"{item.candidate.granularity}:{item.candidate.canonical_candidate_id}"
                    for item in self.candidates
                ),
            )
        if len(self.candidate_order) != len(set(self.candidate_order)):
            raise ValueError("candidate ordering contains duplicate identities")
        if set(self.candidate_order) != known_order_keys:
            raise ValueError(
                "candidate ordering must cover the current canonical candidates"
            )
        known_requirement_ids = {
            item.requirement_id
            for item in self.request.resolved_requirement_set.requirements
        }
        for gap in self.gaps:
            if set(gap.requirement_ids) - known_requirement_ids:
                raise ValueError("retrieval gap references an unknown requirement")
        for history in self.action_history:
            if (
                history.proposal.original_query_id
                != self.request.original_query.query_id
                or history.proposal.exact_input_id
                != self.request.original_query.exact_input_id
            ):
                raise ValueError("action history uses an incompatible original query")
            if set(history.proposal.target_requirement_ids) - known_requirement_ids:
                raise ValueError("action proposal targets an unknown requirement")
        if (
            self.context
            and self.context.canonical_state_identity != self.canonical_state_identity
        ):
            raise ValueError("context uses an incompatible canonical state")
        if (
            self.assessment_scope
            and self.assessment_scope.canonical_state_identity
            not in {None, self.canonical_state_identity}
        ):
            raise ValueError("assessment scope uses an incompatible canonical state")
        if (
            self.assessment_scope
            and self.assessment_scope.candidate_evidence
            and (
                self.assessment_scope.canonical_state_identity
                != self.canonical_state_identity
            )
        ):
            raise ValueError(
                "nonempty assessment scope must declare its canonical state identity"
            )
        if self.context is not None and self.assessment_scope is not None:
            context_ids = {
                item.evidence_id for item in self.context.evidence_references
            }
            if not set(self.assessment_scope.supplied_evidence_ids) <= context_ids:
                raise ValueError(
                    "assessor-supplied evidence is absent from current context"
                )
            if self.assessment_scope.selected_context_evidence_ids and (
                set(self.assessment_scope.selected_context_evidence_ids) != context_ids
            ):
                raise ValueError("assessment scope and current selected context differ")
        for assessment in (self.coverage_assessment,):
            if assessment is None:
                continue
            if (
                assessment.original_query.query_id
                != self.request.original_query.query_id
                or assessment.original_query.exact_input_id
                != self.request.original_query.exact_input_id
            ):
                raise ValueError("coverage assessment uses an incompatible exact query")
            if (
                assessment.requirement_set_id
                != self.request.resolved_requirement_set.requirement_set_id
            ):
                raise ValueError(
                    "coverage assessment uses an incompatible requirement set"
                )
        if self.coverage_assessment is not None:
            if self.assessment_scope is None:
                raise ValueError(
                    "coverage assessment requires its exact assessment scope"
                )
            scope_identity = AssessmentInput(
                original_query=self.request.original_query,
                requirement_set=self.request.resolved_requirement_set,
                scope=self.assessment_scope,
            ).scope_identity
            if (
                not self.reassessment_required
                and self.coverage_assessment.scope_identity != scope_identity
            ):
                raise ValueError(
                    "coverage assessment is stale for current evidence scope"
                )
            if not self.reassessment_required:
                current_evidence: dict[str, CanonicalEvidenceReference] = {}
                for candidate in self.candidates:
                    reference = candidate.candidate.passage_reference
                    if reference is not None:
                        current_evidence[reference.evidence_id] = reference
                if self.context is not None:
                    for reference in self.context.evidence_references:
                        previous = current_evidence.get(reference.evidence_id)
                        if previous is not None and previous != reference:
                            raise ValueError(
                                "candidate and context evidence metadata conflict"
                            )
                        current_evidence[reference.evidence_id] = reference
                scoped = {
                    item.evidence_id: item
                    for item in self.assessment_scope.candidate_evidence
                }
                if current_evidence != scoped:
                    raise ValueError(
                        "coverage assessment scope does not match current canonical evidence"
                    )
            if self.sufficiency_assessment is None:
                raise ValueError("coverage assessment requires a sufficiency result")
            expected_sufficiency = evaluate_sufficiency(
                self.request.resolved_requirement_set, self.coverage_assessment
            )
            if self.sufficiency_assessment != expected_sufficiency:
                raise ValueError(
                    "sufficiency result is incompatible with latest coverage assessment"
                )
        elif self.sufficiency_assessment is not None:
            raise ValueError("sufficiency cannot exist without coverage assessment")
        if (
            self.terminal_outcome
            and self.current_decision
            and self.current_decision.terminal_outcome != self.terminal_outcome
        ):
            raise ValueError("terminal state and current decision disagree")
        return self

    @property
    def current_scope_identity(self) -> str | None:
        if self.assessment_scope is None:
            return None
        return AssessmentInput(
            original_query=self.request.original_query,
            requirement_set=self.request.resolved_requirement_set,
            scope=self.assessment_scope,
        ).scope_identity

    @property
    def failed_actions(self) -> tuple[ActionHistoryEntry, ...]:
        return tuple(item for item in self.action_history if item.status == "failed")

    @property
    def unresolved_requirement_ids(self) -> tuple[str, ...]:
        return (
            self.sufficiency_assessment.uncovered_mandatory_requirement_ids
            if self.sufficiency_assessment
            else ()
        )

    @property
    def unresolved_constraint_ids(self) -> tuple[str, ...]:
        return (
            self.sufficiency_assessment.unresolved_mandatory_constraint_ids
            if self.sufficiency_assessment
            else ()
        )

    @property
    def state_identity(self) -> str:
        return _stable_id(
            "adaptive_state",
            {
                "request_id": self.request.request_id,
                "canonical_state_identity": self.canonical_state_identity,
                "candidates": [
                    item.model_dump(mode="json") for item in self.candidates
                ],
                "candidate_order": self.candidate_order,
                "context": self.context.model_dump(mode="json")
                if self.context
                else None,
                "assessment_scope": self.current_scope_identity,
                "assessment_id": self.coverage_assessment.assessment_id
                if self.coverage_assessment
                else None,
                "reassessment_required": self.reassessment_required,
                "actions": [
                    {"action_id": item.proposal.action_id, "status": item.status}
                    for item in self.action_history
                ],
                "resource_state": self.resource_state.model_dump(mode="json"),
                "iteration": self.corrective_iteration_count,
            },
        )


class AdaptivePolicyConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_id: NonEmpty = "aion_adaptive_retrieval_policy_v1"
    no_progress_action_limit: int = Field(default=2, ge=1, le=10)
    default_initial_depth: int = Field(default=20, ge=1, le=1000)
    increased_depth: int = Field(default=40, ge=2, le=1000)

    @model_validator(mode="after")
    def increased_depth_is_larger(self):
        if self.increased_depth <= self.default_initial_depth:
            raise ValueError("increased depth must exceed initial depth")
        return self

    @property
    def configuration_id(self) -> str:
        return _stable_id("adaptive_policy", self.model_dump(mode="json"))


class CandidateAggregationError(ValueError):
    """Candidate identity or canonical-state conflict during aggregation."""


def aggregate_candidates(
    existing: tuple[CandidateAggregate, ...],
    incoming: tuple[CandidateOccurrence, ...],
    *,
    canonical_state_identity: str,
) -> tuple[tuple[CandidateAggregate, ...], CandidateAggregationSummary]:
    """Deterministically union canonical identities without score fusion."""
    rows: dict[tuple[str, str], CandidateAggregate] = {
        item.candidate.identity_key: item for item in existing
    }
    for item in existing:
        if item.canonical_state_identity != canonical_state_identity:
            raise CandidateAggregationError(
                "existing candidates use incompatible canonical state"
            )
    previous_keys = set(rows)
    unique_incoming: dict[tuple[str, str], CandidateOccurrence] = {}
    for item in incoming:
        if item.canonical_state_identity != canonical_state_identity:
            raise CandidateAggregationError(
                "incoming candidate uses incompatible canonical state"
            )
        key = item.identity_key
        prior_incoming = unique_incoming.get(key)
        if prior_incoming is not None and prior_incoming != item:
            if (
                prior_incoming.canonical_document_id,
                prior_incoming.revision_id,
                prior_incoming.passage_reference,
            ) != (item.canonical_document_id, item.revision_id, item.passage_reference):
                raise CandidateAggregationError(
                    "duplicate candidate identity has conflicting provenance"
                )
        else:
            unique_incoming.setdefault(key, item)
        existing_row = rows.get(key)
        if existing_row is not None:
            if (
                existing_row.candidate.canonical_document_id,
                existing_row.candidate.revision_id,
                existing_row.candidate.passage_reference,
            ) != (item.canonical_document_id, item.revision_id, item.passage_reference):
                raise CandidateAggregationError(
                    "candidate identity has conflicting provenance across actions"
                )
            origins = list(existing_row.origins)
            if item.origin not in origins:
                origins.append(item.origin)
            rows[key] = CandidateAggregate(
                canonical_state_identity=canonical_state_identity,
                candidate=existing_row.candidate,
                origins=tuple(origins),
            )
        else:
            rows[key] = CandidateAggregate(
                canonical_state_identity=canonical_state_identity,
                candidate=item,
                origins=(item.origin,),
            )
    incoming_unique_keys = set(unique_incoming)
    new_keys = incoming_unique_keys - previous_keys
    new_documents = {unique_incoming[key].canonical_document_id for key in new_keys} - {
        rows[key].candidate.canonical_document_id for key in previous_keys
    }
    summary = CandidateAggregationSummary(
        returned_occurrences=len(incoming),
        unique_returned_candidates=len(incoming_unique_keys),
        previously_seen_candidates=len(incoming_unique_keys & previous_keys),
        newly_acquired_candidates=len(new_keys),
        duplicate_occurrences=len(incoming) - len(incoming_unique_keys),
        unique_returned_documents=len(
            {item.canonical_document_id for item in unique_incoming.values()}
        ),
        new_unique_documents=len(new_documents),
    )
    return tuple(rows[key] for key in sorted(rows)), summary


def remaining_resource(
    limits: RetrievalResourceLimits, state: ResourceState, resource: str
) -> int | float | None:
    limit_name = "elapsed_seconds" if resource == "elapsed_seconds" else resource
    return state.remaining(getattr(limits, limit_name), resource)


def _resource_summary(state: AdaptiveRetrievalState) -> dict[str, int | float | None]:
    limits = state.request.resource_limits
    resources = state.resource_state
    return {
        "retrieval_operations": resources.remaining(
            limits.retrieval_operations, "retrieval_operations"
        ),
        "candidate_depth": resources.remaining(
            limits.cumulative_candidate_depth, "candidate_depth"
        ),
        "embedding_operations": resources.remaining(
            limits.embedding_operations, "embedding_operations"
        ),
        "generation_operations": resources.remaining(
            limits.generation_operations, "generation_operations"
        ),
        "reranking_operations": resources.remaining(
            limits.reranking_operations, "reranking_operations"
        ),
        "context_characters": resources.remaining(
            limits.context_characters, "context_characters"
        ),
        "elapsed_seconds": resources.remaining(
            limits.elapsed_seconds, "elapsed_seconds"
        ),
    }


def assess_progress(
    previous: AdaptiveRetrievalState,
    current: AdaptiveRetrievalState,
    *,
    retrieval_failure_recovered: bool = False,
    material_ambiguities_before: tuple[str, ...] = (),
    material_ambiguities_after: tuple[str, ...] = (),
) -> ProgressObservation:
    """Compare categorical evidence state; never calculate information gain."""
    if previous.canonical_state_identity != current.canonical_state_identity:
        raise ValueError("progress comparison requires compatible canonical state")
    dimensions: list[str] = []
    previous_keys = {item.candidate.identity_key for item in previous.candidates}
    current_keys = {item.candidate.identity_key for item in current.candidates}
    if current_keys - previous_keys:
        dimensions.append("new_canonical_candidates")
    if previous.candidate_order != current.candidate_order:
        dimensions.append("candidate_order_changed")
    if previous.context != current.context:
        dimensions.append("context_changed")
    previous_documents = {
        item.candidate.canonical_document_id for item in previous.candidates
    }
    current_documents = {
        item.candidate.canonical_document_id for item in current.candidates
    }
    if current_documents - previous_documents:
        dimensions.append("new_unique_documents")
    previous_spans = {
        item.evidence_id
        for item in (previous.context.evidence_references if previous.context else ())
    }
    current_spans = {
        item.evidence_id
        for item in (current.context.evidence_references if current.context else ())
    }
    if current_spans - previous_spans:
        dimensions.append("new_evidence_spans")
    if set(material_ambiguities_before) - set(material_ambiguities_after):
        dimensions.append("reduced_material_ambiguity")
    if retrieval_failure_recovered:
        dimensions.append("retrieval_failure_recovered")

    prior_coverage = (
        {item.requirement_id: item for item in previous.coverage_assessment.assessments}
        if previous.coverage_assessment
        else {}
    )
    current_coverage = (
        {item.requirement_id: item for item in current.coverage_assessment.assessments}
        if current.coverage_assessment
        else {}
    )
    semantic_available = any(
        item.basis == "injected_semantic_assessment"
        for item in (*prior_coverage.values(), *current_coverage.values())
    )
    for requirement_id, assessment in current_coverage.items():
        prior = prior_coverage.get(requirement_id)
        if assessment.status == "supported_coverage" and (
            prior is None or prior.status != "supported_coverage"
        ):
            dimensions.append("newly_supported_requirement")
        if (
            assessment.status == "partially_covered"
            and prior is not None
            and prior.status
            in {
                "candidate_evidence_identified",
                "unresolved_assessment",
                "no_relevant_evidence",
            }
        ):
            dimensions.append("improved_partial_requirement")
        if assessment.status == "conflicting_evidence" and (
            prior is None or prior.status != "conflicting_evidence"
        ):
            dimensions.append("material_conflict_identified")
        prior_constraints = {
            item.constraint_id: item.status
            for item in (prior.constraint_assessments if prior else ())
        }
        for constraint in assessment.constraint_assessments:
            if (
                constraint.status == "addressed"
                and prior_constraints.get(constraint.constraint_id) != "addressed"
            ):
                dimensions.append("resolved_constraint")
        if prior is not None and (
            set(assessment.resolved_dependency_ids) - set(prior.resolved_dependency_ids)
        ):
            dimensions.append("resolved_dependency")

    dimensions_tuple = tuple(dict.fromkeys(dimensions))
    structural = (
        "observed"
        if any(
            item in dimensions_tuple
            for item in (
                "new_canonical_candidates",
                "new_unique_documents",
                "new_evidence_spans",
                "candidate_order_changed",
                "context_changed",
                "retrieval_failure_recovered",
            )
        )
        else "none"
    )
    semantic_dimensions = {
        "newly_supported_requirement",
        "improved_partial_requirement",
        "resolved_constraint",
        "resolved_dependency",
        "reduced_material_ambiguity",
        "material_conflict_identified",
    }
    semantic = (
        "observed"
        if semantic_dimensions.intersection(dimensions_tuple)
        else "none"
        if semantic_available
        else "unavailable"
    )
    if structural == "observed" or semantic == "observed":
        rationale = "Categorical evidence or requirement state changed; no numeric information-gain estimate is made."
    elif semantic == "unavailable":
        rationale = "Structural state did not establish semantic progress; semantic assessment is unavailable."
    else:
        rationale = "Assessed requirement outcomes and useful canonical evidence did not change."
    return ProgressObservation(
        structural=structural,
        semantic=semantic,
        dimensions=dimensions_tuple,
        rationale=rationale,
    )


def assess_no_progress(
    history: tuple[ProgressObservation, ...],
    *,
    limit: int,
) -> NoProgressAssessment:
    """Bound repeated absence of semantic change without ranking coverage states."""
    if limit < 1:
        raise ValueError("no-progress limit must be positive")
    streak = 0
    semantic_unavailable = False
    for observation in reversed(history):
        if "retrieval_failure_recovered" in observation.dimensions:
            break
        if observation.semantic == "observed":
            break
        if observation.semantic == "unavailable":
            semantic_unavailable = True
            break
        streak += 1
    if streak >= limit:
        return NoProgressAssessment(
            status="bounded_no_progress",
            consecutive_no_progress_actions=streak,
            reason="Configured consecutive no-semantic-progress limit was reached.",
        )
    if semantic_unavailable:
        return NoProgressAssessment(
            status="semantic_progress_unavailable",
            consecutive_no_progress_actions=streak,
            reason="The current assessor cannot establish semantic progress.",
        )
    if streak:
        return NoProgressAssessment(
            status="no_semantic_progress",
            consecutive_no_progress_actions=streak,
            reason="No semantic requirement outcome changed in the latest action.",
        )
    if history and history[-1].structural == "none":
        return NoProgressAssessment(
            status="no_structural_progress",
            consecutive_no_progress_actions=0,
            reason="No new canonical evidence or structural recovery was observed.",
        )
    return NoProgressAssessment(
        status="meaningful_progress",
        consecutive_no_progress_actions=0,
        reason="At least one categorical progress signal was observed.",
    )


def _resource_fits(
    state: AdaptiveRetrievalState, allocation: ResourceAllocation
) -> bool:
    remaining = _resource_summary(state)
    elapsed_limit = state.request.resource_limits.elapsed_seconds
    if elapsed_limit is not None and (
        remaining["elapsed_seconds"] is None or remaining["elapsed_seconds"] <= 0
    ):
        return False
    for name, amount in allocation.model_dump().items():
        if amount > 0 and (remaining[name] is None or remaining[name] < amount):
            return False
    return True


def _resource_block_is_unknown(
    state: AdaptiveRetrievalState, allocation: ResourceAllocation
) -> bool:
    remaining = _resource_summary(state)
    if (
        state.request.resource_limits.elapsed_seconds is not None
        and remaining["elapsed_seconds"] is None
    ):
        return True
    return any(
        amount > 0 and remaining[name] is None
        for name, amount in allocation.model_dump().items()
    )


def _capability(
    request: AdaptiveRetrievalRequest, name: CapabilityName
) -> CapabilityConfiguration | None:
    return request.capability(name)


def _action_proposal(
    state: AdaptiveRetrievalState,
    *,
    action_type: ActionType,
    capability: CapabilityName | None,
    rationale: str,
    gap: RetrievalGap | None = None,
    configuration_id: str | None = None,
    allocation: ResourceAllocation | None = None,
    parameters: dict[str, object] | None = None,
    transformation_id: str | None = None,
    decomposition_plan_id: str | None = None,
) -> ActionProposal:
    resolved_parameters = dict(parameters or {})
    configured_capability = (
        state.request.capability(capability) if capability is not None else None
    )
    if configured_capability and configured_capability.component_configuration_ids:
        resolved_parameters["component_configuration_ids"] = dict(
            configured_capability.component_configuration_ids
        )
    return ActionProposal(
        action_type=action_type,
        original_query_id=state.request.original_query.query_id,
        exact_input_id=state.request.original_query.exact_input_id,
        target_requirement_ids=gap.requirement_ids if gap else (),
        gap_category=gap.category if gap else None,
        required_capability=capability,
        retrieval_configuration_id=configuration_id,
        evidence_scope_identity=state.current_scope_identity
        or "assessment-scope:not-yet-created",
        requested_parameters=resolved_parameters,
        requested_resources=allocation or ResourceAllocation(),
        preconditions=(gap.reason,) if gap else (),
        rationale=rationale,
        previous_action_ids=tuple(
            item.proposal.action_id
            for item in state.action_history[-3:]
            if item.proposal.action_id is not None
        ),
        transformation_id=transformation_id,
        decomposition_plan_id=decomposition_plan_id,
    )


def _terminal(
    state: AdaptiveRetrievalState,
    outcome: TerminalOutcome,
    *,
    reason: str,
    config: AdaptivePolicyConfiguration,
    clarification: ClarificationNeed | None = None,
    rejected: tuple[str, ...] = (),
) -> AdaptivePolicyDecision:
    unresolved = (
        state.sufficiency_assessment.uncovered_mandatory_requirement_ids
        + state.sufficiency_assessment.unresolved_mandatory_constraint_ids
        + state.sufficiency_assessment.unresolved_dependency_ids
        if state.sufficiency_assessment
        else ()
    )
    trace = AdaptiveDecisionTrace(
        state_identity=state.state_identity,
        assessment_id=state.coverage_assessment.assessment_id
        if state.coverage_assessment
        else None,
        unresolved_requirement_ids=unresolved,
        terminal_outcome=outcome,
        reasons=(reason,),
        rejected_alternatives=rejected,
        available_resource_summary=_resource_summary(state),
        progress_dimensions=tuple(
            dimension
            for observation in state.progress_history
            for dimension in observation.dimensions
        ),
        policy_id=config.configuration_id,
    )
    return AdaptivePolicyDecision(
        kind="terminal",
        terminal_outcome=outcome,
        sufficiency=state.sufficiency_assessment,
        clarification=clarification,
        trace=trace,
    )


def _action_decision(
    state: AdaptiveRetrievalState,
    proposal: ActionProposal,
    *,
    config: AdaptivePolicyConfiguration,
    considered: tuple[str, ...],
    rejected: tuple[str, ...] = (),
) -> AdaptivePolicyDecision:
    trace = AdaptiveDecisionTrace(
        state_identity=state.state_identity,
        assessment_id=state.coverage_assessment.assessment_id
        if state.coverage_assessment
        else None,
        unresolved_requirement_ids=(
            state.sufficiency_assessment.uncovered_mandatory_requirement_ids
            + state.sufficiency_assessment.unresolved_mandatory_constraint_ids
            + state.sufficiency_assessment.unresolved_dependency_ids
            if state.sufficiency_assessment
            else ()
        ),
        considered_action_types=considered,
        selected_action_id=proposal.action_id,
        reasons=(proposal.rationale,),
        rejected_alternatives=rejected,
        available_resource_summary=_resource_summary(state),
        progress_dimensions=tuple(
            dimension
            for observation in state.progress_history
            for dimension in observation.dimensions
        ),
        policy_id=config.configuration_id,
    )
    return AdaptivePolicyDecision(kind="action", action=proposal, trace=trace)


def _failed_equivalent(state: AdaptiveRetrievalState, proposal: ActionProposal) -> bool:
    return any(
        item.status == "failed" and item.proposal.action_id == proposal.action_id
        for item in state.action_history
    )


def _initial_strategy(
    state: AdaptiveRetrievalState,
) -> tuple[CapabilityConfiguration | None, tuple[str, ...], str | None]:
    request = state.request
    preferred = request.caller_initial_strategy
    if preferred == "automatic":
        order: tuple[CapabilityName, ...] = ("dense", "sparse", "hybrid")
        explicit = False
    else:
        preferred_cap: CapabilityName = preferred
        order = (preferred_cap,)
        explicit = True
    for name in order:
        capability = _capability(request, name)
        compatible = bool(capability and capability.status == "available")
        if (
            name == "hybrid"
            and compatible
            and (
                capability.hybrid_fusion_configuration is None
                or capability.hybrid_fused_depth is None
            )
        ):
            compatible = False
        if capability and compatible:
            if not explicit:
                reason = (
                    None
                    if name == "dense"
                    else f"automatic policy selected {name} because original-query dense was unavailable or incompatible"
                )
            else:
                reason = None
            return capability, order, reason
        if explicit and not request.allow_strategy_fallback:
            reason = (
                capability.reason
                if capability
                else "requested capability was not configured"
            )
            return None, order, reason
    if explicit and request.allow_strategy_fallback:
        fallback_order = tuple(
            name for name in ("dense", "sparse", "hybrid") if name not in order
        )
        for name in fallback_order:
            capability = _capability(request, name)
            if capability and capability.status == "available":
                return (
                    capability,
                    order + fallback_order,
                    f"explicit {preferred} unavailable; caller permitted fallback to {name}",
                )
    return (
        None,
        order,
        "no compatible configured initial retrieval capability is available",
    )


def _action_type_for_backend(backend: str) -> ActionType:
    return {
        "dense": "initial_retrieval",
        "sparse": "sparse_retrieval",
        "hybrid": "hybrid_retrieval",
    }[backend]


def hybrid_fusion_for_depth(
    capability: CapabilityConfiguration, fused_depth: int | None = None
) -> tuple[HybridFusionConfiguration, int]:
    """Return the bound fusion config, scaling component depths deterministically.

    A caller may request a new fused output depth for a corrective action. The
    component depth ratio, level, rank constant and weights come from the bound
    capability; the resulting fusion identity changes with component depths.
    """
    base = capability.hybrid_fusion_configuration
    base_fused_depth = capability.hybrid_fused_depth
    if capability.capability != "hybrid" or base is None or base_fused_depth is None:
        raise ValueError("hybrid capability has no bound fusion configuration")
    target = base_fused_depth if fused_depth is None else fused_depth
    if target == base_fused_depth:
        return base, target
    sparse_depth = max(
        1, (base.sparse_depth * target + base_fused_depth - 1) // base_fused_depth
    )
    dense_depth = max(
        1, (base.dense_depth * target + base_fused_depth - 1) // base_fused_depth
    )
    return (
        base.model_copy(
            update={"sparse_depth": sparse_depth, "dense_depth": dense_depth}
        ),
        target,
    )


def make_multi_query_expansion_request(
    state: AdaptiveRetrievalState,
    *,
    variant: GeneratedQueryVariant,
    backend: str,
    total_candidate_budget: int,
) -> MultiQueryRetrievalRequest:
    """Build the same bounded request used by policy accounting and execution."""
    if backend not in {"sparse", "dense", "hybrid"}:
        raise ValueError("unsupported multi-query retrieval backend")
    sparse = state.request.capability("sparse")
    dense = state.request.capability("dense")
    hybrid = state.request.capability("hybrid")
    fusion = None
    if backend == "hybrid":
        if hybrid is None or hybrid.hybrid_fusion_configuration is None:
            raise ValueError("hybrid multi-query capability is not bound")
        fusion = hybrid.hybrid_fusion_configuration
    return MultiQueryRetrievalRequest(
        original_query=state.request.original_query,
        accepted_variants=(variant,),
        backend=backend,
        granularity=fusion.level if fusion else "passage",
        collection_id=state.request.collection_id,
        candidate_budget=EqualTotalCandidateBudget(total_budget=total_candidate_budget),
        final_result_depth=total_candidate_budget,
        sparse_configuration_id=(sparse.configuration_id if sparse else None),
        sparse_expected_index_identity=(
            sparse.expected_index_identity if sparse else None
        ),
        dense_configuration_id=(dense.configuration_id if dense else None),
        dense_expected_index_identity=(
            dense.expected_index_identity if dense else None
        ),
        hybrid_rank_constant=fusion.rank_constant if fusion else 60.0,
        hybrid_sparse_weight=fusion.sparse_weight if fusion else 1.0,
        hybrid_dense_weight=fusion.dense_weight if fusion else 1.0,
    )


def multi_query_resource_allocation(
    request: MultiQueryRetrievalRequest,
) -> ResourceAllocation:
    """Compute a request's actual stream/backend upper bound via its allocator."""
    stream_depths = request.allocated_depths_for_count(
        len(request.participating_queries())
    )
    stream_count = len(stream_depths)
    calls_per_stream = 2 if request.backend == "hybrid" else 1
    embeddings_per_stream = int(request.backend in {"dense", "hybrid"})
    return ResourceAllocation(
        retrieval_operations=stream_count * calls_per_stream,
        candidate_depth=sum(stream_depths) * calls_per_stream,
        embedding_operations=stream_count * embeddings_per_stream,
    )


def _requested_retrieval_allocation(
    depth: int, backend: str, capability: CapabilityConfiguration | None = None
) -> ResourceAllocation:
    if backend == "hybrid":
        if capability is None:
            raise ValueError("hybrid allocation requires its bound capability")
        fusion, _ = hybrid_fusion_for_depth(capability, depth)
        return ResourceAllocation(
            retrieval_operations=2,
            candidate_depth=fusion.sparse_depth + fusion.dense_depth,
            embedding_operations=1,
        )
    return ResourceAllocation(
        retrieval_operations=1,
        candidate_depth=depth,
        embedding_operations=1 if backend == "dense" else 0,
    )


def _hybrid_action_parameters(
    capability: CapabilityConfiguration, fused_depth: int | None = None
) -> dict[str, object]:
    fusion, requested_fused_depth = hybrid_fusion_for_depth(capability, fused_depth)
    return {
        "depth": requested_fused_depth,
        "hybrid_fusion_configuration": fusion.model_dump(mode="json"),
        "hybrid_fusion_configuration_id": fusion.configuration_id,
        "hybrid_fused_depth": requested_fused_depth,
    }


def _gap_action(
    state: AdaptiveRetrievalState,
    gap: RetrievalGap,
    config: AdaptivePolicyConfiguration,
) -> tuple[ActionProposal | None, tuple[str, ...]]:
    request = state.request
    choices: list[
        tuple[CapabilityName, ActionType, str, ResourceAllocation, dict[str, object]]
    ] = []
    rejected: list[str] = []
    if gap.category == "context_omission":
        choices.append(
            (
                "context_selection",
                "select_context",
                "Reconsider context selection because relevant canonical evidence was excluded from the assessed context.",
                ResourceAllocation(
                    context_characters=max(
                        1, request.resource_limits.context_characters
                    )
                ),
                {"excluded_evidence_ids": gap.evidence_ids},
            )
        )
    elif gap.category == "surrounding_context_needed":
        choices.append(
            (
                "context_expansion",
                "expand_canonical_context",
                "Expand canonical parent or neighboring context for the identified passage gap.",
                ResourceAllocation(
                    context_characters=max(
                        1, request.resource_limits.context_characters
                    )
                ),
                {"evidence_ids": gap.evidence_ids},
            )
        )
    elif gap.category == "candidate_depth_limited":
        current_backend = (
            next(
                (
                    item.proposal.required_capability
                    for item in reversed(state.action_history)
                    if item.proposal.required_capability
                    in {"dense", "sparse", "hybrid"}
                ),
                None,
            )
            or "dense"
        )
        action_type: ActionType = "increase_depth"
        if current_backend == "hybrid":
            previous_depth = next(
                (
                    int(item.proposal.requested_parameters["hybrid_fused_depth"])
                    for item in reversed(state.action_history)
                    if "hybrid_fused_depth" in item.proposal.requested_parameters
                ),
                config.default_initial_depth,
            )
            depth = max(config.increased_depth, previous_depth + 1)
        else:
            current_depth = max(
                (
                    item.proposal.requested_resources.candidate_depth
                    for item in state.action_history
                ),
                default=config.default_initial_depth,
            )
            depth = max(config.increased_depth, current_depth + 1)
        capability = _capability(request, current_backend)
        if current_backend == "hybrid" and capability is not None:
            allocation = _requested_retrieval_allocation(
                depth, current_backend, capability
            )
            parameters = _hybrid_action_parameters(capability, depth)
        else:
            allocation = _requested_retrieval_allocation(depth, current_backend)
            parameters = {"depth": depth}
        choices.append(
            (
                current_backend,
                action_type,
                "Increase original-query candidate depth for a structurally identified acquisition gap.",
                allocation,
                parameters,
            )
        )
    elif gap.category == "exact_lexical_constraint":
        choices.append(
            (
                "sparse",
                "sparse_retrieval",
                "Use the compatible competitive sparse backend for an explicit lexical constraint gap.",
                _requested_retrieval_allocation(config.default_initial_depth, "sparse"),
                {"depth": config.default_initial_depth},
            )
        )
    elif gap.category == "ranking_limitation":
        choices.append(
            (
                "reranker",
                "rerank_candidates",
                "Reorder the existing compatible candidate pool because ranking is the identified limitation.",
                ResourceAllocation(reranking_operations=1),
                {"candidate_ids": gap.evidence_ids},
            )
        )
    elif gap.category == "complementary_retrieval_needed":
        hybrid_capability = _capability(request, "hybrid")
        if (
            hybrid_capability
            and hybrid_capability.status == "available"
            and hybrid_capability.hybrid_fusion_configuration is not None
        ):
            hybrid_parameters = _hybrid_action_parameters(
                hybrid_capability, config.default_initial_depth
            )
            choices.append(
                (
                    "hybrid",
                    "hybrid_retrieval",
                    "Use compatible hybrid retrieval for the explicitly identified complementary retrieval gap.",
                    _requested_retrieval_allocation(
                        config.default_initial_depth, "hybrid", hybrid_capability
                    ),
                    hybrid_parameters,
                )
            )
        else:
            choices.extend(
                (
                    (
                        "sparse",
                        "sparse_retrieval",
                        "Use the available sparse backend for the identified complementary retrieval gap.",
                        _requested_retrieval_allocation(
                            config.default_initial_depth, "sparse"
                        ),
                        {"depth": config.default_initial_depth},
                    ),
                    (
                        "dense",
                        "increase_depth",
                        "Increase compatible dense retrieval depth for the identified complementary gap.",
                        _requested_retrieval_allocation(
                            config.increased_depth, "dense"
                        ),
                        {"depth": config.increased_depth},
                    ),
                )
            )
    elif gap.category == "accepted_expansion_targets_gap":
        variant = next(
            (item for item in request.accepted_query_variants if item.variant_id), None
        )
        if variant is not None:
            selected_backend = (
                next(
                    (
                        item.proposal.required_capability
                        for item in reversed(state.action_history)
                        if item.proposal.required_capability
                        in {"dense", "sparse", "hybrid"}
                    ),
                    None,
                )
                or request.caller_initial_strategy
            )
            if selected_backend == "automatic":
                selected_backend = "dense"
            if selected_backend not in {"dense", "sparse", "hybrid"}:
                rejected.append("query_expansion: no compatible retrieval mode")
                return None, tuple(rejected)
            try:
                multi_request = make_multi_query_expansion_request(
                    state,
                    variant=variant,
                    backend=selected_backend,
                    total_candidate_budget=config.default_initial_depth,
                )
            except ValueError as error:
                rejected.append(f"query_expansion: {error}")
                return None, tuple(rejected)
            allocation = multi_query_resource_allocation(multi_request)
            stream_depths = multi_request.allocated_depths_for_count(
                len(multi_request.participating_queries())
            )
            choices.append(
                (
                    "query_expansion",
                    "query_expansion",
                    "Use a supplied exact-input-bound accepted variant for this explicitly identified experimental gap.",
                    allocation,
                    {
                        "variant_id": variant.variant_id,
                        "backend": selected_backend,
                        "multi_query_candidate_budget": config.default_initial_depth,
                        "participating_streams": len(stream_depths),
                        "allocated_stream_depths": list(stream_depths),
                    },
                )
            )
    elif gap.category == "supplied_decomposition_targets_gap":
        plan = request.supplied_decomposition
        if plan is not None and plan.identity_version == "decomposition_plan_v2":
            retrieval_remaining = state.resource_state.remaining(
                request.resource_limits.retrieval_operations,
                "retrieval_operations",
            )
            candidate_remaining = state.resource_state.remaining(
                request.resource_limits.cumulative_candidate_depth,
                "candidate_depth",
            )
            embedding_remaining = state.resource_state.remaining(
                request.resource_limits.embedding_operations,
                "embedding_operations",
            )
            if (
                retrieval_remaining is None
                or candidate_remaining is None
                or embedding_remaining is None
            ):
                rejected.append(
                    "supplied_decomposition: remaining resources are unknown"
                )
                return None, tuple(rejected)
            if retrieval_remaining < 1 or candidate_remaining < 1:
                rejected.append("supplied_decomposition: resource budget is exhausted")
                return None, tuple(rejected)
            choices.append(
                (
                    "decomposition",
                    "supplied_decomposition",
                    "Use the supplied exact-input-bound v2 plan for its explicit requirement dependency gap.",
                    # The supplied executor may skip dependent steps. Reserve its
                    # remaining bounded ceiling; actual backend use is recorded.
                    ResourceAllocation(
                        retrieval_operations=int(retrieval_remaining),
                        candidate_depth=int(candidate_remaining),
                        embedding_operations=int(embedding_remaining),
                    ),
                    {"plan_id": plan.plan_id},
                )
            )
    elif gap.category == "retrieval_failure":
        failed_capability = next(
            (
                item.proposal.required_capability
                for item in reversed(state.action_history)
                if item.status == "failed"
                and item.proposal.required_capability in {"dense", "sparse", "hybrid"}
            ),
            None,
        )
        alternatives = {
            "dense": ("sparse", "hybrid"),
            "sparse": ("dense", "hybrid"),
            "hybrid": ("dense", "sparse"),
            None: ("dense", "sparse", "hybrid"),
        }
        for alternative in alternatives[failed_capability]:
            alternative_capability = _capability(request, alternative)
            if alternative == "hybrid" and (
                alternative_capability is None
                or alternative_capability.hybrid_fusion_configuration is None
            ):
                rejected.append(
                    "hybrid_retrieval: no compatible bound hybrid fusion configuration"
                )
                continue
            if alternative == "hybrid" and alternative_capability is not None:
                allocation = _requested_retrieval_allocation(
                    config.default_initial_depth, "hybrid", alternative_capability
                )
                parameters = {
                    **_hybrid_action_parameters(
                        alternative_capability, config.default_initial_depth
                    ),
                    "recovery_from": failed_capability or "unknown",
                }
            else:
                allocation = _requested_retrieval_allocation(
                    config.default_initial_depth, alternative
                )
                parameters = {
                    "depth": config.default_initial_depth,
                    "recovery_from": failed_capability or "unknown",
                }
            choices.append(
                (
                    alternative,
                    _action_type_for_backend(alternative),
                    f"Use a different compatible {alternative} backend after the recorded retrieval failure; this is not a retry of the failed request.",
                    allocation,
                    parameters,
                )
            )
    for capability_name, action_type, rationale, allocation, parameters in choices:
        capability = _capability(request, capability_name)
        if capability is None or capability.status != "available":
            rejected.append(
                f"{action_type}: capability {capability_name} is not available"
            )
            continue
        if capability_name not in request.permitted_corrective_capabilities:
            rejected.append(
                f"{action_type}: caller did not permit {capability_name} correction"
            )
            continue
        if action_type == "query_expansion":
            variant_id = parameters["variant_id"]
            variant = next(
                item
                for item in request.accepted_query_variants
                if item.variant_id == variant_id
            )
            if variant.parent_exact_input_id != request.original_query.exact_input_id:
                rejected.append("query_expansion: variant exact input is incompatible")
                continue
        proposal = _action_proposal(
            state,
            action_type=action_type,
            capability=capability_name,
            rationale=rationale,
            gap=gap,
            configuration_id=capability.configuration_id,
            allocation=allocation,
            parameters=parameters,
            transformation_id=parameters.get("variant_id")
            if action_type == "query_expansion"
            else None,
            decomposition_plan_id=parameters.get("plan_id")
            if action_type == "supplied_decomposition"
            else None,
        )
        if _failed_equivalent(state, proposal):
            rejected.append(f"{action_type}: equivalent action already failed")
            continue
        if not _resource_fits(state, allocation):
            reason = (
                "resource consumption is unknown"
                if _resource_block_is_unknown(state, allocation)
                else "resource budget is exhausted"
            )
            rejected.append(f"{action_type}: {reason}")
            continue
        return proposal, tuple(rejected)
    return None, tuple(rejected)


def decide_next_action(
    state: AdaptiveRetrievalState,
    config: AdaptivePolicyConfiguration | None = None,
) -> AdaptivePolicyDecision:
    """Pure deterministic policy over validated state; returns a proposal only."""
    policy = config or AdaptivePolicyConfiguration()
    if state.terminal_outcome is not None:
        return _terminal(
            state,
            state.terminal_outcome,
            reason="State already has a terminal outcome.",
            config=policy,
        )
    request = state.request
    if state.context and state.context.authentication_status in {
        "invalid",
        "incompatible",
    }:
        return _terminal(
            state,
            "invalid_or_incompatible_state",
            reason="Current evidence context failed canonical authentication or compatibility checks.",
            config=policy,
        )
    if request.retrieval_scope != "selected_collection":
        return _terminal(
            state,
            "unsupported_request",
            reason="Requested retrieval scope is not supported by this policy baseline.",
            config=policy,
        )
    if any(gap.category == "unsupported_scope" for gap in state.gaps):
        return _terminal(
            state,
            "unsupported_request",
            reason=next(
                gap.reason for gap in state.gaps if gap.category == "unsupported_scope"
            ),
            config=policy,
        )

    known_requirement_ids = {
        item.requirement_id for item in request.resolved_requirement_set.requirements
    }
    material_clarification = next(
        (
            need
            for need in request.clarification_needs
            if need.material
            and need.user_resolvable
            and (
                not need.affected_requirement_ids
                or set(need.affected_requirement_ids) & known_requirement_ids
            )
        ),
        None,
    )
    if material_clarification is not None:
        return _terminal(
            state,
            "clarification_required",
            reason="Material user-provided information can change the retrieval need.",
            config=policy,
            clarification=material_clarification,
        )

    # A query with no known requirements can still retrieve evidence if it has a
    # usable interpretation. Completeness is checked before accepting sufficiency.
    if state.reassessment_required:
        failed_current_reassessment = next(
            (
                item
                for item in reversed(state.action_history)
                if item.proposal.action_type == "reassess_evidence"
                and item.proposal.evidence_scope_identity
                == state.current_scope_identity
                and item.status
                in {"failed", "partial", "rejected", "unavailable", "incompatible"}
            ),
            None,
        )
        if failed_current_reassessment is not None:
            return _terminal(
                state,
                "assessment_unavailable",
                reason=(
                    "The current evidence scope could not be reassessed; the prior assessment is stale and cannot authorize another decision."
                ),
                config=policy,
                rejected=(
                    f"reassessment failure: {failed_current_reassessment.failure_category or failed_current_reassessment.status}",
                ),
            )
        proposal = _action_proposal(
            state,
            action_type="reassess_evidence",
            capability=None,
            rationale="Evidence or selected context changed after the latest assessment; reassessment is required before another retrieval decision.",
            parameters={"scope_identity": state.current_scope_identity},
        )
        return _action_decision(
            state, proposal, config=policy, considered=("reassess_evidence",)
        )

    if (
        state.sufficiency_assessment
        and state.sufficiency_assessment.decision == "sufficient"
    ):
        if not state.context or (
            not state.context.authenticated
            and request.evidence_authentication_mode != "offline_fixture"
        ):
            return _terminal(
                state,
                "assessment_unavailable",
                reason="Coverage is sufficient by assessment, but evidence references are not authenticated for operational use.",
                config=policy,
            )
        if request.resolved_requirement_set.completeness != "declared_complete":
            return _terminal(
                state,
                "assessment_unavailable",
                reason="Known requirements are covered, but requirement-set completeness is not established.",
                config=policy,
            )
        if any(
            entry.required and entry.unresolved_ambiguities
            for entry in request.resolved_requirement_set.requirements
        ):
            return _terminal(
                state,
                "assessment_unavailable",
                reason="A mandatory requirement retains material ambiguity without a resolvable clarification target.",
                config=policy,
            )
        return _terminal(
            state,
            "sufficient_evidence",
            reason="All mandatory requirements have supported coverage in authenticated current context.",
            config=policy,
        )

    if not state.action_history:
        capability, considered, fallback_reason = _initial_strategy(state)
        if capability is None:
            return _terminal(
                state,
                "unsupported_request",
                reason=fallback_reason
                or "No compatible initial retrieval strategy is available.",
                config=policy,
                rejected=tuple(f"{name}: unavailable" for name in considered),
            )
        backend = capability.capability
        depth = policy.default_initial_depth
        if backend == "hybrid":
            allocation = _requested_retrieval_allocation(
                capability.hybrid_fused_depth, backend, capability
            )
            parameters = _hybrid_action_parameters(capability)
        else:
            allocation = _requested_retrieval_allocation(depth, backend)
            parameters = {"depth": depth}
        if not _resource_fits(state, allocation):
            if _resource_block_is_unknown(state, allocation):
                return _terminal(
                    state,
                    "resource_state_unknown",
                    reason="Initial retrieval resource consumption cannot be bounded from available measurements.",
                    config=policy,
                )
            return _terminal(
                state,
                "budget_exhausted",
                reason="Initial retrieval allocation exceeds a configured resource limit.",
                config=policy,
            )
        rationale = fallback_reason or (
            "Original-query dense is the provisional default because the compatible dense configuration is available and caller permits automatic selection."
            if request.caller_initial_strategy == "automatic" and backend == "dense"
            else f"Caller-selected or configured {backend} retrieval is compatible."
        )
        proposal = _action_proposal(
            state,
            action_type=_action_type_for_backend(backend),
            capability=backend,
            rationale=rationale,
            configuration_id=capability.configuration_id,
            allocation=allocation,
            parameters={**parameters, "fallback": fallback_reason is not None},
        )
        return _action_decision(
            state,
            proposal,
            config=policy,
            considered=tuple(_action_type_for_backend(name) for name in considered),
            rejected=(),
        )

    if state.coverage_assessment is None and not state.gaps:
        return _terminal(
            state,
            "assessment_unavailable",
            reason="No validated coverage assessment or actionable retrieval failure is available after attempted retrieval.",
            config=policy,
        )
    if state.coverage_assessment is not None and state.sufficiency_assessment is None:
        return _terminal(
            state,
            "assessment_unavailable",
            reason="No validated sufficiency assessment is available.",
            config=policy,
        )

    if (
        state.sufficiency_assessment is not None
        and state.sufficiency_assessment.decision == "assessment_failed"
        and not state.gaps
    ):
        return _terminal(
            state,
            "assessment_unavailable",
            reason="Assessment failed and no retrieval gap is established.",
            config=policy,
        )
    if (
        state.sufficiency_assessment is not None
        and state.sufficiency_assessment.decision == "unresolved"
        and (
            not state.gaps
            or all(
                gap.category == "semantic_assessment_unavailable" for gap in state.gaps
            )
        )
    ):
        return _terminal(
            state,
            "assessment_unavailable",
            reason="Remaining uncertainty is semantic assessment capability, not an evidenced retrieval gap.",
            config=policy,
        )

    considered: list[str] = []
    rejected: list[str] = []
    viable: list[tuple[ActionProposal, RetrievalGap]] = []
    for gap in state.gaps:
        proposal, failures = _gap_action(state, gap, policy)
        considered.extend(
            {
                "context_omission": ["select_context"],
                "surrounding_context_needed": ["expand_canonical_context"],
                "candidate_depth_limited": ["increase_depth"],
                "exact_lexical_constraint": ["sparse_retrieval"],
                "ranking_limitation": ["rerank_candidates"],
                "complementary_retrieval_needed": [
                    "hybrid_retrieval",
                    "sparse_retrieval",
                    "increase_depth",
                ],
                "accepted_expansion_targets_gap": ["query_expansion"],
                "supplied_decomposition_targets_gap": ["supplied_decomposition"],
                "retrieval_failure": [
                    "sparse_retrieval",
                    "hybrid_retrieval",
                    "initial_retrieval",
                ],
            }.get(gap.category, [])
        )
        rejected.extend(failures)
        if proposal is not None:
            viable.append((proposal, gap))
    if (
        viable
        and state.corrective_iteration_count
        >= request.resource_limits.corrective_iterations
    ):
        return _terminal(
            state,
            "budget_exhausted",
            reason="A justified corrective action remains, but the corrective iteration limit is exhausted.",
            config=policy,
            rejected=tuple(rejected),
        )
    if viable:
        proposal, _ = viable[0]
        return _action_decision(
            state,
            proposal,
            config=policy,
            considered=tuple(dict.fromkeys(considered)),
            rejected=tuple(rejected),
        )

    no_progress = assess_no_progress(
        state.progress_history, limit=policy.no_progress_action_limit
    )
    repeated_failed_action = any(
        "equivalent action already failed" in item for item in rejected
    )
    if repeated_failed_action:
        return _terminal(
            state,
            "no_meaningful_progress",
            reason="The bounded no-progress limit was reached and no distinct justified action remains.",
            config=policy,
            rejected=tuple(rejected),
        )
    if any("resource budget is exhausted" in item for item in rejected):
        return _terminal(
            state,
            "budget_exhausted",
            reason="No justified action fits the remaining configured resource budget.",
            config=policy,
            rejected=tuple(rejected),
        )
    if any("resource consumption is unknown" in item for item in rejected):
        return _terminal(
            state,
            "resource_state_unknown",
            reason="A justified action exists, but unknown observed consumption prevents confirming that it fits the configured budget.",
            config=policy,
            rejected=tuple(rejected),
        )
    if no_progress.status == "bounded_no_progress":
        return _terminal(
            state,
            "no_meaningful_progress",
            reason="The bounded no-progress limit was reached and no distinct justified action remains.",
            config=policy,
            rejected=tuple(rejected),
        )
    if any(item.status == "failed" for item in state.action_history) and not state.gaps:
        return _terminal(
            state,
            "unrecoverable_retrieval_failure",
            reason="Prior retrieval failed and no changed justified action remains.",
            config=policy,
        )
    if (
        state.sufficiency_assessment is not None
        and state.sufficiency_assessment.decision == "insufficient"
    ):
        return _terminal(
            state,
            "insufficient_evidence",
            reason="Mandatory evidence remains insufficient and no permitted compatible corrective action is justified.",
            config=policy,
            rejected=tuple(rejected),
        )
    return _terminal(
        state,
        "assessment_unavailable",
        reason="The remaining evidence outcome is unresolved and no justified action is available.",
        config=policy,
        rejected=tuple(rejected),
    )


def make_initial_state(
    request: AdaptiveRetrievalRequest,
    *,
    canonical_state_identity: str,
) -> AdaptiveRetrievalState:
    """Create a fresh bounded state with known-zero pre-execution counters."""
    return AdaptiveRetrievalState(
        request=request,
        canonical_state_identity=canonical_state_identity,
    )


def record_action_result(
    state: AdaptiveRetrievalState,
    *,
    history_entry: ActionHistoryEntry,
    incoming_candidates: tuple[CandidateOccurrence, ...] = (),
    candidate_order: tuple[str, ...] | None = None,
    context: ContextState | None = None,
    assessment_scope: AssessmentScope | None = None,
    coverage_assessment: CoverageAssessmentResult | None = None,
    sufficiency_assessment: SufficiencyAssessment | None = None,
    gaps: tuple[RetrievalGap, ...] | None = None,
) -> AdaptiveRetrievalState:
    """Pure state update helper; does not execute or rank retrieval results."""
    if not history_entry.attempted:
        raise ValueError("record_action_result requires an attempted action")
    if any(
        origin.retrieval_action_id != history_entry.proposal.action_id
        for candidate in incoming_candidates
        for origin in (candidate.origin,)
    ):
        raise ValueError("incoming candidate provenance does not match executed action")
    aggregated, summary = aggregate_candidates(
        tuple(item for item in state.candidates),
        incoming_candidates,
        canonical_state_identity=state.canonical_state_identity,
    )
    known_order = {
        f"{item.candidate.granularity}:{item.candidate.canonical_candidate_id}"
        for item in aggregated
    }
    if candidate_order is None:
        next_order = list(state.candidate_order)
        next_order.extend(
            key
            for item in incoming_candidates
            if (key := f"{item.granularity}:{item.canonical_candidate_id}")
            not in next_order
        )
    else:
        next_order = list(candidate_order)
        next_order.extend(key for key in state.candidate_order if key not in next_order)
    if len(next_order) != len(set(next_order)) or set(next_order) != known_order:
        raise ValueError(
            "action candidate ordering does not match aggregated candidates"
        )
    accounting = history_entry.candidate_accounting or state.candidate_accounting
    if accounting is None and incoming_candidates:
        proposal_depth = history_entry.proposal.requested_resources.candidate_depth
        accounting = CandidateAccounting(
            requested_candidate_budget=proposal_depth,
            allocated_candidate_depth=proposal_depth,
            attempted_retrieval_depth=None,
            returned_candidate_occurrences=summary.returned_occurrences,
            unique_returned_candidates=summary.unique_returned_candidates,
            previously_seen_candidates=summary.previously_seen_candidates,
            newly_acquired_candidates=summary.newly_acquired_candidates,
            duplicate_candidate_occurrences=summary.duplicate_occurrences,
            unique_returned_documents=len(
                {row.canonical_document_id for row in incoming_candidates}
            ),
            new_unique_documents=summary.new_unique_documents,
        )
    current_resources = state.resource_state
    observed = history_entry.observed_resources
    allocation = history_entry.requested_resources
    previous = current_resources.consumed

    def add_observation(name: str) -> int | float | None:
        old_value = getattr(previous, name)
        observed_value = getattr(observed, name) if observed is not None else None
        requested_value = getattr(allocation, name, 0)
        if observed_value is None:
            if requested_value > 0 or name == "elapsed_seconds":
                return None
            return old_value
        return None if old_value is None else old_value + observed_value

    consumed = ResourceMeasurements(
        **{name: add_observation(name) for name in ResourceMeasurements.model_fields}
    )
    requested = ResourceAllocation(
        **{
            name: getattr(current_resources.requested, name) + getattr(allocation, name)
            for name in ResourceAllocation.model_fields
        }
    )
    # None means the action supplied no context update. The current contract
    # has no separate explicit-clear sentinel, so omitted context preserves the
    # prior context and assessment freshness.
    context_updated = context is not None
    next_context = context if context_updated else state.context
    evidence_changed = summary.newly_acquired_candidates > 0 or (
        context_updated and next_context != state.context
    )
    new_assessment_scope = (
        assessment_scope if assessment_scope is not None else state.assessment_scope
    )
    new_coverage = (
        coverage_assessment
        if coverage_assessment is not None
        else state.coverage_assessment
    )
    new_sufficiency = (
        sufficiency_assessment
        if sufficiency_assessment is not None
        else state.sufficiency_assessment
    )
    scope_changed = new_assessment_scope != state.assessment_scope
    reassessment_required = (
        state.reassessment_required or evidence_changed or scope_changed
    )
    if coverage_assessment is not None:
        reassessment_required = False
    return AdaptiveRetrievalState(
        request=state.request,
        canonical_state_identity=state.canonical_state_identity,
        candidates=aggregated,
        candidate_order=tuple(next_order),
        context=next_context,
        assessment_scope=new_assessment_scope,
        coverage_assessment=new_coverage,
        sufficiency_assessment=new_sufficiency,
        reassessment_required=reassessment_required,
        gaps=state.gaps if gaps is None else gaps,
        action_history=state.action_history + (history_entry,),
        candidate_accounting=accounting,
        candidate_aggregation_history=state.candidate_aggregation_history
        + ((summary,) if incoming_candidates else ()),
        resource_state=ResourceState(requested=requested, consumed=consumed),
        corrective_iteration_count=state.corrective_iteration_count
        + (
            1
            if state.action_history
            and history_entry.proposal.action_type
            not in {"initial_retrieval", "reassess_evidence"}
            else 0
        ),
        progress_history=state.progress_history
        + ((history_entry.progress,) if history_entry.progress else ()),
    )
