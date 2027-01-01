"""Sequential LangGraph execution for validated executable research plans.

Handlers are injected capabilities. This module owns dependency resolution,
dispatch accounting, output-contract validation, and step orchestration only.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from time import perf_counter
from typing import Annotated, Literal, Protocol, TypedDict, get_args
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictInt,
    StringConstraints,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)

from aion.research_plans import (
    Action,
    ActionInputs,
    ClaimInputs,
    ExecutableResearchPlan,
    ExecutableStep,
    OutputReference,
    OutputType,
    ResolvedRetrievalEvidenceInputs,
    RetrievalEvidenceInputs,
    StepExecutionResult,
    StepResourceMeasurements,
)
from aion.retrieval.corpus import LexicalIndexDescriptor
from aion.retrieval.dense import DenseIndexDescriptor, MaterializationObservation
from aion.retrieval.hybrid import HybridRetrievalResult
from aion.retrieval.reranking.engine import LearnedRerankingResult
from aion.retrieval.results import RetrievalResult

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class PlanExecutionBudget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    max_attempted_actions: StrictInt = Field(default=12, ge=1, le=12)


class SourceCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: NonEmpty
    title: NonEmpty | None = None


class SectionDescriptor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    section_id: NonEmpty
    heading: NonEmpty | None = None
    content_type: NonEmpty
    page_number: StrictInt | None = Field(default=None, ge=1)


class ReturnedPassageDescriptor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    passage_id: NonEmpty
    section_id: NonEmpty
    page_number: StrictInt | None = Field(default=None, ge=1)


class CandidateSourcesOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    output_type: Literal["candidate_sources"]
    candidates: tuple[SourceCandidate, ...] = Field(max_length=100)


class InspectedSourceOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    output_type: Literal["inspected_source"]
    source_id: NonEmpty
    title: NonEmpty | None = None


class ExtractedDocumentOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    output_type: Literal["extracted_document"]
    document_id: NonEmpty
    source_id: NonEmpty
    version_id: NonEmpty | None = None
    detected_format: str | None = None
    page_count: StrictInt | None = Field(default=None, ge=0)
    readable_text_available: bool


class SectionInventoryOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    output_type: Literal["section_inventory"]
    source_id: NonEmpty
    sections: tuple[SectionDescriptor, ...] = Field(max_length=500)


class ReturnedPassagesOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    output_type: Literal["returned_passages"]
    source_id: NonEmpty
    passages: tuple[ReturnedPassageDescriptor, ...] = Field(max_length=100)
    registered_evidence_ids: tuple[NonEmpty, ...] = Field(max_length=100)


class NumericalResultOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    output_type: Literal["numerical_result"]
    value: FiniteFloat


class ClaimGenerationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    output_type: Literal["claim_generation_result"]
    claim_ids: tuple[NonEmpty, ...] = Field(max_length=5)
    relationship_count: StrictInt = Field(ge=0, le=20)
    insufficient_evidence: bool
    relationship_status: Literal["unassessed"] = "unassessed"


class CanonicalIngestionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    output_type: Literal["canonical_ingestion"]
    source_id: NonEmpty
    collection_id: NonEmpty
    document_id: NonEmpty
    revision_id: NonEmpty
    metadata_snapshot_id: NonEmpty
    observation_id: NonEmpty
    content_availability: Literal[
        "metadata_only",
        "search_excerpt_only",
        "abstract_available",
        "partial_document_content",
        "full_document_content",
        "content_unavailable",
    ]
    section_count: StrictInt = Field(ge=1)
    revision_reused: bool
    membership_added: bool
    chunking_configuration_id: NonEmpty
    chunks_added: StrictInt = Field(ge=0)


class PreparedRetrievalResourcesOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    output_type: Literal["prepared_retrieval_resources"]
    collection_id: NonEmpty
    retrieval_mode: Literal["sparse", "dense", "hybrid"]
    chunking_configuration_id: NonEmpty
    lexical_configuration_id: NonEmpty | None = None
    lexical_index_identity: NonEmpty | None = None
    dense_configuration_id: NonEmpty | None = None
    dense_index_identity: NonEmpty | None = None
    lexical_descriptor: LexicalIndexDescriptor | None = None
    dense_descriptor: DenseIndexDescriptor | None = None
    chunks_added: StrictInt = Field(ge=0)
    lexical_index_built: bool = False
    dense_index_built: bool = False
    lexical_index_reused: bool = False
    dense_index_reused: bool = False
    embedding_observations: MaterializationObservation | None = None
    elapsed_seconds: FiniteFloat = Field(ge=0)


class ContextCandidateProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    child_id: NonEmpty
    original_rank: StrictInt = Field(ge=1)
    ranking_rank: StrictInt = Field(ge=1)
    retrieval_configuration_id: NonEmpty | None = None
    retrieval_index_identity: NonEmpty | None = None
    retrieval_score: FiniteFloat | None = None
    reranker_rank: StrictInt | None = Field(default=None, ge=1)
    reranker_score: FiniteFloat | None = None
    reranker_score_semantics: NonEmpty | None = None
    reranker_configuration_identity: NonEmpty | None = None
    reranker_model_identity: NonEmpty | None = None
    component_provenance: dict[str, object] = Field(default_factory=dict)


class SelectedCanonicalContextSpan(BaseModel):
    """Small stable descriptor for one selector-authenticated canonical span."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    canonical_evidence_id: NonEmpty
    span_identity: NonEmpty
    source_id: NonEmpty
    document_id: NonEmpty
    revision_id: NonEmpty
    section_id: NonEmpty
    start_offset: StrictInt = Field(ge=0)
    end_offset: StrictInt = Field(gt=0)
    text: NonEmpty
    text_sha256: NonEmpty
    metadata_snapshot_id: NonEmpty | None = None
    child_ids: tuple[NonEmpty, ...]
    source_span_ids: tuple[NonEmpty, ...]
    source_ranks: tuple[StrictInt, ...]
    candidate_provenance: tuple[ContextCandidateProvenance, ...] = ()


class ContextSelectionDecisionObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_span_id: NonEmpty
    child_id: NonEmpty
    input_rank: StrictInt = Field(ge=1)
    status: NonEmpty
    reason: NonEmpty
    resulting_cost: StrictInt = Field(ge=0)
    adapted_span_id: NonEmpty | None = None


class CorpusRetrievalCandidatesOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    output_type: Literal["corpus_retrieval_candidates"]
    result: RetrievalResult | HybridRetrievalResult
    requested_profile: str | None = None
    effective_profile: str = "legacy"
    effective_configuration_identity: NonEmpty | None = None
    effective_configuration: dict[str, object] = Field(default_factory=dict)
    retrieval_level: Literal["passage", "document"] = "passage"
    canonical_state_identity: NonEmpty | None = None
    resources: RetrievalActionResourceObservations = Field(
        default_factory=lambda: RetrievalActionResourceObservations()
    )
    reranking: LearnedRerankingResult | None = None
    context_selection_configuration_identity: NonEmpty | None = None
    selected_context_spans: tuple[SelectedCanonicalContextSpan, ...] = ()
    context_selection_decisions: tuple[ContextSelectionDecisionObservation, ...] = ()
    context_expansion_configuration_identity: NonEmpty | None = None

    @model_serializer(mode="wrap")
    def preserve_legacy_retrieval_output_shape(self, handler):
        payload = handler(self)
        if self.requested_profile is None:
            payload.pop("requested_profile", None)
        if self.effective_profile == "legacy":
            payload.pop("effective_profile", None)
        if self.effective_configuration_identity is None:
            payload.pop("effective_configuration_identity", None)
        if not self.effective_configuration:
            payload.pop("effective_configuration", None)
        if self.retrieval_level == "passage":
            payload.pop("retrieval_level", None)
        if self.canonical_state_identity is None:
            payload.pop("canonical_state_identity", None)
        if self.resources == RetrievalActionResourceObservations():
            payload.pop("resources", None)
        if self.reranking is None:
            payload.pop("reranking", None)
        if self.context_selection_configuration_identity is None:
            payload.pop("context_selection_configuration_identity", None)
        if not self.selected_context_spans:
            payload.pop("selected_context_spans", None)
        if not self.context_selection_decisions:
            payload.pop("context_selection_decisions", None)
        if self.context_expansion_configuration_identity is None:
            payload.pop("context_expansion_configuration_identity", None)
        return payload


class AdaptiveRetrievalOutput(BaseModel):
    """Typed AION-016 terminal state plus selected canonical context handles."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    output_type: Literal["adaptive_retrieval_result"]
    collection_id: NonEmpty
    adaptive_request_id: NonEmpty
    original_query_id: NonEmpty
    exact_input_id: NonEmpty
    effective_configuration_identity: NonEmpty
    canonical_state_identity: NonEmpty
    terminal_outcome: Literal[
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
    terminal_reason: NonEmpty
    requirement_set_id: NonEmpty | None = None
    requirement_completeness: (
        Literal["declared_complete", "possibly_incomplete", "unavailable"] | None
    ) = None
    sufficiency_decision: (
        Literal["sufficient", "insufficient", "unresolved", "assessment_failed"] | None
    ) = None
    adaptive_action_trace: tuple[dict[str, object], ...] = ()
    failure: NonEmpty | None = None
    context_selection_configuration_identity: NonEmpty | None = None
    index_identity: NonEmpty | None = None
    retrieval_level: Literal["passage", "document"] = "passage"
    selected_context_spans: tuple[SelectedCanonicalContextSpan, ...] = ()
    resources: RetrievalActionResourceObservations = Field(
        default_factory=lambda: RetrievalActionResourceObservations()
    )


class RetrievalActionResourceObservations(BaseModel):
    """Retrieval-specific counts; candidate allocations are not work counts."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    retrieval_streams: StrictInt = Field(default=0, ge=0)
    backend_retrieval_operations: StrictInt | None = Field(default=None, ge=0)
    query_embedding_operations: StrictInt | None = Field(default=None, ge=0)
    requested_candidate_occurrences: StrictInt = Field(default=0, ge=0)
    returned_candidate_occurrences: StrictInt = Field(default=0, ge=0)
    unique_canonical_candidates: StrictInt = Field(default=0, ge=0)
    fused_requested_depth: StrictInt | None = Field(default=None, ge=0)
    elapsed_seconds: FiniteFloat | None = Field(default=None, ge=0)
    requested_reranking_pairs: StrictInt | None = Field(default=None, ge=0)
    observed_reranking_pairs: StrictInt | None = Field(default=None, ge=0)
    reranker_invocations: StrictInt | None = Field(default=None, ge=0)
    context_expansion_operations: StrictInt | None = Field(default=None, ge=0)
    assembled_canonical_characters: StrictInt | None = Field(default=None, ge=0)
    unique_canonical_characters: StrictInt | None = Field(default=None, ge=0)
    serialized_context_characters: StrictInt | None = Field(default=None, ge=0)


class RegisteredRetrievalEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    candidate_id: NonEmpty
    evidence_id: NonEmpty
    document_id: NonEmpty
    revision_id: NonEmpty
    section_id: NonEmpty
    start_offset: StrictInt = Field(ge=0)
    end_offset: StrictInt = Field(gt=0)
    source_id: NonEmpty
    retrieval_level: Literal["passage", "document"] | None = None
    candidate_kind: Literal["passage", "document_winning_passage"] | None = None
    hybrid_retrieval_configuration_identity: NonEmpty | None = None
    fusion_configuration_identity: NonEmpty | None = None
    sparse_index_identity: NonEmpty | None = None
    dense_index_identity: NonEmpty | None = None
    hybrid_fused_candidate_identity: NonEmpty | None = None
    hybrid_fused_rank: StrictInt | None = Field(default=None, ge=1)
    hybrid_fused_score: FiniteFloat | None = None
    hybrid_selected_component: Literal["sparse", "dense", "both"] | None = None
    hybrid_sparse_rank: StrictInt | None = Field(default=None, ge=1)
    hybrid_sparse_score: FiniteFloat | None = None
    hybrid_sparse_contribution: FiniteFloat | None = None
    hybrid_dense_rank: StrictInt | None = Field(default=None, ge=1)
    hybrid_dense_score: FiniteFloat | None = None
    hybrid_dense_contribution: FiniteFloat | None = None
    context_span_identity: NonEmpty | None = None
    context_selection_configuration_identity: NonEmpty | None = None
    context_child_ids: tuple[NonEmpty, ...] = ()
    context_source_span_ids: tuple[NonEmpty, ...] = ()
    reranker_configuration_identity: NonEmpty | None = None
    reranker_model_identity: NonEmpty | None = None
    context_candidate_provenance: tuple[ContextCandidateProvenance, ...] = ()
    adaptive_action_provenance: tuple[dict[str, object], ...] = ()

    @model_serializer(mode="wrap")
    def compact_hybrid_provenance(self, handler):
        payload = handler(self)
        for name in (
            "retrieval_level",
            "candidate_kind",
            "hybrid_retrieval_configuration_identity",
            "fusion_configuration_identity",
            "sparse_index_identity",
            "dense_index_identity",
            "hybrid_fused_candidate_identity",
            "hybrid_fused_rank",
            "hybrid_fused_score",
            "hybrid_selected_component",
            "hybrid_sparse_rank",
            "hybrid_sparse_score",
            "hybrid_sparse_contribution",
            "hybrid_dense_rank",
            "hybrid_dense_score",
            "hybrid_dense_contribution",
            "context_span_identity",
            "context_selection_configuration_identity",
            "reranker_configuration_identity",
            "reranker_model_identity",
        ):
            if getattr(self, name) is None:
                payload.pop(name, None)
        if not self.context_child_ids:
            payload.pop("context_child_ids", None)
        if not self.context_source_span_ids:
            payload.pop("context_source_span_ids", None)
        if not self.context_candidate_provenance:
            payload.pop("context_candidate_provenance", None)
        if not self.adaptive_action_provenance:
            payload.pop("adaptive_action_provenance", None)
        return payload


class RegisteredRetrievalEvidenceOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    output_type: Literal["registered_evidence_ids"]
    evidence_ids: tuple[NonEmpty, ...]
    acquisitions: tuple[RegisteredRetrievalEvidence, ...]


type ActionOutput = Annotated[
    (
        CandidateSourcesOutput
        | InspectedSourceOutput
        | ExtractedDocumentOutput
        | SectionInventoryOutput
        | ReturnedPassagesOutput
        | NumericalResultOutput
        | ClaimGenerationOutput
        | CanonicalIngestionOutput
        | PreparedRetrievalResourcesOutput
        | CorpusRetrievalCandidatesOutput
        | AdaptiveRetrievalOutput
        | RegisteredRetrievalEvidenceOutput
    ),
    Field(discriminator="output_type"),
]


class ActionOutcome(BaseModel):
    """A handler's typed output plus non-semantic limits and usage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    output: ActionOutput
    limitations: tuple[NonEmpty, ...] = Field(default_factory=tuple, max_length=20)
    resources: StepResourceMeasurements = Field(
        default_factory=StepResourceMeasurements
    )
    reused_attempt_id: str | None = None
    reused_execution_record: StepExecutionResult | None = None

    @model_validator(mode="after")
    def reuse_fields_agree(self):
        if (self.reused_attempt_id is None) != (self.reused_execution_record is None):
            raise ValueError(
                "reused operation requires its original attempt and record"
            )
        return self


class ExpectedActionFailure(Exception):
    """A declared capability failure that can be represented in the graph."""

    def __init__(
        self,
        category: str,
        message: str,
        *,
        resources: StepResourceMeasurements | None = None,
    ):
        super().__init__(message)
        self.category = category
        self.resources = resources or StepResourceMeasurements()


class InputResolutionError(ValueError):
    """A declared dependency output cannot satisfy a step input."""


class InvalidHandlerOutput(ValueError):
    """A handler returned a value that violates the action output contract."""


class ResolvedReferenceUse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    producer_step_id: NonEmpty
    output_type: OutputType
    requested_selection: str
    selected_output_id: str | None = None
    resolved_input_value: str | float | tuple[str, ...]
    source_id: str | None = None
    document_version_id: str | None = None
    collection_id: str | None = None
    retrieval_configuration_id: str | None = None
    index_identity: str | None = None
    metadata_snapshot_id: str | None = None
    retrieval_level: Literal["passage", "document"] | None = None
    candidate_kind: Literal["passage", "document_winning_passage"] | None = None
    hybrid_retrieval_configuration_identity: str | None = None
    fusion_configuration_identity: str | None = None
    sparse_index_identity: str | None = None
    dense_index_identity: str | None = None
    hybrid_fused_candidate_identity: str | None = None
    hybrid_fused_rank: int | None = None
    hybrid_fused_score: float | None = None
    hybrid_selected_component: Literal["sparse", "dense", "both"] | None = None
    hybrid_sparse_rank: int | None = None
    hybrid_sparse_score: float | None = None
    hybrid_sparse_contribution: float | None = None
    hybrid_dense_rank: int | None = None
    hybrid_dense_score: float | None = None
    hybrid_dense_contribution: float | None = None
    selected_context_span: SelectedCanonicalContextSpan | None = None
    adaptive_action_provenance: tuple[dict[str, object], ...] = ()

    context_selection_configuration_identity: NonEmpty | None = None
    reranker_configuration_identity: NonEmpty | None = None
    reranker_model_identity: NonEmpty | None = None

    @model_serializer(mode="wrap")
    def preserve_operation_v1_representation(self, handler):
        payload = handler(self)
        # These three fields were added after operation-v1. Omit only their
        # absent values so historical references retain their exact shape.
        for name in (
            "retrieval_level",
            "candidate_kind",
            "collection_id",
            "retrieval_configuration_id",
            "index_identity",
            "metadata_snapshot_id",
            "hybrid_retrieval_configuration_identity",
            "fusion_configuration_identity",
            "sparse_index_identity",
            "dense_index_identity",
            "hybrid_fused_candidate_identity",
            "hybrid_fused_rank",
            "hybrid_fused_score",
            "hybrid_selected_component",
            "hybrid_sparse_rank",
            "hybrid_sparse_score",
            "hybrid_sparse_contribution",
            "hybrid_dense_rank",
            "hybrid_dense_score",
            "hybrid_dense_contribution",
            "selected_context_span",
            "context_selection_configuration_identity",
            "reranker_configuration_identity",
            "reranker_model_identity",
        ):
            if getattr(self, name) is None:
                payload.pop(name, None)
        if not self.adaptive_action_provenance:
            payload.pop("adaptive_action_provenance", None)
        return payload


class UnresolvedSelectionRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    step_id: NonEmpty
    consumer_step_id: NonEmpty
    output_type: OutputType
    reason: NonEmpty


class PlanExecutionEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sequence: StrictInt = Field(ge=0)
    event: NonEmpty
    step_id: str | None = None
    detail: NonEmpty | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("timestamp")
    @classmethod
    def timestamp_is_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")
        return value.astimezone(UTC)


class PlanExecutionResources(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    handler_dispatches: StrictInt = Field(ge=0)
    completed_actions: StrictInt = Field(ge=0)
    failed_actions: StrictInt = Field(ge=0)
    model_invocations: StrictInt | None = Field(default=0, ge=0)
    tool_requests: StrictInt | None = Field(default=0, ge=0)
    http_requests: StrictInt | None = Field(default=0, ge=0)
    input_tokens: StrictInt | None = Field(default=0, ge=0)
    output_tokens: StrictInt | None = Field(default=0, ge=0)
    action_elapsed_ms: FiniteFloat = Field(ge=0)


class StepOutputSummary(BaseModel):
    """Small result-facing summary; never duplicates full source content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    step_id: NonEmpty
    output_type: OutputType
    output_count: StrictInt = Field(ge=0)
    output_references: tuple[NonEmpty, ...] = ()
    numerical_value: FiniteFloat | None = None
    document_version_id: NonEmpty | None = None
    readable_text_available: bool | None = None
    page_count: StrictInt | None = Field(default=None, ge=0)
    registered_evidence_ids: tuple[NonEmpty, ...] = ()
    requested_profile: str | None = None
    effective_profile: str | None = None
    effective_configuration_identity: str | None = None
    adaptive_terminal_outcome: str | None = None
    adaptive_sufficiency_decision: str | None = None

    @model_serializer(mode="wrap")
    def preserve_legacy_summary_shape(self, handler):
        payload = handler(self)
        for name in (
            "requested_profile",
            "effective_profile",
            "effective_configuration_identity",
            "adaptive_terminal_outcome",
            "adaptive_sufficiency_decision",
        ):
            if getattr(self, name) is None:
                payload.pop(name, None)
        return payload


class PlanExecutionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: NonEmpty
    plan_id: NonEmpty
    status: Literal[
        "completed", "partially_completed", "failed", "blocked", "budget_exhausted"
    ]
    step_results: tuple[StepExecutionResult, ...]
    output_summaries: tuple[StepOutputSummary, ...] = ()
    dispatch_order: tuple[NonEmpty, ...]
    resolved_reference_uses: tuple[ResolvedReferenceUse, ...] = ()
    unresolved_selections: tuple[UnresolvedSelectionRequirement, ...] = ()
    budget: PlanExecutionBudget
    budget_stopped_step_ids: tuple[NonEmpty, ...] = ()
    resources: PlanExecutionResources
    limitations: tuple[NonEmpty, ...] = ()
    history: tuple[PlanExecutionEvent, ...] = ()
    scientific_validity: Literal["not_assessed"] = "not_assessed"


class ActionExecutionContext(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: NonEmpty
    plan_id: NonEmpty
    resolved_references: tuple[ResolvedReferenceUse, ...] = ()
    remaining_action_budget: StrictInt = Field(default=12, ge=0)


class ActionHandler(Protocol):
    def __call__(
        self,
        step: ExecutableStep,
        inputs: ActionInputs,
        context: ActionExecutionContext,
    ) -> ActionOutcome: ...


class PlanExecutionState(TypedDict):
    run_id: str
    plan: ExecutableResearchPlan
    budget: PlanExecutionBudget
    status: str
    step_results: dict[str, StepExecutionResult]
    step_outputs: dict[str, ActionOutput]
    current_step_id: str | None
    resolved_inputs: ActionInputs | None
    resolved_references: list[ResolvedReferenceUse]
    reference_history: list[ResolvedReferenceUse]
    dispatch_order: list[str]
    attempted_action_count: int
    budget_stopped_step_ids: list[str]
    unresolved_selections: list[UnresolvedSelectionRequirement]
    history: list[PlanExecutionEvent]
    limitations: list[str]
    model_invocations: int | None
    tool_requests: int | None
    http_requests: int | None
    input_tokens: int | None
    output_tokens: int | None
    resource_known: dict[str, bool]
    action_elapsed_ms: float


def _output_type(output: ActionOutput) -> str:
    return output.output_type


def _retrieval_passage_references(result):
    """Expose exact passages selectable from sparse, dense, or hybrid results."""
    if isinstance(result, RetrievalResult):
        if result.request.document_top_k is not None:
            return tuple(item.best_chunk for item in result.document_hits)
        return result.hits
    if not isinstance(result, HybridRetrievalResult):
        return ()
    selected = {}
    for candidate in result.ranked:
        components = (candidate.sparse, candidate.dense)
        if candidate.level == "passage":
            components = (candidate.sparse or candidate.dense,)
        for component in components:
            if component is not None and component.winning_passage is not None:
                hit = component.winning_passage
                selected.setdefault(hit.chunk.chunk_id, hit)
    return tuple(selected.values())


def _output_count(output: ActionOutput) -> int:
    if isinstance(output, CandidateSourcesOutput):
        return len(output.candidates)
    if isinstance(
        output, (InspectedSourceOutput, ExtractedDocumentOutput, NumericalResultOutput)
    ):
        return 1
    if isinstance(output, SectionInventoryOutput):
        return len(output.sections)
    if isinstance(output, ReturnedPassagesOutput):
        return len(output.passages)
    if isinstance(output, CorpusRetrievalCandidatesOutput):
        return len(_retrieval_passage_references(output.result))
    if isinstance(output, AdaptiveRetrievalOutput):
        return len(output.selected_context_spans)
    if isinstance(output, RegisteredRetrievalEvidenceOutput):
        return len(output.evidence_ids)
    if isinstance(output, ClaimGenerationOutput):
        return len(output.claim_ids)
    return 1


def _output_references(output: ActionOutput) -> tuple[str, ...]:
    if isinstance(output, CandidateSourcesOutput):
        return tuple(item.source_id for item in output.candidates)
    if isinstance(output, InspectedSourceOutput):
        return (output.source_id,)
    if isinstance(output, ExtractedDocumentOutput):
        return (output.document_id,)
    if isinstance(output, SectionInventoryOutput):
        return tuple(item.section_id for item in output.sections)
    if isinstance(output, ReturnedPassagesOutput):
        return tuple(
            dict.fromkeys(
                [item.passage_id for item in output.passages]
                + list(output.registered_evidence_ids)
            )
        )
    if isinstance(output, AdaptiveRetrievalOutput):
        return tuple(
            item.canonical_evidence_id for item in output.selected_context_spans
        )
    if isinstance(output, CorpusRetrievalCandidatesOutput):
        return tuple(
            hit.chunk.chunk_id for hit in _retrieval_passage_references(output.result)
        ) + tuple(
            item.canonical_evidence_id
            for item in output.selected_context_spans
            if item.canonical_evidence_id is not None
        )
    if isinstance(output, RegisteredRetrievalEvidenceOutput):
        return output.evidence_ids
    if isinstance(output, CanonicalIngestionOutput):
        return (output.revision_id,)
    if isinstance(output, PreparedRetrievalResourcesOutput):
        return tuple(
            item
            for item in (
                output.lexical_configuration_id,
                output.lexical_index_identity,
                output.dense_configuration_id,
                output.dense_index_identity,
            )
            if isinstance(item, str)
        )
    if isinstance(output, ClaimGenerationOutput):
        return output.claim_ids
    return ()


def _values_for_reference(output: ActionOutput, reference: OutputReference):
    auxiliary_evidence_ids = (
        isinstance(output, ReturnedPassagesOutput)
        and reference.output_type == "registered_evidence_ids"
    )
    if output.output_type != reference.output_type and not auxiliary_evidence_ids:
        raise InputResolutionError(
            f"step {reference.step_id} output is {output.output_type}, not {reference.output_type}"
        )
    if isinstance(output, CandidateSourcesOutput):
        return [(item.source_id, item) for item in output.candidates]
    if isinstance(output, InspectedSourceOutput):
        return [(output.source_id, output)]
    if isinstance(output, ExtractedDocumentOutput):
        return [(output.document_id, output)]
    if isinstance(output, SectionInventoryOutput):
        return [(item.section_id, item) for item in output.sections]
    if isinstance(output, ReturnedPassagesOutput):
        if reference.output_type == "registered_evidence_ids":
            return [(item, item) for item in output.registered_evidence_ids]
        return [(item.passage_id, item) for item in output.passages]
    if isinstance(output, CorpusRetrievalCandidatesOutput):
        return [
            (item.chunk.chunk_id, item)
            for item in _retrieval_passage_references(output.result)
        ] + [
            (item.canonical_evidence_id, item)
            for item in output.selected_context_spans
            if item.canonical_evidence_id is not None
        ]
    if isinstance(output, AdaptiveRetrievalOutput):
        return [
            (item.canonical_evidence_id, item) for item in output.selected_context_spans
        ]
    if isinstance(output, PreparedRetrievalResourcesOutput):
        return [
            (identity, identity)
            for identity in (
                output.lexical_configuration_id,
                output.lexical_index_identity,
                output.dense_configuration_id,
                output.dense_index_identity,
            )
            if identity is not None
        ]
    if isinstance(output, RegisteredRetrievalEvidenceOutput):
        return [(item, item) for item in output.evidence_ids]
    if isinstance(output, NumericalResultOutput):
        return [(None, output)]
    if isinstance(output, ClaimGenerationOutput):
        return [(item, item) for item in output.claim_ids]
    raise InputResolutionError(
        f"output category {reference.output_type} is unavailable"
    )


def _resolve_reference(
    reference: OutputReference,
    *,
    target_field: str,
    consumer_step_id: str,
    step_results: Mapping[str, StepExecutionResult],
    step_outputs: Mapping[str, ActionOutput],
) -> tuple[object, ResolvedReferenceUse]:
    result = step_results.get(reference.step_id)
    if result is None or result.status != "completed":
        raise InputResolutionError(
            f"dependency {reference.step_id} did not complete successfully"
        )
    output = step_outputs.get(reference.step_id)
    if output is None:
        raise InputResolutionError(
            f"dependency {reference.step_id} completed without the referenced output"
        )
    options = _values_for_reference(output, reference)
    if reference.selection == "unresolved":
        raise _UnresolvedSelection(
            reference,
            consumer_step_id,
            "selection is explicitly unresolved; executor will not choose an item",
        )
    if reference.selection == "all":
        if target_field != "evidence_ids":
            raise InputResolutionError("all selection is only valid for evidence_ids")
        selected_ids = tuple(str(item[0]) for item in options)
        if not selected_ids:
            raise InputResolutionError(
                f"dependency {reference.step_id} returned an empty {reference.output_type} output"
            )
        use = ResolvedReferenceUse(
            producer_step_id=reference.step_id,
            output_type=reference.output_type,
            requested_selection=reference.selection,
            resolved_input_value=selected_ids,
        )
        return selected_ids, use
    if not options:
        raise InputResolutionError(
            f"dependency {reference.step_id} returned an empty {reference.output_type} output"
        )
    if reference.selection == "first_result":
        selected_id, selected = options[0]
    else:
        match = next(
            (pair for pair in options if pair[0] == reference.selected_id), None
        )
        if match is None:
            raise InputResolutionError(
                f"selected identifier {reference.selected_id} is not present in {reference.output_type}"
            )
        selected_id, selected = match
    if isinstance(output, NumericalResultOutput):
        value: object = output.value
    elif target_field == "source_id" and isinstance(selected, ExtractedDocumentOutput):
        # Carry the owning source ID to source-oriented handlers while retaining
        # the exact document/version selection in resolved_references.
        value = selected.source_id
    elif target_field in {"evidence_ids", "section_ids"}:
        value = (str(selected_id),)
    elif isinstance(selected, SourceCandidate):
        value = selected.source_id
    elif isinstance(selected, SectionDescriptor):
        value = selected.section_id
    elif isinstance(selected, ReturnedPassageDescriptor):
        value = selected.passage_id
    else:
        value = str(selected_id)
    hybrid_candidate = None
    selected_sparse = selected_dense = None
    if isinstance(output, CorpusRetrievalCandidatesOutput) and isinstance(
        output.result, HybridRetrievalResult
    ):
        for candidate in output.result.ranked:
            sparse_passage = (
                candidate.sparse.winning_passage
                if candidate.sparse is not None
                else None
            )
            dense_passage = (
                candidate.dense.winning_passage if candidate.dense is not None else None
            )
            if candidate.identity == selected_id or any(
                passage is not None and passage.chunk.chunk_id == selected_id
                for passage in (sparse_passage, dense_passage)
            ):
                hybrid_candidate = candidate
                selected_sparse = (
                    candidate.sparse
                    if sparse_passage is not None
                    and sparse_passage.chunk.chunk_id == selected_id
                    else None
                )
                selected_dense = (
                    candidate.dense
                    if dense_passage is not None
                    and dense_passage.chunk.chunk_id == selected_id
                    else None
                )
                break
    use = ResolvedReferenceUse(
        producer_step_id=reference.step_id,
        output_type=reference.output_type,
        requested_selection=reference.selection,
        selected_output_id=selected_id,
        resolved_input_value=value if isinstance(value, (str, float)) else tuple(value),
        source_id=(
            selected.source_id
            if isinstance(selected, ExtractedDocumentOutput)
            else None
        ),
        document_version_id=(
            selected.version_id
            if isinstance(selected, ExtractedDocumentOutput)
            else None
        ),
        collection_id=(
            output.result.request.collection_id
            if isinstance(output, CorpusRetrievalCandidatesOutput)
            else output.collection_id
            if isinstance(output, AdaptiveRetrievalOutput)
            else None
        ),
        retrieval_configuration_id=(
            (
                output.result.hybrid_retrieval_configuration_identity
                if isinstance(output.result, HybridRetrievalResult)
                else output.result.request.configuration_id
            )
            if isinstance(output, CorpusRetrievalCandidatesOutput)
            else output.effective_configuration_identity
            if isinstance(output, AdaptiveRetrievalOutput)
            else None
        ),
        index_identity=(
            output.result.index_identity
            if isinstance(output, CorpusRetrievalCandidatesOutput)
            and isinstance(output.result, RetrievalResult)
            else output.index_identity
            if isinstance(output, AdaptiveRetrievalOutput)
            else None
        ),
        metadata_snapshot_id=(
            selected.chunk.metadata_snapshot_id
            if hasattr(selected, "chunk")
            and isinstance(output, CorpusRetrievalCandidatesOutput)
            else selected.metadata_snapshot_id
            if isinstance(selected, SelectedCanonicalContextSpan)
            else None
        ),
        retrieval_level=(
            output.retrieval_level
            if isinstance(output, CorpusRetrievalCandidatesOutput)
            else output.retrieval_level
            if isinstance(output, AdaptiveRetrievalOutput)
            else None
        ),
        candidate_kind=(
            "document_winning_passage"
            if isinstance(output, CorpusRetrievalCandidatesOutput)
            and output.retrieval_level == "document"
            else "passage"
            if isinstance(output, CorpusRetrievalCandidatesOutput)
            else None
        ),
        hybrid_retrieval_configuration_identity=(
            output.result.hybrid_retrieval_configuration_identity
            if isinstance(output, CorpusRetrievalCandidatesOutput)
            and isinstance(output.result, HybridRetrievalResult)
            else None
        ),
        fusion_configuration_identity=(
            output.result.fusion_configuration_identity
            if isinstance(output, CorpusRetrievalCandidatesOutput)
            and isinstance(output.result, HybridRetrievalResult)
            else None
        ),
        sparse_index_identity=(
            output.result.sparse_index_identity
            if isinstance(output, CorpusRetrievalCandidatesOutput)
            and isinstance(output.result, HybridRetrievalResult)
            else None
        ),
        dense_index_identity=(
            output.result.dense_index_identity
            if isinstance(output, CorpusRetrievalCandidatesOutput)
            and isinstance(output.result, HybridRetrievalResult)
            else None
        ),
        hybrid_fused_candidate_identity=(
            hybrid_candidate.identity if hybrid_candidate is not None else None
        ),
        hybrid_fused_rank=(
            hybrid_candidate.rank if hybrid_candidate is not None else None
        ),
        hybrid_fused_score=(
            hybrid_candidate.fused_score if hybrid_candidate is not None else None
        ),
        hybrid_selected_component=(
            "both"
            if selected_sparse is not None and selected_dense is not None
            else "sparse"
            if selected_sparse is not None
            else "dense"
            if selected_dense is not None
            else None
        ),
        hybrid_sparse_rank=selected_sparse.rank if selected_sparse else None,
        hybrid_sparse_score=selected_sparse.original_score if selected_sparse else None,
        hybrid_sparse_contribution=selected_sparse.contribution
        if selected_sparse
        else None,
        hybrid_dense_rank=selected_dense.rank if selected_dense else None,
        hybrid_dense_score=selected_dense.original_score if selected_dense else None,
        hybrid_dense_contribution=selected_dense.contribution
        if selected_dense
        else None,
        selected_context_span=(
            selected
            if isinstance(selected, SelectedCanonicalContextSpan)
            and isinstance(
                output, (CorpusRetrievalCandidatesOutput, AdaptiveRetrievalOutput)
            )
            else None
        ),
        adaptive_action_provenance=(
            output.adaptive_action_trace
            if isinstance(output, AdaptiveRetrievalOutput)
            and isinstance(selected, SelectedCanonicalContextSpan)
            else ()
        ),
        context_selection_configuration_identity=(
            output.context_selection_configuration_identity
            if isinstance(output, CorpusRetrievalCandidatesOutput)
            and output.context_selection_configuration_identity is not None
            and isinstance(selected, SelectedCanonicalContextSpan)
            else output.context_selection_configuration_identity
            if isinstance(output, AdaptiveRetrievalOutput)
            and isinstance(selected, SelectedCanonicalContextSpan)
            and selected.source_span_ids
            else None
        ),
        reranker_configuration_identity=(
            output.reranking.scoring_configuration_identity
            if isinstance(output, CorpusRetrievalCandidatesOutput)
            and output.reranking is not None
            else None
        ),
        reranker_model_identity=(
            output.reranking.model_identity.model_id
            if isinstance(output, CorpusRetrievalCandidatesOutput)
            and output.reranking is not None
            else None
        ),
    )
    return value, use


class _UnresolvedSelection(InputResolutionError):
    def __init__(self, reference: OutputReference, consumer_step_id: str, message: str):
        super().__init__(message)
        self.reference = reference
        self.consumer_step_id = consumer_step_id


def _resolve_inputs(state: PlanExecutionState, step: ExecutableStep):
    uses: list[ResolvedReferenceUse] = []

    def resolve(value: object, field_name: str):
        if isinstance(value, OutputReference):
            resolved, use = _resolve_reference(
                value,
                target_field=field_name,
                consumer_step_id=step.step_id,
                step_results=state["step_results"],
                step_outputs=state["step_outputs"],
            )
            uses.append(use)
            return resolved
        if isinstance(value, tuple):
            return tuple(resolve(item, field_name) for item in value)
        return value

    values = {}
    for field_name, value in step.inputs:
        if (
            isinstance(step.inputs, RetrievalEvidenceInputs)
            and field_name == "candidate_ids"
        ):
            raw = value if isinstance(value, tuple) else (value,)
            resolved_ids = []
            for reference in raw:
                if reference.selection != "selected_context":
                    resolved_ids.append(resolve(reference, field_name))
                    continue
                dependency = state["step_outputs"].get(reference.step_id)
                if not isinstance(
                    dependency,
                    (CorpusRetrievalCandidatesOutput, AdaptiveRetrievalOutput),
                ):
                    raise InputResolutionError(
                        "selected_context dependency has no authenticated context output"
                    )
                if state["step_results"][reference.step_id].status != "completed":
                    raise InputResolutionError(
                        f"dependency {reference.step_id} did not complete successfully"
                    )
                if not dependency.selected_context_spans:
                    raise InputResolutionError(
                        f"dependency {reference.step_id} returned no selected context"
                    )
                for span in dependency.selected_context_spans:
                    concrete = reference.model_copy(
                        update={
                            "selection": "explicit_id",
                            "selected_id": span.canonical_evidence_id,
                        }
                    )
                    selected_id, use = _resolve_reference(
                        concrete,
                        target_field=field_name,
                        consumer_step_id=step.step_id,
                        step_results=state["step_results"],
                        step_outputs=state["step_outputs"],
                    )
                    resolved_ids.append(selected_id)
                    uses.append(use)
            values[field_name] = tuple(resolved_ids)
            continue
        if isinstance(step.inputs, ClaimInputs) and field_name == "evidence_ids":
            raw = value if isinstance(value, tuple) else (value,)
            flattened = []
            for item in raw:
                resolved_item = resolve(item, field_name)
                flattened.extend(
                    resolved_item
                    if isinstance(resolved_item, tuple)
                    else (resolved_item,)
                )
            values[field_name] = tuple(dict.fromkeys(flattened))
        else:
            values[field_name] = resolve(value, field_name)
    model_type = type(step.inputs)
    if model_type is RetrievalEvidenceInputs:
        # The plan contract requires OutputReference values. Resolution replaces
        # them with IDs internally; retain the resolved model without treating
        # those trusted executor-produced values as literal plan input.
        return ResolvedRetrievalEvidenceInputs.model_validate(values), uses
    return model_type.model_validate(values), uses


def _append_event(state: PlanExecutionState, event: str, step_id=None, detail=None):
    return state["history"] + [
        PlanExecutionEvent(
            sequence=len(state["history"]), event=event, step_id=step_id, detail=detail
        )
    ]


def _with_measurement(state: PlanExecutionState, resources: StepResourceMeasurements):
    state_updates: dict[str, object] = {}
    known_fields = dict(state["resource_known"])
    for field_name in (
        "model_invocations",
        "tool_requests",
        "http_requests",
        "input_tokens",
        "output_tokens",
    ):
        state_key = field_name
        amount = getattr(resources, field_name)
        known = known_fields[field_name]
        if amount is None:
            known_fields[field_name] = False
            state_updates[state_key] = None
        elif known and state[state_key] is not None:
            state_updates[state_key] = state[state_key] + amount
        else:
            state_updates[state_key] = None
    state_updates["resource_known"] = known_fields
    return state_updates


def _step_result(
    step: ExecutableStep,
    status: str,
    *,
    output: ActionOutput | None = None,
    limitations: tuple[str, ...] = (),
    failure_category: str | None = None,
    resources: StepResourceMeasurements | None = None,
    run_id: str,
) -> StepExecutionResult:
    observed_resources = resources or StepResourceMeasurements()
    if output is not None:
        if isinstance(
            output, (AdaptiveRetrievalOutput, CorpusRetrievalCandidatesOutput)
        ):
            nested = output.resources
            observed_resources = observed_resources.model_copy(
                update={
                    "retrieval_streams": nested.retrieval_streams,
                    "backend_retrieval_operations": nested.backend_retrieval_operations,
                    "query_embedding_operations": nested.query_embedding_operations,
                    "requested_candidate_occurrences": nested.requested_candidate_occurrences,
                    "returned_candidate_occurrences": nested.returned_candidate_occurrences,
                    "unique_canonical_candidates": nested.unique_canonical_candidates,
                    "observed_reranking_pairs": nested.observed_reranking_pairs,
                    "reranker_invocations": nested.reranker_invocations,
                }
            )
            if nested.serialized_context_characters is not None:
                observed_resources = observed_resources.model_copy(
                    update={
                        "serialized_context_characters": nested.serialized_context_characters
                    }
                )
        elif isinstance(output, PreparedRetrievalResourcesOutput):
            materialization = output.embedding_observations
            if materialization is not None:
                observed_resources = observed_resources.model_copy(
                    update={
                        "document_embedding_provider_invocations": materialization.inference_calls,
                        "reused_cached_embeddings": materialization.reused_vectors,
                    }
                )
        elif isinstance(output, RegisteredRetrievalEvidenceOutput):
            observed_resources = observed_resources.model_copy(
                update={"evidence_records_registered": len(output.acquisitions)}
            )

    return StepExecutionResult(
        step_id=step.step_id,
        action=step.action,
        status=status,
        output_type=output.output_type if output is not None else None,
        output_references=_output_references(output) if output is not None else (),
        output_count=_output_count(output) if output is not None else None,
        limitations=limitations,
        failure_category=failure_category,
        resources=observed_resources,
        run_id=run_id,
    )


def initial_plan_execution_state(
    plan: ExecutableResearchPlan,
    *,
    run_id: str | None = None,
    budget: PlanExecutionBudget | None = None,
) -> PlanExecutionState:
    """Create fresh mutable state for one independent plan execution."""
    validated = ExecutableResearchPlan.model_validate(plan.model_dump(mode="python"))
    execution_id = run_id or uuid4().hex
    chosen_budget = budget or PlanExecutionBudget()
    if not execution_id.strip():
        raise ValueError("run_id must be nonempty")
    return {
        "run_id": execution_id,
        "plan": validated,
        "budget": chosen_budget,
        "status": "pending",
        "step_results": {
            step.step_id: _step_result(step, "pending", run_id=execution_id)
            for step in validated.steps
        },
        "step_outputs": {},
        "current_step_id": None,
        "resolved_inputs": None,
        "resolved_references": [],
        "reference_history": [],
        "dispatch_order": [],
        "attempted_action_count": 0,
        "budget_stopped_step_ids": [],
        "unresolved_selections": [],
        "history": [],
        "limitations": list(validated.limitations),
        "model_invocations": 0,
        "tool_requests": 0,
        "http_requests": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "resource_known": {
            "model_invocations": True,
            "tool_requests": True,
            "http_requests": True,
            "input_tokens": True,
            "output_tokens": True,
        },
        "action_elapsed_ms": 0.0,
    }


def _overall_status(state: PlanExecutionState) -> str:
    if state["budget_stopped_step_ids"]:
        return "budget_exhausted"
    required = [step for step in state["plan"].steps if step.required]
    results = state["step_results"]
    if any(results[step.step_id].status == "failed" for step in required):
        return "failed"
    if any(
        results[step.step_id].status in {"blocked", "pending", "running"}
        for step in required
    ):
        return "blocked"
    if any(
        result.status in {"failed", "blocked", "skipped", "pending"}
        for result in results.values()
    ):
        return "partially_completed"
    return "completed"


def _build_result(state: PlanExecutionState) -> PlanExecutionResult:
    plan = state["plan"]
    ordered_results = tuple(
        state["step_results"][step_id] for step_id in plan.execution_order()
    )
    resources = PlanExecutionResources(
        handler_dispatches=state["attempted_action_count"],
        completed_actions=sum(item.status == "completed" for item in ordered_results),
        failed_actions=sum(item.status == "failed" for item in ordered_results),
        model_invocations=state["model_invocations"],
        tool_requests=state["tool_requests"],
        http_requests=state["http_requests"],
        input_tokens=state["input_tokens"],
        output_tokens=state["output_tokens"],
        action_elapsed_ms=state["action_elapsed_ms"],
    )
    summaries = tuple(
        _summarise_output(step_id, state["step_outputs"][step_id])
        for step_id in state["dispatch_order"]
        if step_id in state["step_outputs"]
    )
    return PlanExecutionResult(
        run_id=state["run_id"],
        plan_id=plan.plan_id,
        status=_overall_status(state),
        step_results=ordered_results,
        output_summaries=summaries,
        dispatch_order=tuple(state["dispatch_order"]),
        resolved_reference_uses=tuple(state["reference_history"]),
        unresolved_selections=tuple(state["unresolved_selections"]),
        budget=state["budget"],
        budget_stopped_step_ids=tuple(state["budget_stopped_step_ids"]),
        resources=resources,
        limitations=tuple(state["limitations"]),
        history=tuple(state["history"]),
    )


def _summarise_output(step_id: str, output: ActionOutput) -> StepOutputSummary:
    kwargs: dict[str, object] = {}
    if isinstance(output, NumericalResultOutput):
        kwargs["numerical_value"] = output.value
    elif isinstance(output, ExtractedDocumentOutput):
        kwargs["document_version_id"] = output.version_id
        kwargs["readable_text_available"] = output.readable_text_available
        kwargs["page_count"] = output.page_count
    elif isinstance(output, ReturnedPassagesOutput):
        kwargs["registered_evidence_ids"] = output.registered_evidence_ids
    elif isinstance(output, RegisteredRetrievalEvidenceOutput):
        kwargs["registered_evidence_ids"] = output.evidence_ids
    elif isinstance(output, CorpusRetrievalCandidatesOutput):
        kwargs["requested_profile"] = output.requested_profile
        kwargs["effective_profile"] = output.effective_profile
        kwargs["effective_configuration_identity"] = (
            output.effective_configuration_identity
        )
    elif isinstance(output, AdaptiveRetrievalOutput):
        kwargs["requested_profile"] = "adaptive"
        kwargs["effective_profile"] = "adaptive"
        kwargs["effective_configuration_identity"] = (
            output.effective_configuration_identity
        )
        kwargs["adaptive_terminal_outcome"] = output.terminal_outcome
        kwargs["adaptive_sufficiency_decision"] = output.sufficiency_decision
    return StepOutputSummary(
        step_id=step_id,
        output_type=output.output_type,
        output_count=_output_count(output),
        output_references=_output_references(output),
        **kwargs,
    )


def build_research_plan_graph(
    handlers: Mapping[Action, ActionHandler | Callable],
) -> object:
    """Build one reusable sequential executor graph around injected handlers."""
    handler_map = dict(handlers)
    supported_actions = set(get_args(Action))
    unknown_actions = set(handler_map) - supported_actions
    if unknown_actions:
        raise ValueError(f"unknown action handler keys: {sorted(unknown_actions)}")
    non_callable = [
        action for action, handler in handler_map.items() if not callable(handler)
    ]
    if non_callable:
        raise TypeError(f"action handlers must be callable: {sorted(non_callable)}")

    def initialise(state: PlanExecutionState):
        plan = ExecutableResearchPlan.model_validate(
            state["plan"].model_dump(mode="python")
        )
        event = PlanExecutionEvent(
            sequence=0,
            event="initialised",
            detail=f"Validated plan {plan.plan_id} for run {state['run_id']}.",
        )
        return {"plan": plan, "status": "running", "history": [event]}

    def validate_capabilities(state: PlanExecutionState):
        results = dict(state["step_results"])
        limitations = list(state["limitations"])
        history = list(state["history"])
        for step in state["plan"].steps:
            if step.action in handler_map:
                continue
            message = f"No action handler is configured for {step.action}."
            limitations.append(message)
            status = "failed" if step.required else "skipped"
            results[step.step_id] = _step_result(
                step,
                status,
                limitations=(message,),
                failure_category="missing_handler" if status == "failed" else None,
                run_id=state["run_id"],
            )
            history.append(
                PlanExecutionEvent(
                    sequence=len(history),
                    event="capability_unavailable",
                    step_id=step.step_id,
                    detail=message,
                )
            )
        return {"step_results": results, "limitations": limitations, "history": history}

    def select_step(state: PlanExecutionState):
        results = dict(state["step_results"])
        history = list(state["history"])
        # Propagate terminal dependency failures in plan order; this also
        # handles transitive blocking in the same deterministic pass.
        for step_id in state["plan"].execution_order():
            step = next(step for step in state["plan"].steps if step.step_id == step_id)
            if results[step_id].status != "pending":
                continue
            failed_dependencies = [
                dependency
                for dependency in step.dependencies
                if results[dependency].status in {"failed", "blocked", "skipped"}
            ]
            if failed_dependencies:
                reason = "Required dependency did not complete: " + ", ".join(
                    failed_dependencies
                )
                results[step_id] = _step_result(
                    step, "blocked", limitations=(reason,), run_id=state["run_id"]
                )
                history.append(
                    PlanExecutionEvent(
                        sequence=len(history),
                        event="dependency_blocked",
                        step_id=step_id,
                        detail=reason,
                    )
                )
        ready = [
            step
            for step in state["plan"].steps
            if results[step.step_id].status == "pending"
            and all(
                results[dependency].status == "completed"
                for dependency in step.dependencies
            )
        ]
        if (
            state["attempted_action_count"] >= state["budget"].max_attempted_actions
            and ready
        ):
            stopped = tuple(
                step.step_id
                for step in state["plan"].steps
                if results[step.step_id].status == "pending"
            )
            history.append(
                PlanExecutionEvent(
                    sequence=len(history),
                    event="budget_exhausted",
                    detail=f"Attempted-action budget reached; pending steps retained: {', '.join(stopped)}",
                )
            )
            return {
                "step_results": results,
                "history": history,
                "budget_stopped_step_ids": list(stopped),
                "current_step_id": None,
                "status": "budget_exhausted",
            }
        if ready:
            selected = ready[0]
            history.append(
                PlanExecutionEvent(
                    sequence=len(history),
                    event="step_selected",
                    step_id=selected.step_id,
                    detail="Selected first ready step in stable plan order.",
                )
            )
            return {
                "step_results": results,
                "history": history,
                "current_step_id": selected.step_id,
                "resolved_inputs": None,
                "resolved_references": [],
                "reference_history": [],
                "status": "running",
            }
        pending = [
            step
            for step in state["plan"].steps
            if results[step.step_id].status == "pending"
        ]
        # A valid DAG with no ready step can only remain pending if a required
        # output was unavailable or an implementation invariant was violated.
        for step in pending:
            reason = "No dependency-satisfied execution path remains for this step."
            results[step.step_id] = _step_result(
                step, "blocked", limitations=(reason,), run_id=state["run_id"]
            )
            history.append(
                PlanExecutionEvent(
                    sequence=len(history),
                    event="step_blocked",
                    step_id=step.step_id,
                    detail=reason,
                )
            )
        return {
            "step_results": results,
            "history": history,
            "current_step_id": None,
            "status": _overall_status({**state, "step_results": results}),
        }

    def route_selected(state: PlanExecutionState):
        return "resolve_inputs" if state["current_step_id"] else "finalise"

    def resolve_inputs(state: PlanExecutionState):
        step = next(
            item
            for item in state["plan"].steps
            if item.step_id == state["current_step_id"]
        )
        history = list(state["history"])
        unresolved = list(state["unresolved_selections"])
        results = dict(state["step_results"])
        try:
            resolved, uses = _resolve_inputs(state, step)
        except _UnresolvedSelection as error:
            requirement = UnresolvedSelectionRequirement(
                step_id=error.reference.step_id,
                consumer_step_id=error.consumer_step_id,
                output_type=error.reference.output_type,
                reason=str(error),
            )
            unresolved.append(requirement)
            reason = f"Unresolved selection from {error.reference.step_id}: {error}"
            results[step.step_id] = _step_result(
                step, "blocked", limitations=(reason,), run_id=state["run_id"]
            )
            history.append(
                PlanExecutionEvent(
                    sequence=len(history),
                    event="selection_unresolved",
                    step_id=step.step_id,
                    detail=reason,
                )
            )
            return {
                "step_results": results,
                "unresolved_selections": unresolved,
                "history": history,
                "current_step_id": None,
            }
        except InputResolutionError as error:
            reason = str(error)
            results[step.step_id] = _step_result(
                step, "blocked", limitations=(reason,), run_id=state["run_id"]
            )
            history.append(
                PlanExecutionEvent(
                    sequence=len(history),
                    event="input_resolution_failed",
                    step_id=step.step_id,
                    detail=reason,
                )
            )
            return {
                "step_results": results,
                "history": history,
                "current_step_id": None,
            }
        history.append(
            PlanExecutionEvent(
                sequence=len(history),
                event="inputs_resolved",
                step_id=step.step_id,
                detail=f"Resolved {len(uses)} dependency output reference(s).",
            )
        )
        return {
            "resolved_inputs": resolved,
            "resolved_references": uses,
            "reference_history": state["reference_history"] + uses,
            "history": history,
        }

    def route_resolution(state: PlanExecutionState):
        if state["current_step_id"] is None:
            return "select_step"
        return "admit_action"

    def admit_action(state: PlanExecutionState):
        step = next(
            item
            for item in state["plan"].steps
            if item.step_id == state["current_step_id"]
        )
        results = dict(state["step_results"])
        results[step.step_id] = _step_result(step, "running", run_id=state["run_id"])
        dispatch_order = list(state["dispatch_order"]) + [step.step_id]
        history = _append_event(
            state,
            "handler_dispatched",
            step.step_id,
            f"Attempt {state['attempted_action_count'] + 1} of {state['budget'].max_attempted_actions}.",
        )
        return {
            "step_results": results,
            "dispatch_order": dispatch_order,
            "attempted_action_count": state["attempted_action_count"] + 1,
            "history": history,
        }

    def dispatch_action(state: PlanExecutionState):
        step = next(
            item
            for item in state["plan"].steps
            if item.step_id == state["current_step_id"]
        )
        handler = handler_map[step.action]
        context = ActionExecutionContext(
            run_id=state["run_id"],
            plan_id=state["plan"].plan_id,
            resolved_references=tuple(state["resolved_references"]),
            remaining_action_budget=max(
                0,
                state["budget"].max_attempted_actions - state["attempted_action_count"],
            ),
        )
        started = perf_counter()
        try:
            raw = handler(step, state["resolved_inputs"], context)
        except ExpectedActionFailure as error:
            elapsed = (perf_counter() - started) * 1000
            resources = error.resources.model_copy(
                update={
                    "elapsed_ms": error.resources.elapsed_ms
                    if error.resources.elapsed_ms is not None
                    else elapsed
                }
            )
            results = dict(state["step_results"])
            results[step.step_id] = _step_result(
                step,
                "failed",
                limitations=(str(error),),
                failure_category=error.category,
                resources=resources,
                run_id=state["run_id"],
            )
            return _record_resources(
                state, resources, results, None, step, "action_failed", error.category
            )
        elapsed = (perf_counter() - started) * 1000
        try:
            if isinstance(raw, ActionOutcome):
                outcome = ActionOutcome.model_validate(raw.model_dump(mode="python"))
            elif isinstance(raw, Mapping):
                outcome = ActionOutcome.model_validate(raw)
            else:
                raise InvalidHandlerOutput(
                    "handler must return ActionOutcome or a compatible mapping"
                )
            if outcome.output.output_type != step.expected_output_type:
                raise InvalidHandlerOutput(
                    f"handler returned {outcome.output.output_type}; step expects {step.expected_output_type}"
                )
        except (ValidationError, InvalidHandlerOutput) as error:
            resources = StepResourceMeasurements(elapsed_ms=elapsed)
            results = dict(state["step_results"])
            results[step.step_id] = _step_result(
                step,
                "failed",
                limitations=(str(error),),
                failure_category="invalid_handler_output",
                resources=resources,
                run_id=state["run_id"],
            )
            return _record_resources(
                state, resources, results, None, step, "invalid_output", str(error)
            )
        if outcome.reused_attempt_id is not None:
            record = outcome.reused_execution_record
            if (
                record is None
                or record.status != "completed"
                or record.step_id != step.step_id
                or record.action != step.action
                or record.output_type != outcome.output.output_type
            ):
                raise InvalidHandlerOutput(
                    "reused result is inconsistent with the current executable step"
                )
            results = dict(state["step_results"])
            results[step.step_id] = record
            outputs = dict(state["step_outputs"])
            outputs[step.step_id] = outcome.output
            update = _record_resources(
                state,
                StepResourceMeasurements(
                    model_invocations=0,
                    tool_requests=0,
                    http_requests=0,
                    input_tokens=0,
                    output_tokens=0,
                    elapsed_ms=0,
                ),
                results,
                outputs,
                step,
                "completed_result_reused",
                f"Restored result from original physical attempt {outcome.reused_attempt_id}.",
            )
            update["attempted_action_count"] = max(
                0, state["attempted_action_count"] - 1
            )
            return update
        resources = outcome.resources.model_copy(
            update={
                "elapsed_ms": outcome.resources.elapsed_ms
                if outcome.resources.elapsed_ms is not None
                else elapsed
            }
        )
        results = dict(state["step_results"])
        results[step.step_id] = _step_result(
            step,
            "completed",
            output=outcome.output,
            limitations=outcome.limitations,
            resources=resources,
            run_id=state["run_id"],
        )
        outputs = dict(state["step_outputs"])
        outputs[step.step_id] = outcome.output
        return _record_resources(
            state,
            resources,
            results,
            outputs,
            step,
            "step_completed",
            f"Output {outcome.output.output_type}; item count {_output_count(outcome.output)}.",
        )

    def _record_resources(state, resources, results, outputs, step, event, detail):
        updates = _with_measurement(state, resources)
        history = _append_event(state, event, step.step_id, detail)
        elapsed = resources.elapsed_ms or 0.0
        update = {
            **updates,
            "step_results": results,
            "history": history,
            "current_step_id": None,
            "resolved_inputs": None,
            "resolved_references": [],
            "action_elapsed_ms": state["action_elapsed_ms"] + elapsed,
            "status": "running",
        }
        if outputs is not None:
            update["step_outputs"] = outputs
        return update

    def finalise(state: PlanExecutionState):
        status = _overall_status(state)
        history = _append_event(
            state, "execution_finalised", detail=f"Overall status: {status}."
        )
        return {"status": status, "history": history}

    builder = StateGraph(PlanExecutionState)
    for name, node in (
        ("initialise", initialise),
        ("validate_capabilities", validate_capabilities),
        ("select_step", select_step),
        ("resolve_inputs", resolve_inputs),
        ("admit_action", admit_action),
        ("dispatch_action", dispatch_action),
        ("finalise", finalise),
    ):
        builder.add_node(name, node)
    builder.add_edge(START, "initialise")
    builder.add_edge("initialise", "validate_capabilities")
    builder.add_edge("validate_capabilities", "select_step")
    builder.add_conditional_edges(
        "select_step",
        route_selected,
        {"resolve_inputs": "resolve_inputs", "finalise": "finalise"},
    )
    builder.add_conditional_edges(
        "resolve_inputs",
        route_resolution,
        {"admit_action": "admit_action", "select_step": "select_step"},
    )
    builder.add_edge("admit_action", "dispatch_action")
    builder.add_edge("dispatch_action", "select_step")
    builder.add_edge("finalise", END)
    return builder.compile()


class ResearchPlanExecutor:
    """Reusable executor; every ``invoke`` creates isolated plan state."""

    def __init__(
        self,
        handlers: Mapping[Action, ActionHandler | Callable],
        *,
        budget: PlanExecutionBudget | None = None,
    ):
        self._handlers = dict(handlers)
        self._default_budget = budget or PlanExecutionBudget()
        self.graph = build_research_plan_graph(self._handlers)

    def invoke(
        self,
        plan: ExecutableResearchPlan,
        *,
        run_id: str | None = None,
        budget: PlanExecutionBudget | None = None,
    ) -> PlanExecutionResult:
        state = initial_plan_execution_state(
            plan, run_id=run_id, budget=budget or self._default_budget
        )
        final_state = self.graph.invoke(
            state, config={"recursion_limit": max(64, len(plan.steps) * 10 + 16)}
        )
        return _build_result(final_state)

    def stream(
        self,
        plan: ExecutableResearchPlan,
        *,
        run_id: str | None = None,
        budget: PlanExecutionBudget | None = None,
        stream_mode: str = "updates",
    ):
        state = initial_plan_execution_state(
            plan, run_id=run_id, budget=budget or self._default_budget
        )
        return self.graph.stream(
            state,
            config={"recursion_limit": max(64, len(plan.steps) * 10 + 16)},
            stream_mode=stream_mode,
        )
