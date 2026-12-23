"""Versioned application-state snapshots for persistent AION investigations.

Runtime models, providers, credentials, executors and database connections are
deliberately excluded. A restored session is state, not a resumable research
engine; callers still construct runtime dependencies separately.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from aion.evidence_ledger import EvidenceLedgerSnapshot
from aion.gap_driven_research import InvocationOutcome
from aion.iterative_investigation import (
    InvestigationContinuationState,
    InvestigationResult,
)
from aion.plan_executor import (
    NumericalResultOutput,
    PlanExecutionResult,
    ResolvedReferenceUse,
    StepExecutionResult,
)
from aion.procedural_verification import ProceduralVerificationReport
from aion.progressive_research import ResearchRequirement
from aion.research_plans import ExecutableResearchPlan
from aion.research_run import DeterministicEvidenceReport, ResearchRunConfig
from aion.retrieval.workspace import SourceWorkspaceSnapshot
from aion.schemas import QuestionAnalysis, ResearchPlan
from aion.synthesis import SynthesisRunResult, ValidatedResearchResponse
from aion.verification import (
    DeterministicVerificationRunResult,
    HybridVerificationRunResult,
)

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
SessionStatus = Literal[
    "created",
    "interpreted",
    "planned",
    "in_progress",
    "awaiting_continuation",
    "blocked",
    "stopped",
    "completed",
    "finalised",
]
InteractionProfile = Literal["autonomous", "guided", "approval_based"]
InterventionType = Literal["clarification", "proposal_approval", "resource_approval"]


class InteractionPolicy(BaseModel):
    """Small deterministic policy selecting human decision boundaries."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    profile: InteractionProfile = "autonomous"
    review_initial_proposal: bool = False
    resource_approval_thresholds: dict[str, int] = Field(default_factory=dict)
    clarification_attempt_limit: int = Field(default=1, ge=1, le=3)


class StudioInterventionContext(BaseModel):
    """Supported Studio inputs translated into existing intervention context."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    required_inputs: dict[str, dict[str, object]] = Field(default_factory=dict)
    known_inputs: dict[str, object] = Field(default_factory=dict)
    investigation_proposal: dict[str, object] = Field(default_factory=dict)
    proposed_operation_id: NonEmpty | None = None
    proposed_resource_estimate: dict[str, object] | None = None
    hard_resource_limits: dict[str, int] = Field(default_factory=dict)
    resource_consumption: dict[str, int] = Field(default_factory=dict)
    require_intervention_before_next_unit: bool = False

    @model_validator(mode="after")
    def validate_supported_context(self) -> StudioInterventionContext:
        if self.proposed_resource_estimate is not None:
            ResourceEstimate.model_validate(self.proposed_resource_estimate)
        if (
            self.proposed_resource_estimate is not None
            and not self.proposed_operation_id
        ):
            raise ValueError("a resource estimate requires proposed_operation_id")
        if any(value < 0 for value in self.hard_resource_limits.values()):
            raise ValueError("hard resource limits cannot be negative")
        if any(value < 0 for value in self.resource_consumption.values()):
            raise ValueError("resource consumption cannot be negative")
        for name, schema in self.required_inputs.items():
            if schema.get("type") not in {"integer", "number"}:
                raise ValueError(f"unsupported required input type for {name}")
        return self


class StudioResearchInput(BaseModel):
    """Small validated graph input; internal state is constructed by AION."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    question: NonEmpty
    session_id: NonEmpty | None = None
    interaction_profile: InteractionProfile = "autonomous"
    interaction_policy: InteractionPolicy | None = None
    intervention_context: StudioInterventionContext | None = None
    configuration: dict[str, object] | None = None

    @model_validator(mode="after")
    def configuration_is_supported(self) -> StudioResearchInput:
        if self.configuration is not None:
            ResearchRunConfig.model_validate(self.configuration)
        if (
            self.interaction_policy is not None
            and self.interaction_policy.profile != self.interaction_profile
        ):
            raise ValueError(
                "interaction_policy profile must match interaction_profile"
            )
        return self


class ResourceEstimate(BaseModel):
    """Optional, explicitly supplied educational admission estimate."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    model_calls: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    external_requests: int | None = Field(default=None, ge=0)
    action_dispatches: int | None = Field(default=None, ge=0)
    duration_seconds: float | None = Field(default=None, ge=0)
    cost_minor_units: int | None = Field(default=None, ge=0)
    currency: str | None = None

    @model_validator(mode="after")
    def currency_matches_cost(self) -> ResourceEstimate:
        if self.cost_minor_units is not None and not self.currency:
            raise ValueError("a cost estimate requires an explicit currency")
        return self


class InterventionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    request_id: str
    session_id: str
    intervention_type: InterventionType
    reason: str
    context: dict[str, object]
    response_schema: dict[str, object]
    proposal_id: str | None = None
    operation_id: str | None = None
    estimate: ResourceEstimate | None = None
    state: Literal["pending", "resolved", "rejected", "unavailable"] = "pending"

    @classmethod
    def identified(
        cls,
        *,
        session_id: str,
        intervention_type: InterventionType,
        representation: dict[str, object],
        **fields,
    ) -> InterventionRequest:
        payload = json.dumps(representation, sort_keys=True, separators=(",", ":"))
        request_id = hashlib.sha256(
            f"{session_id}\0{intervention_type}\0{payload}".encode()
        ).hexdigest()[:24]
        return cls(
            request_id=request_id,
            session_id=session_id,
            intervention_type=intervention_type,
            **fields,
        )


class HumanDecisionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    request: InterventionRequest
    response: dict[str, object]
    outcome: Literal["accepted", "rejected", "unavailable"]
    provenance: Literal["user"] = "user"


class ResearchSession(BaseModel):
    """Explicit, versioned research application state with typed AION contracts."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: Literal[1] = 1
    session_id: NonEmpty
    original_question: NonEmpty
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    status: SessionStatus = "created"
    configuration: ResearchRunConfig | None = None
    interaction_policy: InteractionPolicy = Field(default_factory=InteractionPolicy)
    pending_intervention: InterventionRequest | None = None
    intervention_history: tuple[HumanDecisionRecord, ...] = ()
    clarifications: dict[str, object] = Field(default_factory=dict)
    question_analysis: QuestionAnalysis | None = None
    requirements: tuple[ResearchRequirement, ...] = ()
    research_plan: ResearchPlan | None = None
    executable_plan: ExecutableResearchPlan | None = None
    source_workspace: SourceWorkspaceSnapshot | None = None
    evidence_ledger: EvidenceLedgerSnapshot | None = None
    numerical_results: dict[str, NumericalResultOutput] = Field(default_factory=dict)
    step_execution_records: tuple[StepExecutionResult, ...] = ()
    plan_execution: PlanExecutionResult | None = None
    resolved_dependencies: tuple[ResolvedReferenceUse, ...] = ()
    invocation_outcomes: tuple[InvocationOutcome, ...] = ()
    remaining_work: tuple[ResearchRequirement, ...] = ()
    progress: dict[str, object] = Field(default_factory=dict)
    termination_reason: str | None = None
    route: (
        Literal["direct_conceptual", "research", "evidence_requirement_conflict"] | None
    ) = None
    direct_response: str | None = None
    direct_invocation_outcome: dict[str, object] | None = None
    investigation_result: InvestigationResult | None = None
    investigation_continuation: InvestigationContinuationState | None = None
    synthesis: SynthesisRunResult | None = None
    grounded_response: ValidatedResearchResponse | None = None
    evidence_report: DeterministicEvidenceReport | None = None
    procedural_verification: ProceduralVerificationReport | None = None
    deterministic_verification: DeterministicVerificationRunResult | None = None
    semantic_verification: HybridVerificationRunResult | None = None
    rendered_result: NonEmpty | None = None
    limitations: tuple[str, ...] = ()

    @field_validator("created_at", "updated_at")
    @classmethod
    def timestamps_are_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("session timestamps must be timezone-aware")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def session_consistency(self) -> ResearchSession:
        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot precede created_at")
        if self.evidence_ledger is not None:
            if self.source_workspace is None:
                raise ValueError("evidence ledger requires its source workspace")
            if self.evidence_ledger.run_id != self.source_workspace.run_id:
                raise ValueError("source workspace and evidence ledger run IDs differ")
            sources = {item.key for item in self.source_workspace.entries}
            evidence_ids = {item.evidence_id for item in self.evidence_ledger.evidence}
            claims = {item.claim_id for item in self.evidence_ledger.claims}
            for record in self.evidence_ledger.evidence:
                if record.passage.source_id not in sources:
                    raise ValueError(
                        "evidence references a source missing from workspace"
                    )
            for link in self.evidence_ledger.relationships:
                if link.claim_id not in claims or link.evidence_id not in evidence_ids:
                    raise ValueError(
                        "evidence link references unavailable claim or evidence"
                    )
        if self.status == "completed" and self.rendered_result is None:
            raise ValueError("completed session requires a rendered result")
        if (
            self.plan_execution is not None
            and self.executable_plan is not None
            and self.plan_execution.plan_id != self.executable_plan.plan_id
        ):
            raise ValueError("execution result references a different plan")
        return self

    def to_json(self, *, indent: int | None = None) -> str:
        """Serialize only validated JSON-compatible application state."""
        return self.model_dump_json(indent=indent)

    @classmethod
    def from_json(cls, value: str | bytes) -> ResearchSession:
        """Restore typed nested AION contracts and reject unsupported versions."""
        return cls.model_validate_json(value)
