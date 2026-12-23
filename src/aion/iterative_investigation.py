"""Bounded iterative investigation composed from AION's existing run capabilities."""

from __future__ import annotations

import json
import queue
import threading
import time
from collections.abc import Callable
from typing import Literal, TypedDict

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field

from aion.evidence_ledger import EvidenceLedgerSnapshot
from aion.gap_driven_research import (
    ApplicationResearchState,
    FollowupDecisionContext,
    FollowupProposal,
    GapInventory,
    InvocationOutcome,
    ValidatedFollowupProposal,
    build_followup_context,
    build_gap_inventory,
    invoke_gap_decision,
    validate_followup_proposal,
)
from aion.operation_recovery import OperationOutcomePersisted
from aion.plan_executor import ActionExecutionContext, ExpectedActionFailure
from aion.production_research import ProductionResearchRuntime
from aion.progressive_research import (
    ProgressiveResearchResult,
    ProgressiveResearchRuntime,
)
from aion.research_assessment import ResearchAssessment
from aion.research_plans import (
    AccuracyInputs,
    Action,
    ExecutableStep,
    MeanInputs,
    PercentageChangeInputs,
    ReadSectionInputs,
    SearchInputs,
    SourceInputs,
)
from aion.retrieval.workspace import SourceWorkspaceSnapshot


def _has_uncertain_invocation(records) -> bool:
    for row in records:
        if not isinstance(row, dict):
            continue
        status = row.get("status")
        server_status = row.get(
            "server_generation_status", row.get("server_execution_status")
        )
        if status in {"caller_wait_timeout", "transport_timeout", "timeout"} and (
            server_status == "unknown"
        ):
            return True
        if row.get("client_wait_expired") and server_status == "unknown":
            return True
    return False


class InvestigationBudgets(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    followup_rounds: int = Field(default=3, ge=0, le=3)
    model_invocations: int = Field(default=16, ge=1, le=16)
    production_actions: int = Field(default=20, ge=1, le=20)
    document_attempts: int = Field(default=2, ge=0, le=2)
    claim_invocations: int = Field(default=1, ge=0, le=1)
    invocation_timeout_seconds: float = Field(default=180, gt=0, le=180)
    overall_timeout_seconds: float = Field(default=900, gt=0, le=900)
    no_progress_rounds: int = Field(default=2, ge=1, le=2)


class ProgressObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    round_number: int
    procedural: tuple[str, ...] = ()
    acquisition: tuple[str, ...] = ()
    provisional_scientific: tuple[str, ...] = ()
    observable_progress: bool = False


class InvestigationEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sequence: int
    stage: str
    status: str
    detail: str
    action: str | None = None


class InvestigationContinuationState(BaseModel):
    """Versioned JSON snapshot at a committed ``progress`` graph boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    run_id: str
    original_question: str
    budgets: InvestigationBudgets
    elapsed_execution_seconds: float = Field(ge=0)
    elapsed_budget_seconds: float = Field(ge=0)
    graph_state: dict[str, object]
    source_workspace: SourceWorkspaceSnapshot
    evidence_ledger: EvidenceLedgerSnapshot
    claim_generation_invocations: int = Field(ge=0)
    claim_attempted: bool = False
    claim_generation_outcomes: tuple[dict[str, object], ...] = ()
    model_invocation_records: tuple[dict[str, object], ...] = ()

    def serialise(self) -> str:
        return self.model_dump_json()

    @classmethod
    def restore(cls, value: str | bytes) -> InvestigationContinuationState:
        return cls.model_validate_json(value)


class InvestigationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    original_question: str
    objectives: tuple[dict, ...]
    unsupported_objectives: tuple[str, ...]
    initial_execution: dict
    action_history: tuple[dict, ...]
    assessment_history: tuple[dict, ...]
    gap_inventory: dict
    followup_proposals: tuple[dict, ...]
    execution_outcomes: tuple[dict, ...]
    progress_history: tuple[ProgressObservation, ...]
    source_workspace: dict
    evidence_ledger: dict
    proposed_claims: tuple[dict, ...]
    unresolved_gaps: tuple[dict, ...]
    limitations: tuple[str, ...]
    termination_reason: str
    resources: dict
    graph_transitions: tuple[str, ...]
    trajectory: tuple[InvestigationEvent, ...]
    scientific_validity: Literal["not_verified"] = "not_verified"
    continuation_state: InvestigationContinuationState | None = None

    def serialise(self) -> str:
        return self.model_dump_json(indent=2)


class _GraphState(TypedDict, total=False):
    application_state: ApplicationResearchState
    inventory: GapInventory
    assessment: ResearchAssessment | None
    assessment_status: str
    assessment_limitation: str | None
    proposal_context: FollowupDecisionContext
    proposal: ValidatedFollowupProposal | None
    invocation_outcome: InvocationOutcome | None
    termination_reason: str | None
    round_number: int
    no_progress: int
    previous_signature: str
    progress_history: list[dict]
    events: list[dict]
    proposal_history: list[dict]
    execution_outcomes: list[dict]
    transitions: list[str]
    input_tokens: int | None
    output_tokens: int | None
    model_invocations: int
    action_dispatches: int
    document_attempts: int
    started_at: float
    initial_execution: object
    actions: list[dict]
    assessments: list[dict]
    pending_action: str | None
    before_signature: str
    previous_gap_count: int
    invocation_outcomes: list[dict]
    assessment_invocation_outcomes: list[dict]
    previous_operations: list[dict]
    source_count_before: int
    model_call_records: list[dict]
    unit_pause: bool


class IterativeInvestigationRuntime:
    """One graph and one production workspace/ledger shared across rounds.

    Callbacks adapt the existing progressive execution and 60A assessment
    contracts. A validated follow-up dispatch uses ProductionResearchRuntime's
    registered action handler directly; it never creates another workspace.
    """

    def __init__(
        self,
        *,
        run_id: str,
        question: str,
        objectives,
        production: ProductionResearchRuntime,
        initial_executor: Callable[[], object],
        observe: Callable[
            [object, ProductionResearchRuntime, tuple[dict, ...]],
            ApplicationResearchState,
        ],
        assess: Callable[
            [ApplicationResearchState, ProductionResearchRuntime], ResearchAssessment
        ],
        model: BaseChatModel,
        budgets: InvestigationBudgets | None = None,
        evidence_context: Callable[[ProductionResearchRuntime], str] | None = None,
        model_execution_kind: Literal["actual", "simulated"] = "simulated",
        production_execution_kind: Literal["actual", "simulated"] = "simulated",
        now: Callable[[], float] = time.monotonic,
    ):
        if production.run_id != run_id:
            raise ValueError("investigation and production runtime must share run_id")
        if not question.strip():
            raise ValueError("question must be nonempty")
        self.run_id = run_id
        self.question = question
        self.objectives = tuple(objectives)
        self.production = production
        self.initial_executor = initial_executor
        self.observe = observe
        self.assess = assess
        self.model = model
        self.model_execution_kind = model_execution_kind
        self.production_execution_kind = production_execution_kind
        self.budgets = budgets or InvestigationBudgets()
        if self.budgets.claim_invocations == 0:
            self.production._claim_attempted = True
        self.evidence_context = evidence_context or (lambda _runtime: "")
        self.now = now
        self._closed = False
        self.last_initial_execution = None
        self.graph = self._compile()
        self._unit_graph = self._compile(
            checkpointer=InMemorySaver(
                serde=JsonPlusSerializer(
                    allowed_msgpack_modules=[
                        ("aion.gap_driven_research", "ApplicationResearchState"),
                        ("aion.gap_driven_research", "FollowupDecisionContext"),
                        ("aion.gap_driven_research", "GapInventory"),
                        ("aion.gap_driven_research", "InvocationOutcome"),
                        ("aion.gap_driven_research", "ValidatedFollowupProposal"),
                        ("aion.progressive_research", "ProgressiveResearchResult"),
                        ("aion.research_assessment", "ResearchAssessment"),
                    ]
                )
            ),
            unit_boundaries=True,
        )

    def close(self):
        if self._closed:
            return
        self._closed = True
        progressive = getattr(self, "_owned_progressive", None)
        if progressive is not None:
            progressive.close()

    @classmethod
    def from_progressive_runtime(
        cls,
        *,
        progressive: ProgressiveResearchRuntime,
        question: str,
        **kwargs,
    ):
        """Reuse a 52H runtime as the initial execution stage and same workspace."""
        if kwargs.get("run_id") != progressive.run_id:
            raise ValueError("progressive and iterative runtimes must share run_id")
        if kwargs.get("production") is not progressive.production:
            raise ValueError(
                "progressive and iterative runtimes must share ProductionResearchRuntime"
            )
        runtime = cls(
            question=question,
            initial_executor=lambda: runtime._invoke_initial_progressive(progressive),
            **kwargs,
        )
        runtime._owned_progressive = progressive
        return runtime

    def _invoke_initial_progressive(self, progressive):
        """Apply this investigation's remaining budgets and monotonic deadline."""
        remaining_models = max(
            0, self.budgets.model_invocations - self._model_calls_before_initial
        )
        remaining_actions = max(
            0, self.budgets.production_actions - self._actions_before_initial
        )
        remaining_seconds = self._investigation_deadline - self.now()
        if remaining_seconds <= 0 or remaining_models <= 0:
            return {
                "status": "deadline_reached"
                if remaining_seconds <= 0
                else "budget_exhausted",
                "resources": {
                    "model_invocations": 0,
                    "action_dispatches": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                },
                "invocation_records": (),
                "limitations": [
                    "initial execution skipped by shared investigation limit"
                ],
            }
        progressive.max_model_invocations = min(
            progressive.max_model_invocations, remaining_models
        )
        progressive.max_action_dispatches = min(
            progressive.max_action_dispatches, max(1, remaining_actions)
        )
        progressive.invocation_timeout_seconds = min(
            self.budgets.invocation_timeout_seconds, remaining_seconds
        )
        progressive.overall_deadline = self._investigation_deadline
        return progressive.invoke(self.question)

    def invoke(self) -> InvestigationResult:
        """Run the existing iterative graph through all committed unit boundaries."""
        if self._closed:
            raise RuntimeError("investigation runtime is closed")
        state = self.graph.invoke(
            self._initial_state(unit_pause=False), {"recursion_limit": 100}
        )
        return self._result(state)

    def invoke_unit(
        self,
        continuation: InvestigationContinuationState | None = None,
        *,
        suspended_since_last_boundary_seconds: float = 0.0,
    ) -> InvestigationResult:
        """Run one initial or follow-up unit and return its validated continuation."""
        if self._closed:
            raise RuntimeError("investigation runtime is closed")
        config = self._unit_config()
        unit_started = self.now()
        if continuation is None:
            state = self._unit_graph.invoke(
                self._initial_state(unit_pause=True),
                {**config, "recursion_limit": 100},
            )
            elapsed_execution = max(0.0, self.now() - unit_started)
            elapsed_budget = elapsed_execution
        else:
            if (
                continuation.run_id != self.run_id
                or continuation.original_question != self.question
                or continuation.budgets != self.budgets
            ):
                raise ValueError(
                    "investigation continuation identity or budgets differ"
                )
            self.production.restore_application_state(
                continuation.source_workspace,
                continuation.evidence_ledger,
                claim_generation_invocations=continuation.claim_generation_invocations,
                claim_attempted=continuation.claim_attempted,
                claim_generation_outcomes=continuation.claim_generation_outcomes,
                model_invocation_records=continuation.model_invocation_records,
            )
            state = _restore_continuation_graph_state(continuation.graph_state)
            elapsed_budget_before = continuation.elapsed_budget_seconds + max(
                0.0, suspended_since_last_boundary_seconds
            )
            started = self.now() - elapsed_budget_before
            state["started_at"] = started
            state["unit_pause"] = False
            self._configure_deadline(started)
            self._unit_graph.update_state(config, state, as_node="terminate")
            state = self._unit_graph.invoke(None, {**config, "recursion_limit": 100})
            elapsed_execution = continuation.elapsed_execution_seconds + max(
                0.0, self.now() - unit_started
            )
            elapsed_budget = elapsed_budget_before + max(0.0, self.now() - unit_started)

        snapshot = self._unit_graph.get_state(config)
        state = snapshot.values
        if state.get("termination_reason") is None:
            next_continuation = InvestigationContinuationState(
                run_id=self.run_id,
                original_question=self.question,
                budgets=self.budgets,
                elapsed_execution_seconds=elapsed_execution,
                elapsed_budget_seconds=elapsed_budget,
                graph_state=_jsonable_state(state),
                source_workspace=self.production.workspace.snapshot(),
                evidence_ledger=self.production.ledger.snapshot(),
                claim_generation_invocations=self.production._claim_invocations,
                claim_attempted=self.production._claim_attempted,
                claim_generation_outcomes=tuple(
                    self.production.claim_generation_outcomes
                ),
                model_invocation_records=tuple(
                    self.production.model_invocation_records
                ),
            )
        else:
            next_continuation = None
        return self._result(state, continuation_state=next_continuation)

    def _unit_config(self) -> dict:
        return {"configurable": {"thread_id": f"investigation:{self.run_id}"}}

    def _configure_deadline(self, started: float) -> None:
        self._investigation_deadline = started + self.budgets.overall_timeout_seconds
        self._model_calls_before_initial = 0
        self._actions_before_initial = 0
        self.production._investigation_deadline = self._investigation_deadline
        self.production.workspace.max_document_attempts = self.budgets.document_attempts

    def _initial_state(self, *, unit_pause: bool) -> dict:
        started = self.now()
        self._configure_deadline(started)
        return {
            "round_number": 0,
            "no_progress": 0,
            "progress_history": [],
            "events": [],
            "proposal_history": [],
            "execution_outcomes": [],
            "transitions": [],
            "model_invocations": 0,
            "action_dispatches": 0,
            "document_attempts": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "invocation_outcomes": [],
            "assessment_invocation_outcomes": [],
            "model_call_records": [],
            "started_at": started,
            "unit_pause": unit_pause,
        }

    def _advance_unit(self, state: dict, config: dict) -> dict:
        updated = {**state, "unit_pause": False}
        self._unit_graph.update_state(config, updated, as_node="terminate")
        current = self._unit_graph.invoke(None, {**config, "recursion_limit": 100})
        snapshot = self._unit_graph.get_state(config)
        return snapshot.values or current

    def _result(
        self,
        state: dict,
        *,
        continuation_state: InvestigationContinuationState | None = None,
    ) -> InvestigationResult:
        app = state["application_state"]
        snapshot = self.production.ledger.snapshot()
        claims = tuple(item.model_dump(mode="json") for item in snapshot.claims)
        return InvestigationResult(
            run_id=self.run_id,
            original_question=self.question,
            objectives=tuple(item.model_dump(mode="json") for item in self.objectives),
            unsupported_objectives=tuple(
                item.objective_id for item in self.objectives if item.unsupported
            ),
            initial_execution=_jsonable(state.get("initial_execution")),
            action_history=tuple(state.get("actions", ())),
            assessment_history=tuple(state.get("assessments", ())),
            gap_inventory=state["inventory"].model_dump(mode="json"),
            followup_proposals=tuple(state.get("proposal_history", ())),
            execution_outcomes=tuple(state.get("execution_outcomes", ())),
            progress_history=tuple(
                ProgressObservation.model_validate(item)
                for item in state.get("progress_history", ())
            ),
            source_workspace=self.production.workspace.summary(),
            evidence_ledger=snapshot.model_dump(mode="json"),
            proposed_claims=claims,
            unresolved_gaps=tuple(
                item.model_dump(mode="json") for item in state["inventory"].gaps
            ),
            limitations=tuple(
                dict.fromkeys(
                    [*app.known_limitations]
                    + (
                        [state["assessment_limitation"]]
                        if state.get("assessment_limitation")
                        else []
                    )
                    + [item.reason for item in state["inventory"].gaps]
                )
            ),
            termination_reason=state.get("termination_reason")
            or (
                "awaiting_continuation"
                if continuation_state is not None
                else "expected_execution_failure"
            ),
            resources={
                "model_invocations": state["model_invocations"],
                "budget_counted_model_invocations": state["model_invocations"],
                "actual_model_invocations": sum(
                    int(row.get("model_invocations", 1))
                    for row in state.get("model_call_records", [])
                    if row.get("execution") == "actual"
                ),
                "simulated_model_invocations": sum(
                    int(row.get("model_invocations", 1))
                    for row in state.get("model_call_records", [])
                    if row.get("execution") == "simulated"
                ),
                "model_call_records": state.get("model_call_records", []),
                "actual_total_tokens": _actual_total(
                    state.get("model_call_records", [])
                ),
                "actual_production_action_dispatches": state["action_dispatches"]
                if self.production_execution_kind == "actual"
                else 0,
                "simulated_production_action_dispatches": state["action_dispatches"]
                if self.production_execution_kind == "simulated"
                else 0,
                "simulated_provider_operations": sum(
                    1
                    for row in state.get("execution_outcomes", [])
                    if row.get("execution") == "simulated"
                    and row.get("action")
                    in {
                        "search_general_information",
                        "search_scholarly_literature",
                        "inspect_source",
                        "retrieve_document",
                        "read_source_sections",
                    }
                ),
                "observed_external_http_requests": _workspace_http_requests(
                    self.production.workspace.summary()
                ),
                "input_tokens": _actual_usage(
                    state.get("model_call_records", []), "input_tokens"
                ),
                "output_tokens": _actual_usage(
                    state.get("model_call_records", []), "output_tokens"
                ),
                "actual_input_tokens": _actual_usage(
                    state.get("model_call_records", []), "input_tokens"
                ),
                "actual_output_tokens": _actual_usage(
                    state.get("model_call_records", []), "output_tokens"
                ),
                "production_actions": state["action_dispatches"],
                "document_attempts": state["document_attempts"],
                "claim_generation_invocations": self.production._claim_invocations,
                "claim_generation_budget": self.budgets.claim_invocations,
                "elapsed_seconds": max(
                    0.0, self.now() - state.get("started_at", self.now())
                ),
                "model_invocation_deadline_seconds": self.budgets.invocation_timeout_seconds,
                "overall_deadline_seconds": self.budgets.overall_timeout_seconds,
                "token_usage_incomplete": _actual_usage(
                    state.get("model_call_records", []), "input_tokens"
                )
                is None
                or _actual_usage(state.get("model_call_records", []), "output_tokens")
                is None,
                "invocations": [
                    *state.get("assessment_invocation_outcomes", []),
                    *state.get("invocation_outcomes", []),
                ],
            },
            graph_transitions=tuple(state.get("transitions", ())),
            trajectory=tuple(
                InvestigationEvent.model_validate(item)
                for item in state.get("events", ())
            ),
            continuation_state=continuation_state,
        )

    def _compile(self, *, checkpointer=None, unit_boundaries: bool = False):
        def record(state, name, status, detail, action=None):
            events = list(state.get("events", []))
            events.append(
                InvestigationEvent(
                    sequence=len(events),
                    stage=name,
                    status=status,
                    detail=detail,
                    action=action,
                ).model_dump(mode="json")
            )
            return {
                "events": events,
                "transitions": [*state.get("transitions", []), name],
            }

        def initial(state):
            result = self.initial_executor()
            self.last_initial_execution = result
            calls = _initial_resource(result, "invocation_records", ()) or ()
            calls = [dict(row) for row in calls]
            initial_calls = (
                sum(row.get("model_invocations", 1) for row in calls)
                if calls
                else (_initial_resource(result, "model_invocations", 0) or 0)
            )
            if initial_calls > len(calls):
                calls.extend(
                    {
                        "purpose": "initial_execution_unattributed",
                        "model_identity": "unknown",
                        "execution": "simulated",
                        "status": "not_individually_recorded",
                        "model_invocations": 1,
                        "input_tokens": None,
                        "output_tokens": None,
                        "total_tokens": None,
                        "elapsed_seconds": None,
                        "deadline_outcome": "unknown",
                    }
                    for _ in range(initial_calls - len(calls))
                )
            initial_actions = _initial_resource(result, "action_dispatches", 0) or 0
            initial_input = _initial_resource(result, "input_tokens", 0)
            initial_output = _initial_resource(result, "output_tokens", 0)
            app = self._with_remaining_budgets(
                self.observe(result, self.production, ()), state
            )
            return {
                **record(
                    state,
                    "initial_execution",
                    "completed",
                    "initial action-specific execution returned",
                ),
                "initial_execution": _jsonable(result) if unit_boundaries else result,
                "application_state": app,
                "model_invocations": initial_calls,
                "model_call_records": [*state.get("model_call_records", []), *calls],
                "action_dispatches": initial_actions,
                "input_tokens": initial_input,
                "output_tokens": initial_output,
                "document_attempts": self.production.workspace.document_attempts,
                "previous_signature": _signature(app, self.production),
            }

        def observe(state):
            actions = tuple(state.get("actions", ()))
            app = self._with_remaining_budgets(
                self.observe(state.get("initial_execution"), self.production, actions),
                state,
            )
            return {
                **record(
                    state,
                    "observe",
                    "updated",
                    "refreshed application observations from shared workspace and ledger",
                ),
                "application_state": app,
            }

        def assess(state):
            if _has_uncertain_invocation(state.get("model_call_records", [])):
                deadline_reason = (
                    "overall_deadline_reached"
                    if self.now() >= self._investigation_deadline
                    else "invocation_deadline_reached"
                )
                return {
                    **record(
                        state,
                        "assessment",
                        "skipped_after_timeout",
                        "no additional model invocation started while prior server state is unknown",
                    ),
                    "assessment": None,
                    "assessment_status": "unavailable",
                    "assessment_limitation": "assessment skipped after a prior model invocation left server-side execution uncertain; no additional model call was started",
                    "termination_reason": deadline_reason,
                }
            if state.get("model_invocations", 0) >= self.budgets.model_invocations:
                return {
                    **record(
                        state,
                        "assessment",
                        "budget_exhausted",
                        "global model invocation budget exhausted",
                    ),
                    "assessment": None,
                    "assessment_status": "unavailable",
                    "assessment_limitation": "Assessment skipped because the global model-call budget is exhausted.",
                }
            try:
                overall_remaining = self.budgets.overall_timeout_seconds - (
                    self.now() - state["started_at"]
                )
                if overall_remaining <= 0:
                    return {
                        **record(
                            state,
                            "assessment",
                            "overall_deadline_reached",
                            "overall deadline elapsed before assessment",
                        ),
                        "assessment": None,
                        "assessment_status": "unavailable",
                        "assessment_limitation": "Assessment unavailable because the overall deadline elapsed.",
                        "termination_reason": "overall_deadline_reached",
                    }
                effective_timeout = min(
                    self.budgets.invocation_timeout_seconds, overall_remaining
                )
                result = _bounded_call(
                    self.assess,
                    state["application_state"],
                    self.production,
                    timeout_seconds=effective_timeout,
                )
                count = result.model_invocations
                return {
                    **record(
                        state,
                        "assessment",
                        "valid",
                        "60A structural assessment returned",
                    ),
                    "assessment": result,
                    "assessment_status": "valid",
                    "assessment_limitation": None,
                    "model_invocations": state.get("model_invocations", 0) + count,
                    "input_tokens": _sum(
                        state.get("input_tokens"), result.input_tokens
                    ),
                    "output_tokens": _sum(
                        state.get("output_tokens"), result.output_tokens
                    ),
                    "assessments": [
                        *state.get("assessments", []),
                        result.model_dump(mode="json"),
                    ],
                    "assessment_invocation_outcomes": [
                        *state.get("assessment_invocation_outcomes", []),
                        {
                            "status": "success",
                            "model_invocations": count,
                            "input_tokens": result.input_tokens,
                            "output_tokens": result.output_tokens,
                            "latency_ms": result.latency_ms,
                            "timeout_seconds": effective_timeout,
                        },
                    ],
                    "model_call_records": [
                        *state.get("model_call_records", []),
                        {
                            "purpose": "research_assessment",
                            "model_invocations": count,
                            "model_identity": _model_identity(self.model),
                            "execution": self.model_execution_kind,
                            "status": "completed",
                            "input_tokens": result.input_tokens,
                            "output_tokens": result.output_tokens,
                            "total_tokens": result.input_tokens + result.output_tokens
                            if result.input_tokens is not None
                            and result.output_tokens is not None
                            else None,
                            "elapsed_seconds": result.latency_ms / 1000,
                            "deadline_seconds": effective_timeout,
                            "deadline_outcome": "completed",
                        },
                    ],
                }
            except (
                ValueError,
                TimeoutError,
                ConnectionError,
                RuntimeError,
                httpx.HTTPError,
            ) as exc:
                status = "invalid" if isinstance(exc, ValueError) else "unavailable"
                transport_timeout = isinstance(exc, httpx.TimeoutException)
                caller_wait_timeout = isinstance(exc, TimeoutError)
                uncertain = transport_timeout or caller_wait_timeout
                invocation_status = (
                    "timeout"
                    if caller_wait_timeout
                    else "transport_timeout"
                    if transport_timeout
                    else status
                )
                return {
                    **record(
                        state,
                        "assessment",
                        status,
                        f"assessment unavailable: {type(exc).__name__}",
                    ),
                    "assessment": None,
                    "assessment_status": status,
                    "assessment_limitation": f"assessment {status} ({type(exc).__name__}); deterministic gaps retained",
                    "model_invocations": state.get("model_invocations", 0) + 1,
                    "input_tokens": None,
                    "output_tokens": None,
                    "assessment_invocation_outcomes": [
                        *state.get("assessment_invocation_outcomes", []),
                        {
                            "status": "timeout"
                            if caller_wait_timeout
                            else "transport_timeout"
                            if transport_timeout
                            else status,
                            "model_invocations": 1,
                            "input_tokens": getattr(exc, "input_tokens", None),
                            "output_tokens": getattr(exc, "output_tokens", None),
                            "latency_ms": None,
                            "caller_wait_ms": (
                                exc.caller_wait_elapsed_seconds * 1000
                                if getattr(exc, "caller_wait_elapsed_seconds", None)
                                is not None
                                else None
                            ),
                            "server_generation_status": "unknown",
                            "error_type": type(exc).__name__,
                            "caller_wait_expired": caller_wait_timeout,
                        },
                    ],
                    "assessments": [
                        *state.get("assessments", []),
                        {"status": status, "error_type": type(exc).__name__},
                    ],
                    "termination_reason": (
                        "overall_deadline_reached"
                        if self.now() >= self._investigation_deadline
                        else "invocation_deadline_reached"
                    )
                    if isinstance(exc, TimeoutError)
                    else None,
                    "model_call_records": [
                        *state.get("model_call_records", []),
                        {
                            "purpose": "research_assessment",
                            "model_invocations": 1,
                            "model_identity": _model_identity(self.model),
                            "execution": self.model_execution_kind,
                            "status": invocation_status,
                            "error_type": type(exc).__name__,
                            "input_tokens": getattr(exc, "input_tokens", None),
                            "output_tokens": getattr(exc, "output_tokens", None),
                            "total_tokens": (
                                getattr(exc, "input_tokens", None)
                                + getattr(exc, "output_tokens", None)
                                if getattr(exc, "input_tokens", None) is not None
                                and getattr(exc, "output_tokens", None) is not None
                                else None
                            ),
                            "elapsed_seconds": getattr(
                                exc, "caller_wait_elapsed_seconds", effective_timeout
                            ),
                            "deadline_seconds": effective_timeout,
                            "deadline_outcome": "timeout"
                            if uncertain
                            else "not_applicable",
                            "server_execution_status": "unknown"
                            if uncertain
                            else "not_reported",
                        },
                    ],
                }

        def inventory(state):
            status = state.get("assessment_status", "unavailable")
            assessment = state.get("assessment")
            limitation = state.get("assessment_limitation")
            try:
                inv = build_gap_inventory(
                    state["application_state"],
                    assessment=assessment,
                    assessment_status=status,
                    assessment_limitation=limitation,
                )
            except ValueError as exc:
                status = "invalid"
                assessment = None
                limitation = f"assessment structure rejected ({type(exc).__name__}); only application-observed gaps retained"
                inv = build_gap_inventory(
                    state["application_state"],
                    assessment_status="invalid",
                    assessment_limitation=limitation,
                )
            return {
                **record(
                    state,
                    "gap_inventory",
                    "updated",
                    f"{len(inv.gaps)} known gaps retained",
                ),
                "inventory": inv,
                "assessment_status": status,
                "assessment": assessment,
                "assessment_limitation": limitation,
            }

        def decide_termination(state):
            reason = state.get("termination_reason")
            elapsed = self.now() - state["started_at"]
            if _has_uncertain_invocation(state.get("model_call_records", [])):
                reason = "uncertain_server_execution"
            elif reason:
                pass
            elif elapsed >= self.budgets.overall_timeout_seconds:
                reason = "overall_deadline_reached"
            elif (
                state.get("assessment_status") == "valid"
                and not state["inventory"].gaps
            ):
                reason = "provisional_coverage_achieved"
            elif (
                state.get("assessment_status")
                in {"invalid", "unavailable", "cancelled"}
                and not state["inventory"].gaps
                and bool(state["application_state"].operations)
                and all(
                    item.executed and item.supported
                    for item in state["application_state"].operations
                )
            ):
                reason = "known_procedural_requirements_completed"
            elif state.get("model_invocations", 0) >= self.budgets.model_invocations:
                reason = "model_call_budget_exhausted"
            elif state.get("action_dispatches", 0) >= self.budgets.production_actions:
                reason = "production_action_budget_exhausted"
            elif state.get("round_number", 0) >= self.budgets.followup_rounds:
                reason = "iteration_budget_exhausted"
            elif state.get("no_progress", 0) >= self.budgets.no_progress_rounds:
                reason = "no_progress"
            elif (
                state.get("assessment_status")
                in {
                    "invalid",
                    "unavailable",
                    "cancelled",
                }
                and not state["inventory"].gaps
            ):
                reason = "assessment_unavailable_no_actionable_gaps"
            if reason:
                return {
                    **record(
                        state,
                        "termination",
                        reason,
                        "bounded investigation termination condition reached",
                    ),
                    "termination_reason": reason,
                }
            return record(
                state,
                "termination_check",
                "continue",
                "actionable bounded investigation remains",
            )

        def propose(state):
            app = state["application_state"]
            if _has_uncertain_invocation(state.get("model_call_records", [])):
                return {
                    **record(
                        state,
                        "proposal",
                        "skipped_after_uncertain_invocation",
                        "no follow-up model invocation started while server execution is unknown",
                    ),
                    "termination_reason": "uncertain_server_execution",
                }
            remaining = app.budget.model_invocations_remaining
            if remaining <= 0:
                return {
                    **record(
                        state,
                        "proposal",
                        "budget_exhausted",
                        "no model invocation allowance in application state",
                    ),
                    "termination_reason": "model_call_budget_exhausted",
                }
            context = build_followup_context(
                app,
                state["inventory"],
                existing_evidence_context=self.evidence_context(self.production),
            )
            remaining_overall = self.budgets.overall_timeout_seconds - (
                self.now() - state["started_at"]
            )
            if remaining_overall <= 0:
                return {
                    **record(
                        state,
                        "proposal",
                        "overall_deadline_reached",
                        "overall investigation deadline elapsed before model call",
                    ),
                    "termination_reason": "overall_deadline_reached",
                }
            effective_timeout = min(
                self.budgets.invocation_timeout_seconds, remaining_overall
            )
            invocation = invoke_gap_decision(
                self.model,
                context,
                timeout_seconds=effective_timeout,
            )
            calls = state.get("model_invocations", 0) + invocation.model_invocations
            model_call_record = {
                "purpose": "followup_proposal",
                "model_invocations": invocation.model_invocations,
                "model_identity": _model_identity(self.model),
                "execution": self.model_execution_kind,
                "status": invocation.status,
                "input_tokens": invocation.input_tokens,
                "output_tokens": invocation.output_tokens,
                "total_tokens": invocation.input_tokens + invocation.output_tokens
                if invocation.input_tokens is not None
                and invocation.output_tokens is not None
                else None,
                "elapsed_seconds": (
                    invocation.latency_ms / 1000
                    if invocation.latency_ms is not None
                    else None
                ),
                "deadline_seconds": effective_timeout,
                "deadline_outcome": invocation.status,
                "server_execution_status": invocation.server_generation_status,
            }
            out = {
                **record(
                    state,
                    "proposal",
                    invocation.status,
                    "follow-up decision invocation completed",
                    action=None,
                ),
                "invocation_outcome": invocation,
                "model_invocations": calls,
                "input_tokens": _sum(
                    state.get("input_tokens"), invocation.input_tokens
                ),
                "output_tokens": _sum(
                    state.get("output_tokens"), invocation.output_tokens
                ),
                "proposal_context": context,
                "invocation_outcomes": [
                    *state.get("invocation_outcomes", []),
                    invocation.model_dump(mode="json", exclude={"proposal"}),
                ],
                "model_call_records": [
                    *state.get("model_call_records", []),
                    model_call_record,
                ],
            }
            if invocation.status != "success" or invocation.proposal is None:
                out["termination_reason"] = (
                    "overall_deadline_reached"
                    if invocation.status == "timeout"
                    and effective_timeout < self.budgets.invocation_timeout_seconds
                    else {
                        "timeout": "invocation_deadline_reached",
                        "cancelled": "invocation_cancelled",
                        "budget_exhausted": "model_call_budget_exhausted",
                        "transport_failure": "proposal_transport_failure",
                        "invalid_structured_output": "invalid_followup_proposal",
                    }.get(invocation.status, "invalid_followup_proposal")
                )
                return out
            try:
                validated = validate_followup_proposal(
                    invocation.proposal, context, app
                )
            except ValueError as exc:
                out["proposal_history"] = [
                    *state.get("proposal_history", []),
                    {
                        "proposal": invocation.proposal.model_dump(mode="json"),
                        "status": "rejected",
                        "reason": str(exc),
                    },
                ]
                out["termination_reason"] = "invalid_followup_proposal"
                return out
            out["proposal"] = validated
            out["proposal_history"] = [
                *state.get("proposal_history", []),
                validated.model_dump(mode="json"),
            ]
            return out

        def dispatch(state):
            proposal = state["proposal"]
            if proposal.action == "no_useful_action":
                return {
                    **record(
                        state,
                        "dispatch",
                        "no_useful_action",
                        "model selected no useful supported action",
                    ),
                    "termination_reason": "no_useful_supported_followup",
                }
            if proposal.action == "leave_unsupported_unresolved":
                return {
                    **record(
                        state,
                        "dispatch",
                        "unsupported_preserved",
                        "unsupported objective remains unresolved",
                    ),
                    "termination_reason": "unsupported_objective",
                }
            # Rebuild current app state and context immediately before dispatch.
            app = self.observe(
                state.get("initial_execution"),
                self.production,
                tuple(state.get("actions", ())),
            )
            app = self._with_remaining_budgets(app, state)
            inv = build_gap_inventory(
                app,
                assessment=state.get("assessment"),
                assessment_status=state.get("assessment_status", "unavailable"),
                assessment_limitation=state.get("assessment_limitation"),
            )
            context = build_followup_context(
                app,
                inv,
                existing_evidence_context=self.evidence_context(self.production),
            )
            try:
                fresh = validate_followup_proposal(
                    FollowupProposal(
                        action=proposal.action, arguments=proposal.arguments
                    ),
                    context,
                    app,
                )
                action, inputs = _action_inputs(fresh, context)
                if (
                    action == "retrieve_document"
                    and state.get("document_attempts", 0)
                    >= self.budgets.document_attempts
                ):
                    raise ValueError("investigation document-attempt budget exhausted")
                if state.get("action_dispatches", 0) >= self.budgets.production_actions:
                    raise ValueError("investigation production-action budget exhausted")
                if self.now() >= self._investigation_deadline:
                    raise TimeoutError(
                        "overall investigation deadline elapsed before dispatch"
                    )
                before_signature = _signature(app, self.production)
                before_gap_count = len(state["inventory"].gaps)
                before_source_count = len(self.production.workspace.entries)
                step = ExecutableStep(
                    step_id=f"followup-{state['round_number'] + 1}",
                    action=action,
                    description=f"validated iterative follow-up: {action}",
                    inputs=inputs,
                    expected_output_type=_output_type(action),
                )
                outcome = self.production.handlers[action](
                    step,
                    inputs,
                    ActionExecutionContext(
                        run_id=self.run_id, plan_id=state["round_number"].__str__()
                    ),
                )
                actions = [
                    *state.get("actions", []),
                    {
                        "action": action,
                        "execution": self.production_execution_kind,
                        "arguments": _safe_inputs(inputs),
                        "status": "reused"
                        if outcome.reused_attempt_id
                        else "completed",
                        "reused_attempt_id": outcome.reused_attempt_id,
                        "output": outcome.output.model_dump(mode="json"),
                    },
                ]
                outcomes = [
                    *state.get("execution_outcomes", []),
                    {
                        "action": action,
                        "execution": self.production_execution_kind,
                        "status": "reused"
                        if outcome.reused_attempt_id
                        else "completed",
                        "reused_attempt_id": outcome.reused_attempt_id,
                        "output": outcome.output.model_dump(mode="json"),
                        "limitations": list(outcome.limitations),
                    },
                ]
                n = state["round_number"] + 1
                measured = outcome.resources
                return {
                    **record(
                        state,
                        "dispatch",
                        "completed",
                        "existing production handler returned",
                        action,
                    ),
                    "actions": actions,
                    "execution_outcomes": outcomes,
                    # This admitted logical dispatch may have been physically
                    # executed before a crash and then recovered from the
                    # operation store.  The application checkpoint predates
                    # that dispatch, so count its consumption once even when
                    # the completed outcome is reused.  Reuse remains distinct
                    # from creating another physical attempt.
                    "action_dispatches": state.get("action_dispatches", 0) + 1,
                    "model_invocations": state.get("model_invocations", 0)
                    + (measured.model_invocations or 0),
                    "input_tokens": _sum(
                        state.get("input_tokens"), measured.input_tokens
                    ),
                    "output_tokens": _sum(
                        state.get("output_tokens"), measured.output_tokens
                    ),
                    "document_attempts": self.production.workspace.document_attempts,
                    "round_number": n,
                    "pending_action": action,
                    "before_signature": before_signature,
                    "previous_gap_count": before_gap_count,
                    "source_count_before": before_source_count,
                    "previous_operations": [
                        item.model_dump(mode="json") for item in app.operations
                    ],
                }
            except OperationOutcomePersisted:
                # The persistent graph owns this recovery boundary. Treating it
                # as an ordinary failed action would hide a durable outcome.
                raise
            except (
                ExpectedActionFailure,
                ValueError,
                RuntimeError,
                TypeError,
                TimeoutError,
            ) as exc:
                outcomes = [
                    *state.get("execution_outcomes", []),
                    {
                        "action": proposal.action,
                        "execution": self.production_execution_kind,
                        "status": "failed",
                        "error_type": type(exc).__name__,
                    },
                ]
                return {
                    **record(
                        state,
                        "dispatch",
                        "failed",
                        f"follow-up rejected or failed: {type(exc).__name__}",
                        proposal.action,
                    ),
                    "execution_outcomes": outcomes,
                    "action_dispatches": state.get("action_dispatches", 0)
                    + int("step" in locals()),
                    "document_attempts": self.production.workspace.document_attempts,
                    "termination_reason": (
                        "overall_deadline_reached"
                        if isinstance(exc, TimeoutError)
                        else "required_content_unavailable"
                        if isinstance(exc, ExpectedActionFailure)
                        and any(
                            term in exc.category.casefold()
                            for term in ("unavailable", "not_found", "document")
                        )
                        else "expected_execution_failure"
                    ),
                }

        def progress(state):
            app = state["application_state"]
            current = _signature(app, self.production)
            previous = state.get(
                "before_signature", state.get("previous_signature", "")
            )
            meaningful = current != previous
            procedural = []
            acquisition = []
            for operation in app.operations:
                if state.get("round_number", 0) == 0:
                    break
                before = next(
                    (
                        item
                        for item in state.get("previous_operations", [])
                        if item["operation"] == operation.operation
                    ),
                    None,
                )
                if operation.executed and not (before and before.get("executed")):
                    procedural.append(f"completed {operation.operation}")
            action = state.get("pending_action")
            if (
                action == "read_source_sections"
                and self.production.ledger.snapshot().evidence
            ):
                acquisition.append("registered exact passage evidence")
            elif (
                action == "search_general_information"
                or action == "search_scholarly_literature"
            ):
                if len(self.production.workspace.entries) > state.get(
                    "source_count_before", 0
                ):
                    acquisition.append(
                        "discovered source metadata; no passage evidence implied"
                    )
            elif action == "inspect_source" and meaningful:
                acquisition.append("inspected source content became available")
            elif action == "retrieve_document" and meaningful:
                acquisition.append("document content acquisition state changed")
            provisional = []
            if state.get("assessment_status") == "valid" and len(
                state["inventory"].gaps
            ) < state.get("previous_gap_count", len(state["inventory"].gaps)):
                provisional.append(
                    "validated assessment reports fewer known gaps; provisional only"
                )
            meaningful = bool(procedural or acquisition or provisional)
            row = ProgressObservation(
                round_number=state.get("round_number", 0),
                procedural=tuple(procedural),
                acquisition=tuple(acquisition),
                provisional_scientific=tuple(provisional),
                observable_progress=meaningful,
            )
            completed_round = state.get("round_number", 0) > 0
            stalled = (
                0 if meaningful else state.get("no_progress", 0) + int(completed_round)
            )
            return {
                **record(
                    state,
                    "progress",
                    "progress" if meaningful else "no_progress",
                    "compared deterministic execution/evidence signature",
                ),
                "application_state": app,
                "progress_history": [
                    *state.get("progress_history", []),
                    row.model_dump(mode="json"),
                ],
                "no_progress": stalled,
                "previous_signature": current,
                "pending_action": None,
                "previous_operations": [
                    item.model_dump(mode="json") for item in app.operations
                ],
                "previous_gap_count": len(state["inventory"].gaps),
                "unit_pause": unit_boundaries,
            }

        builder = StateGraph(_GraphState)
        for name, fn in (
            ("initial_execution", initial),
            ("observe", observe),
            ("assess", assess),
            ("inventory", inventory),
            ("terminate", decide_termination),
            ("propose", propose),
            ("dispatch", dispatch),
            ("progress", progress),
        ):
            builder.add_node(name, fn)
        builder.add_edge(START, "initial_execution")
        builder.add_edge("initial_execution", "observe")
        builder.add_edge("observe", "assess")
        builder.add_edge("assess", "inventory")
        builder.add_edge("inventory", "progress")
        builder.add_conditional_edges(
            "terminate",
            lambda s: (
                "end"
                if s.get("termination_reason")
                else "pause"
                if s.get("unit_pause")
                else "propose"
            ),
            {"end": END, "pause": END, "propose": "propose"},
        )
        builder.add_conditional_edges(
            "propose",
            lambda s: "end" if s.get("termination_reason") else "dispatch",
            {"end": END, "dispatch": "dispatch"},
        )
        builder.add_conditional_edges(
            "dispatch",
            lambda s: "end" if s.get("termination_reason") else "observe",
            {"end": END, "observe": "observe"},
        )
        builder.add_edge("progress", "terminate")
        return builder.compile(checkpointer=checkpointer)

    def _with_remaining_budgets(
        self, app: ApplicationResearchState, state: _GraphState
    ) -> ApplicationResearchState:
        return app.model_copy(
            update={
                "budget": app.budget.model_copy(
                    update={
                        "model_invocations_remaining": max(
                            0,
                            self.budgets.model_invocations
                            - state.get("model_invocations", 0),
                        ),
                        "action_dispatches_remaining": max(
                            0,
                            self.budgets.production_actions
                            - state.get("action_dispatches", 0),
                        ),
                        "document_attempts_remaining": max(
                            0,
                            self.budgets.document_attempts
                            - state.get("document_attempts", 0),
                        ),
                    }
                )
            }
        )


def _action_inputs(
    proposal: ValidatedFollowupProposal, context: FollowupDecisionContext
):
    args = proposal.arguments
    refs = proposal.canonical_references
    action = proposal.action
    if action in {"search_general_information", "search_scholarly_literature"}:
        return action, SearchInputs(query=args["query"], limit=3)
    if action == "inspect_source":
        return action, SourceInputs(source_id=refs["source_id"])
    if action == "retrieve_document":
        return action, SourceInputs(source_id=refs["source_id"])
    if action == "read_source_sections":
        source_id = refs["source_id"]
        source_alias = args["source_alias"]
        source = next(
            item for item in context.sources if item.source_alias == source_alias
        )
        section = next(
            item
            for item in source.sections
            if item.section_alias == args["section_alias"]
        )
        if args["start_offset"] != 0:
            raise ValueError(
                "production read handler supports section reads from offset zero only"
            )
        return action, ReadSectionInputs(
            source_id=source_id,
            section_ids=(section.section_id,),
            max_characters=args["max_characters"],
        )
    if action == "calculate_mean":
        return action, MeanInputs(values=tuple(args["values"]))
    if action == "calculate_accuracy":
        return action, AccuracyInputs(
            correct_predictions=args["correct_predictions"],
            total_predictions=args["total_predictions"],
        )
    if action == "calculate_percentage_change":
        value = context.numeric_results[args["old_value_alias"]]
        return action, PercentageChangeInputs(
            old_value=value, new_value=args["new_value"]
        )
    raise ValueError(f"unsupported dispatch action {action}")


def _output_type(action: Action) -> str:
    return {
        "search_general_information": "candidate_sources",
        "search_scholarly_literature": "candidate_sources",
        "inspect_source": "inspected_source",
        "retrieve_document": "extracted_document",
        "list_source_sections": "section_inventory",
        "read_source_sections": "returned_passages",
        "calculate_mean": "numerical_result",
        "calculate_percentage_change": "numerical_result",
        "calculate_accuracy": "numerical_result",
        "generate_structured_claims": "claim_generation_result",
    }[action]


def _safe_inputs(inputs):
    data = inputs.model_dump(mode="json")
    return data


def _sum(current: int | None, addition: int | None) -> int | None:
    if current is None or addition is None:
        return None
    return current + addition


def _signature(
    app: ApplicationResearchState, production: ProductionResearchRuntime
) -> str:
    return json.dumps(
        {
            "operations": [x.model_dump(mode="json") for x in app.operations],
            "searches": [
                x.model_dump(mode="json")
                for x in app.searches
                if x.succeeded and x.result_count > 0
            ],
            "sources": [x.model_dump(mode="json") for x in app.sources],
            "evidence": [x.evidence_id for x in production.ledger.snapshot().evidence],
        },
        sort_keys=True,
    )


def _jsonable(value):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return value
    if value is None:
        return None
    return {"type": type(value).__name__, "status": getattr(value, "status", None)}


def _jsonable_state(state: dict) -> dict[str, object]:
    def convert(value):
        if hasattr(value, "model_dump"):
            return value.model_dump(mode="json")
        if isinstance(value, dict):
            return {str(key): convert(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return _jsonable(value)

    return {key: convert(value) for key, value in state.items() if key != "started_at"}


def _restore_continuation_graph_state(value: dict[str, object]) -> dict:
    """Rebuild graph-only typed contracts from the explicit JSON snapshot."""
    from pydantic import ValidationError

    state = dict(value)
    typed_fields = {
        "application_state": ApplicationResearchState,
        "inventory": GapInventory,
        "assessment": ResearchAssessment,
        "proposal_context": FollowupDecisionContext,
        "proposal": ValidatedFollowupProposal,
        "invocation_outcome": InvocationOutcome,
    }
    for name, contract in typed_fields.items():
        if isinstance(state.get(name), dict):
            state[name] = contract.model_validate(state[name])
    if isinstance(state.get("initial_execution"), dict):
        try:
            state["initial_execution"] = ProgressiveResearchResult.model_validate(
                state["initial_execution"]
            )
        except ValidationError:
            # Supported custom initial executors may return their own JSON object.
            pass
    return state


def _initial_resource(result, name, default):
    direct = (
        result.get(name, default)
        if isinstance(result, dict)
        else getattr(result, name, default)
    )
    if direct is not default:
        return direct
    resources = (
        result.get("resources")
        if isinstance(result, dict)
        else getattr(result, "resources", None)
    )
    if isinstance(resources, dict):
        return resources.get(name, default)
    return getattr(resources, name, default)


def _bounded_call(function, *args, timeout_seconds: float):
    """Bound caller waiting; a timed-out daemon task may still finish remotely."""
    started = time.monotonic()
    result_queue: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=1)

    def run():
        try:
            result_queue.put(("result", function(*args)))
        except Exception as exc:  # noqa: BLE001 - transfer callback failures to graph thread
            result_queue.put(("error", exc))

    worker = threading.Thread(
        target=run, name="aion-investigation-assessment", daemon=True
    )
    worker.start()
    try:
        kind, value = result_queue.get(timeout=timeout_seconds)
    except queue.Empty as exc:
        error = TimeoutError(
            "assessment caller wait expired; server-side generation state is unknown"
        )
        error.caller_wait_elapsed_seconds = max(0.0, time.monotonic() - started)
        raise error from exc
    if kind == "error":
        try:
            value.caller_wait_elapsed_seconds = max(0.0, time.monotonic() - started)
        except (AttributeError, TypeError):
            pass
        raise value
    return value


def _actual_usage(records, field):
    actual = [row for row in records if row.get("execution") == "actual"]
    if not actual:
        return 0
    values = [row.get(field) for row in actual]
    if any(value is None for value in values):
        return None
    return sum(values)


def _model_identity(model):
    for value in (getattr(model, "model", None), getattr(model, "model_name", None)):
        if isinstance(value, str) and value.strip():
            return value
    return type(model).__name__


def _actual_total(records):
    actual = [row for row in records if row.get("execution") == "actual"]
    if not actual:
        return 0
    values = [row.get("total_tokens") for row in actual]
    return None if any(value is None for value in values) else sum(values)


def _workspace_http_requests(summary):
    summary = summary.get("counters", summary)
    keys = (
        "search_http_requests",
        "inspection_http_requests",
        "document_http_requests",
    )
    values = [summary.get(key) for key in keys if key in summary]
    return (
        None
        if any(value is None for value in values)
        else sum(values)
        if values
        else None
    )
