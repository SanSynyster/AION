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
    StepExecutionResult,
    StepResourceMeasurements,
)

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


type ActionOutput = Annotated[
    (
        CandidateSourcesOutput
        | InspectedSourceOutput
        | ExtractedDocumentOutput
        | SectionInventoryOutput
        | ReturnedPassagesOutput
        | NumericalResultOutput
        | ClaimGenerationOutput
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
    return len(output.claim_ids)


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
    return StepExecutionResult(
        step_id=step.step_id,
        action=step.action,
        status=status,
        output_type=output.output_type if output is not None else None,
        output_references=_output_references(output) if output is not None else (),
        output_count=_output_count(output) if output is not None else None,
        limitations=limitations,
        failure_category=failure_category,
        resources=resources or StepResourceMeasurements(),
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
