"""Persistent stage orchestration for the existing AION research capabilities."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from aion.iterative_investigation import (
    InvestigationResult,
)
from aion.operation_recovery import OperationOutcomePersisted
from aion.plan_executor import NumericalResultOutput, StepExecutionResult
from aion.procedural_verification import verify_procedural_requirements
from aion.production_research import ProductionResearchResult
from aion.progressive_research import ProgressiveResearchResult, ResearchRequirement
from aion.research_run import (
    ResearchDependencies,
    ResearchRunConfig,
    _fallback,
    _has_uncertain_server_execution,
    _known_model_attempts,
    _render_verification_summary,
    _synthesis_has_uncertain_server_execution,
    build_synthesis_context,
    investigation_budget_for_run,
    invoke_direct_response,
    render_evidence_report,
    select_research_route,
)
from aion.sessions import (
    HumanDecisionRecord,
    InterventionRequest,
    ResearchSession,
    ResourceEstimate,
    StudioResearchInput,
)
from aion.synthesis import SynthesisRunResult, render_markdown, synthesize
from aion.verification import (
    VerificationDependencies,
    decompose_response,
    select_verification_findings,
    verify_response,
    verify_response_deterministically,
)


class PersistentResearchGraphState(TypedDict, total=False):
    """Only the validated session payload crosses graph/checkpoint boundaries."""

    session_json: str
    question: str | None
    session_id: str | None
    interaction_profile: str | None
    interaction_policy: dict[str, Any] | None
    intervention_context: dict[str, Any] | None
    configuration: dict[str, Any] | None


def _replace(session: ResearchSession, **changes) -> ResearchSession:
    data = session.model_dump(mode="python")
    data.update(changes)
    data["updated_at"] = datetime.now(UTC)
    return ResearchSession.model_validate(data)


def _operation_history(
    dependencies: ResearchDependencies, session_id: str
) -> list[dict]:
    store = dependencies.operation_store
    if store is None:
        return []
    rows = []
    for row in store.investigation(session_id):
        outcome = row.get("outcome")
        rows.append(
            {key: value for key, value in row.items() if key not in {"outcome"}}
            | {
                "outcome": outcome.model_dump(mode="json")
                if hasattr(outcome, "model_dump")
                else outcome
            }
        )
    return rows


def _route(session: ResearchSession) -> str:
    return session.route or "research"


def _configuration(session: ResearchSession) -> ResearchRunConfig:
    return session.configuration or ResearchRunConfig(run_id=session.session_id)


def _proposal_identity(session: ResearchSession) -> str:
    representation = {
        "question": session.original_question,
        "route": session.route,
        "analysis": session.question_analysis.model_dump(mode="json")
        if session.question_analysis
        else None,
        "requirements": [item.model_dump(mode="json") for item in session.requirements],
        "plan": session.executable_plan.model_dump(mode="json")
        if session.executable_plan
        else None,
        "strategy": session.progress.get("investigation_proposal", {}),
        "limits": session.progress.get("hard_resource_limits", {}),
    }
    request = InterventionRequest.identified(
        session_id=session.session_id,
        intervention_type="proposal_approval",
        representation=representation,
        reason="The configured interaction profile requires review before investigation.",
        context=representation,
        response_schema={"decision": ["approve", "reject"]},
    )
    return request.request_id


def _validate_intervention_response(
    request: InterventionRequest, response: object
) -> dict[str, object]:
    if not isinstance(response, dict):
        raise TypeError("intervention response must be a structured object")
    if response.get("request_id") != request.request_id:
        raise ValueError(
            "intervention response identity does not match pending request"
        )
    decision = response.get("decision")
    if request.intervention_type == "clarification":
        if decision == "unavailable":
            return {"decision": "unavailable", "request_id": request.request_id}
        if decision != "provide":
            raise ValueError("clarification decision must be provide or unavailable")
        values = response.get("values")
        if not isinstance(values, dict):
            raise ValueError("clarification values must be an object")
        schema = request.context.get("required_inputs", {})
        if not isinstance(schema, dict) or set(values) != set(schema):
            raise ValueError("clarification must provide exactly the required inputs")
        for name, requirement in schema.items():
            if not isinstance(requirement, dict):
                raise TypeError("required input schema is malformed")
            value = values[name]
            if requirement.get("type") == "integer":
                if not isinstance(value, int) or isinstance(value, bool):
                    raise ValueError(f"{name} must be an integer")
            elif requirement.get("type") == "number":
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    raise ValueError(f"{name} must be numeric")
            else:
                raise ValueError(f"unsupported clarification type for {name}")
            minimum = requirement.get("minimum")
            if minimum is not None and value < minimum:
                raise ValueError(f"{name} is below its allowed minimum")
            maximum = requirement.get("maximum")
            if maximum is not None and value > maximum:
                raise ValueError(f"{name} exceeds its allowed maximum")
        if values.get("total_predictions", 1) < values.get("correct_predictions", 0):
            raise ValueError("total_predictions cannot be below correct_predictions")
        return {
            "decision": "provide",
            "request_id": request.request_id,
            "values": values,
        }
    if decision not in {"approve", "reject"}:
        raise ValueError("approval decision must be approve or reject")
    return {"decision": decision, "request_id": request.request_id}


def _intervention_response_model(request: InterventionRequest) -> type[BaseModel]:
    """Build LangGraph's typed resume schema with this request's identity bound."""
    response_config = ConfigDict(extra="forbid", strict=True)
    request_field = (Literal[request.request_id], ...)
    if request.intervention_type == "clarification":
        input_fields = {}
        schemas = request.context.get("required_inputs", {})
        if not isinstance(schemas, dict):
            raise ValueError("clarification request has malformed input schema")
        for name, schema in schemas.items():
            if not isinstance(schema, dict):
                raise TypeError("clarification request has malformed input schema")
            input_type = schema.get("type")
            if input_type == "integer":
                input_fields[name] = (
                    int,
                    Field(
                        ge=schema.get("minimum"),
                        le=schema.get("maximum"),
                    ),
                )
            elif input_type == "number":
                input_fields[name] = (
                    float,
                    Field(
                        ge=schema.get("minimum"),
                        le=schema.get("maximum"),
                    ),
                )
            else:
                raise ValueError(f"unsupported clarification type for {name}")
        values_model = create_model(
            f"ClarificationValues_{request.request_id}",
            __config__=response_config,
            **input_fields,
        )

        class ClarificationBase(BaseModel):
            model_config = response_config

            @model_validator(mode="after")
            def values_match_decision(self):
                if self.decision == "provide" and self.values is None:
                    raise ValueError("provide decision requires values")
                if self.decision == "unavailable" and self.values is not None:
                    raise ValueError("unavailable decision cannot include values")
                return self

        return create_model(
            f"ClarificationResponse_{request.request_id}",
            __base__=ClarificationBase,
            request_id=request_field,
            decision=(Literal["provide", "unavailable"], ...),
            values=(values_model | None, None),
        )
    return create_model(
        f"ApprovalResponse_{request.request_id}",
        __config__=response_config,
        request_id=request_field,
        decision=(Literal["approve", "reject"], ...),
    )


def validate_pending_intervention(
    graph, config: dict, request_id: str, response: object
) -> dict[str, object]:
    """Validate a response against the current persisted interrupt before resume."""
    snapshot = graph.get_state(config)
    if not snapshot.values:
        raise ValueError("research session has no persisted state")
    session = ResearchSession.from_json(snapshot.values["session_json"])
    request = session.pending_intervention
    if request is None or request.request_id != request_id:
        raise ValueError("intervention identity is stale or does not match the session")
    pending_interrupts = [
        item for task in snapshot.tasks for item in getattr(task, "interrupts", ())
    ]
    if not any(
        isinstance(item.value, dict)
        and item.value.get("request_id") == request_id
        and item.value.get("intervention_type") == request.intervention_type
        for item in pending_interrupts
    ):
        raise ValueError("the matching intervention is not currently interrupting")
    return _validate_intervention_response(request, response)


def _remaining_seconds(session: ResearchSession) -> float:
    started = session.progress.get("persistent_run_started_epoch")
    if not isinstance(started, (int, float)):
        return _configuration(session).overall_timeout_seconds
    return max(
        0.0,
        _configuration(session).overall_timeout_seconds - (time.time() - started),
    )


def _initial_progress(result: InvestigationResult) -> dict:
    initial = (
        result.initial_execution if isinstance(result.initial_execution, dict) else {}
    )
    return initial


def _session_from_investigation(
    session: ResearchSession,
    result: InvestigationResult,
    runtime: object,
) -> ResearchSession:
    initial = _initial_progress(result)
    classification = initial.get("classification")
    requirements = tuple(
        ResearchRequirement.model_validate(item)
        for item in initial.get("requirements", ())
        if isinstance(item, dict)
    )
    if not result.unresolved_gaps and result.termination_reason in {
        "provisional_coverage_achieved",
        "known_procedural_requirements_completed",
    }:
        requirements = tuple(
            item.model_copy(update={"satisfied": True}) if item.supported else item
            for item in requirements
        )
    numeric_rows = list(initial.get("numerical_results", ()))
    numbers: dict[str, NumericalResultOutput] = {}
    records: list[StepExecutionResult] = []
    for index, row in enumerate(numeric_rows, 1):
        if not isinstance(row, dict) or row.get("status") != "completed":
            continue
        result_id = str(row.get("result_id", f"N{index}"))
        value = row.get("value")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            numbers[result_id] = NumericalResultOutput(
                output_type="numerical_result", value=float(value)
            )
            action = row.get("operation")
            if action in {
                "calculate_mean",
                "calculate_percentage_change",
                "calculate_accuracy",
            }:
                records.append(
                    StepExecutionResult(
                        step_id=result_id,
                        action=action,
                        status="completed",
                        output_type="numerical_result",
                        output_count=1,
                        run_id=result.run_id,
                    )
                )
    production = getattr(runtime, "production", None)
    workspace = production.workspace.snapshot() if production is not None else None
    ledger = production.ledger.snapshot() if production is not None else None
    invocations = []
    for raw in result.resources.get("invocations", ()):
        if isinstance(raw, dict):
            try:
                from aion.gap_driven_research import InvocationOutcome

                invocations.append(
                    InvocationOutcome.model_validate(
                        {
                            "status": raw.get("status", "transport_failure"),
                            "error_type": raw.get("error_type"),
                            "error_message": raw.get("error_message"),
                            "model_invocations": raw.get("model_invocations", 0),
                            "input_tokens": raw.get("input_tokens"),
                            "output_tokens": raw.get("output_tokens"),
                            "latency_ms": raw.get("latency_ms"),
                            "caller_wait_ms": raw.get("caller_wait_ms"),
                            "server_execution_duration_ms": raw.get(
                                "server_execution_duration_ms"
                            ),
                            "timeout_seconds": raw.get(
                                "timeout_seconds",
                                session.configuration.investigation_budgets.invocation_timeout_seconds
                                if session.configuration
                                else 180.0,
                            ),
                            "client_wait_expired": raw.get(
                                "client_wait_expired",
                                raw.get("caller_wait_expired", False),
                            ),
                            "server_generation_status": raw.get(
                                "server_generation_status",
                                raw.get("server_execution_status", "unknown"),
                            ),
                        }
                    )
                )
            except ValueError:
                # The complete original model-call row remains in progress below.
                continue
    status = (
        "awaiting_continuation"
        if result.continuation_state is not None
        else "blocked"
        if result.termination_reason
        in {
            "expected_execution_failure",
            "invalid_followup_proposal",
            "required_content_unavailable",
        }
        else "in_progress"
    )
    changes = {
        "status": status,
        "question_analysis": classification,
        "requirements": requirements,
        "source_workspace": workspace,
        "evidence_ledger": ledger,
        "numerical_results": numbers,
        "step_execution_records": tuple(records),
        "invocation_outcomes": tuple(invocations),
        "remaining_work": tuple(item for item in requirements if not item.satisfied),
        "investigation_result": result,
        "investigation_continuation": result.continuation_state,
        "termination_reason": (
            "awaiting_continuation"
            if result.continuation_state is not None
            else result.termination_reason
        ),
        "progress": {
            **session.progress,
            "investigation": result.model_dump(mode="json"),
            "initial_execution": initial,
            "numerical_result_inputs_and_dependencies": numeric_rows,
            "resource_measurements": result.resources,
            "action_history": list(result.action_history),
            "assessment_history": list(result.assessment_history),
            "progress_history": [
                item.model_dump(mode="json") for item in result.progress_history
            ],
            "unresolved_gaps": list(result.unresolved_gaps),
            "unsupported_objectives": list(result.unsupported_objectives),
            "remaining_budget": result.resources,
            "investigation_unit_committed": (
                result.continuation_state.graph_state.get("round_number", 0)
                if result.continuation_state is not None
                else None
            ),
            "investigation_unit_committed_epoch": time.time(),
        },
        "limitations": tuple(
            dict.fromkeys((*session.limitations, *result.limitations))
        ),
    }
    return _replace(session, **changes)


def _session_from_progressive_result(
    session: ResearchSession,
    result: ProgressiveResearchResult,
    runtime: object,
) -> ResearchSession:
    """Persist the ordinary progressive runtime in the existing session contract."""
    production = getattr(runtime, "production", None)
    workspace = production.workspace.snapshot() if production is not None else None
    ledger = production.ledger.snapshot() if production is not None else None
    requirements = result.requirements
    source_workspace = (
        production.workspace.summary()
        if production is not None
        else (workspace.model_dump(mode="json") if workspace is not None else {})
    )
    evidence_ledger = (
        ledger.model_dump(mode="json") if ledger is not None else {"evidence": []}
    )
    resources = result.resources.model_dump(mode="json")
    resources.update(
        {
            "actual_model_invocations": sum(
                row.get("execution") == "actual" for row in result.invocation_records
            ),
            "simulated_model_invocations": sum(
                row.get("execution") == "simulated" for row in result.invocation_records
            ),
            "model_call_records": [dict(row) for row in result.invocation_records],
            "production_actions": result.resources.action_dispatches,
        }
    )
    investigation_data = {
        "original_question": result.question,
        "objectives": [],
        "unsupported_objectives": [
            item.model_dump(mode="json") for item in requirements if not item.supported
        ],
        "evidence_ledger": evidence_ledger,
        "source_workspace": source_workspace,
        "proposed_claims": [item.model_dump(mode="json") for item in ledger.claims]
        if ledger is not None
        else [],
        "limitations": list(result.limitations),
        "termination_reason": result.status,
        "action_history": [item.model_dump(mode="json") for item in result.events],
        "assessment_history": [
            result.structural_assessment.model_dump(mode="json")
            if hasattr(result.structural_assessment, "model_dump")
            else result.structural_assessment
        ],
        "phase2_executions": [dict(item) for item in result.phase2_executions],
        "resources": resources,
        "trajectory": [item.model_dump(mode="json") for item in result.events],
        "graph_transitions": ["progressive_research_completed"],
    }
    return _replace(
        session,
        status="in_progress",
        route="research",
        question_analysis=result.classification,
        requirements=requirements,
        remaining_work=tuple(item for item in requirements if not item.satisfied),
        source_workspace=workspace,
        evidence_ledger=ledger,
        progress={
            **session.progress,
            "progressive_research_result": result.model_dump(mode="json"),
            "phase2_executions": [dict(item) for item in result.phase2_executions],
            "investigation_data": investigation_data,
            "resource_measurements": resources,
            "parent_action_dispatches_consumed": result.resources.action_dispatches,
            "parent_action_dispatches_remaining": max(
                0,
                session.configuration.investigation_budgets.production_actions
                - result.resources.action_dispatches,
            )
            if session.configuration is not None
            else None,
        },
        termination_reason=result.status,
        limitations=tuple(dict.fromkeys((*session.limitations, *result.limitations))),
    )


def _session_from_plan_result(
    session: ResearchSession,
    result: ProductionResearchResult,
    runtime: object,
) -> ResearchSession:
    """Persist an actual ResearchPlanExecutor result from a supported plan fixture."""
    execution = result.execution
    numbers = {
        item.step_id: NumericalResultOutput(
            output_type="numerical_result", value=item.numerical_value
        )
        for item in execution.output_summaries
        if item.output_type == "numerical_result" and item.numerical_value is not None
    }
    production = getattr(runtime, "production", None)
    workspace = production.workspace.snapshot() if production is not None else None
    ledger = (
        production.ledger.snapshot()
        if production is not None
        else result.evidence_ledger
    )
    synthetic_investigation = {
        "original_question": session.original_question,
        "objectives": [
            item.model_dump(mode="json") for item in getattr(runtime, "objectives", ())
        ],
        "unsupported_objectives": [],
        "initial_execution": {
            "status": execution.status,
            "numerical_results": [
                {
                    "result_id": item.step_id,
                    "operation": next(
                        (
                            step.action
                            for step in runtime.plan.steps
                            if step.step_id == item.step_id
                        ),
                        "calculate_mean",
                    ),
                    "inputs": next(
                        (
                            step.inputs.model_dump(mode="json")
                            for step in runtime.plan.steps
                            if step.step_id == item.step_id
                        ),
                        {},
                    ),
                    "value": item.numerical_value,
                    "dependency_result_ids": list(
                        next(
                            (
                                step.dependencies
                                for step in runtime.plan.steps
                                if step.step_id == item.step_id
                            ),
                            (),
                        )
                    ),
                    "status": "completed",
                }
                for item in execution.output_summaries
                if item.output_type == "numerical_result"
                and item.numerical_value is not None
            ],
        },
        "action_history": [
            {
                "action": record.action,
                "arguments": next(
                    (
                        step.inputs.model_dump(mode="json")
                        for step in runtime.plan.steps
                        if step.step_id == record.step_id
                    ),
                    {},
                ),
                "status": record.status,
            }
            for record in execution.step_results
        ],
        "assessment_history": [],
        "gap_inventory": {},
        "followup_proposals": [],
        "execution_outcomes": [],
        "progress_history": [],
        "source_workspace": production.workspace.summary()
        if production is not None
        else result.workspace_summary,
        "evidence_ledger": ledger.model_dump(mode="json"),
        "proposed_claims": [item.model_dump(mode="json") for item in ledger.claims],
        "unresolved_gaps": [],
        "limitations": list(result.limitations),
        "termination_reason": execution.status,
        "resources": {
            "model_invocations": execution.resources.model_invocations,
            "input_tokens": execution.resources.input_tokens,
            "output_tokens": execution.resources.output_tokens,
            "production_actions": execution.resources.handler_dispatches,
            "invocations": [],
        },
        "graph_transitions": ["executable_plan_dispatched"],
        "trajectory": [],
    }
    requirements = tuple(getattr(runtime, "requirements", ()))
    return _replace(
        session,
        status="in_progress" if execution.status == "completed" else "blocked",
        executable_plan=runtime.plan,
        plan_execution=execution,
        source_workspace=workspace,
        evidence_ledger=ledger,
        numerical_results=numbers,
        step_execution_records=execution.step_results,
        resolved_dependencies=execution.resolved_reference_uses,
        requirements=requirements,
        question_analysis=getattr(
            runtime, "question_analysis", session.question_analysis
        ),
        remaining_work=tuple(item for item in requirements if not item.satisfied),
        termination_reason=execution.status,
        progress={
            **session.progress,
            "investigation_data": synthetic_investigation,
            "resource_measurements": execution.resources.model_dump(mode="json"),
            "actual_plan_execution": execution.model_dump(mode="json"),
            "remaining_budget": execution.budget.model_dump(mode="json"),
        },
        limitations=tuple(dict.fromkeys((*session.limitations, *result.limitations))),
    )


def _investigation_data(session: ResearchSession) -> dict | None:
    if session.investigation_result is not None:
        return session.investigation_result.model_dump(mode="json")
    value = session.progress.get("investigation_data")
    return value if isinstance(value, dict) else None


def build_persistent_research_graph(
    dependencies: ResearchDependencies,
    *,
    checkpointer=None,
    input_schema=None,
):
    """Build a stage-checkpointed graph around existing AION runtime functions.

    Existing iterative runtimes return at their committed progress boundary.
    The graph exposes that boundary as a deliberate dynamic interrupt, then
    reconstructs a fresh runtime for the next unit after continuation.
    """

    def persist(state: PersistentResearchGraphState, session: ResearchSession):
        update = {"session_json": session.to_json()}
        if "question" in state:
            update.update(
                question=None,
                session_id=None,
                interaction_profile=None,
                interaction_policy=None,
                intervention_context=None,
                configuration=None,
            )
        return update

    def interpret_question(state: PersistentResearchGraphState, config: RunnableConfig):
        if state.get("session_json"):
            session = ResearchSession.from_json(state["session_json"])
            if state.get("question") is not None:
                request = StudioResearchInput.model_validate(
                    {
                        "question": state["question"],
                        "session_id": state.get("session_id"),
                        "interaction_profile": state.get("interaction_profile")
                        or "autonomous",
                        "interaction_policy": state.get("interaction_policy"),
                        "intervention_context": state.get("intervention_context"),
                        "configuration": state.get("configuration"),
                    }
                )
                if request.question != session.original_question:
                    raise ValueError(
                        "Studio thread already belongs to an unrelated research question"
                    )
                raise ValueError(
                    "Studio thread already contains a research session; use a fresh thread"
                )
        else:
            request = StudioResearchInput.model_validate(
                {
                    "question": state.get("question"),
                    "session_id": state.get("session_id"),
                    "interaction_profile": state.get("interaction_profile")
                    or "autonomous",
                    "interaction_policy": state.get("interaction_policy"),
                    "intervention_context": state.get("intervention_context"),
                    "configuration": state.get("configuration"),
                }
            )
            thread_id = config.get("configurable", {}).get("thread_id")
            if not isinstance(thread_id, str) or not thread_id:
                raise ValueError("persistent Studio research requires a thread_id")
            if request.session_id and request.session_id != thread_id:
                raise ValueError("Studio session_id must match the LangGraph thread_id")
            session = ResearchSession(
                session_id=thread_id,
                original_question=request.question,
                configuration=(
                    ResearchRunConfig.model_validate(request.configuration)
                    if request.configuration is not None
                    else None
                ),
                interaction_policy=(
                    request.interaction_policy.model_dump(mode="python")
                    if request.interaction_policy is not None
                    else {"profile": request.interaction_profile}
                ),
                progress=(
                    request.intervention_context.model_dump(mode="json")
                    if request.intervention_context is not None
                    else {}
                ),
            )
        configuration, _phase2_runtime = dependencies.bind_phase2(
            _configuration(session)
        )
        session = _replace(session, configuration=configuration)
        route, limitations = select_research_route(
            session.original_question, configuration, dependencies
        )
        session = _replace(
            session,
            status="interpreted",
            route=route,
            limitations=tuple(dict.fromkeys((*session.limitations, *limitations))),
            progress={
                **session.progress,
                "selected_route": route,
                "persistent_run_started_epoch": session.progress.get(
                    "persistent_run_started_epoch", time.time()
                ),
            },
        )
        return persist(state, session)

    def direct_response(state: PersistentResearchGraphState):
        session = ResearchSession.from_json(state["session_json"])
        answer, outcome = invoke_direct_response(
            session.original_question, dependencies
        )
        session = _replace(
            session,
            status="in_progress",
            direct_response=answer,
            direct_invocation_outcome=outcome,
            progress={**session.progress, "direct_response_stage": "completed"},
        )
        return persist(state, session)

    def prepare_intervention(state: PersistentResearchGraphState):
        session = ResearchSession.from_json(state["session_json"])
        if session.status in {"blocked", "stopped", "finalised"}:
            return persist(state, session)
        policy = session.interaction_policy
        required_inputs = session.progress.get("required_inputs")
        if isinstance(required_inputs, dict) and required_inputs:
            missing = {
                name: schema
                for name, schema in required_inputs.items()
                if name not in session.clarifications
            }
            if missing:
                representation = {
                    "question": session.original_question,
                    "required_inputs": missing,
                    "known_context": session.progress.get("known_inputs", {}),
                }
                request = InterventionRequest.identified(
                    session_id=session.session_id,
                    intervention_type="clarification",
                    representation=representation,
                    reason="A required operation input is unavailable.",
                    context={
                        "question": session.original_question,
                        "required_inputs": missing,
                        "known_context": session.progress.get("known_inputs", {}),
                    },
                    response_schema={
                        "decision": ["provide", "unavailable"],
                        "values": missing,
                    },
                )
                return persist(
                    state,
                    _replace(
                        session, pending_intervention=request, status="in_progress"
                    ),
                )

        requires_review = _route(session) == "research" and (
            policy.profile == "approval_based"
            or (policy.profile == "guided" and policy.review_initial_proposal)
        )
        if requires_review:
            proposal_id = _proposal_identity(session)
            known = any(
                row.request.proposal_id == proposal_id and row.outcome == "accepted"
                for row in session.intervention_history
            )
            if not known:
                representation = {
                    "proposal_id": proposal_id,
                    "question": session.original_question,
                    "route": session.route,
                    "requirements": [
                        item.model_dump(mode="json") for item in session.requirements
                    ],
                    "strategy": session.progress.get("investigation_proposal", {}),
                    "hard_limits": session.progress.get("hard_resource_limits", {}),
                }
                request = InterventionRequest.identified(
                    session_id=session.session_id,
                    intervention_type="proposal_approval",
                    representation=representation,
                    reason="The configured profile requires approval before substantive investigation.",
                    context=representation,
                    response_schema={"decision": ["approve", "reject"]},
                    proposal_id=proposal_id,
                )
                return persist(
                    state,
                    _replace(session, pending_intervention=request, status="planned"),
                )

        estimate_data = session.progress.get("proposed_resource_estimate")
        operation_id = session.progress.get("proposed_operation_id")
        estimate_applies_now = not (
            session.investigation_continuation is None
            and session.progress.get("require_intervention_before_next_unit")
        )
        if (
            estimate_applies_now
            and isinstance(estimate_data, dict)
            and isinstance(operation_id, str)
        ):
            estimate = ResourceEstimate.model_validate(estimate_data)
            hard_limits = session.progress.get("hard_resource_limits")
            if not isinstance(hard_limits, dict):
                configured_budgets = _configuration(session).investigation_budgets
                hard_limits = {
                    "model_calls": configured_budgets.model_invocations,
                    "action_dispatches": configured_budgets.production_actions,
                    "document_attempts": configured_budgets.document_attempts,
                }
            supplied_consumption = session.progress.get("resource_consumption", {})
            if not isinstance(supplied_consumption, dict):
                supplied_consumption = {}
            # `resource_consumption` is the caller's prior cumulative baseline;
            # InvestigationResult.resources records consumption in this AION
            # execution. These are disjoint observations and must be added.
            # In particular, an explicit zero baseline must not hide measured
            # work. Missing keys mean no supplied prior consumption for that
            # category; unknown usage remains represented by the existing
            # optional estimate and resource-measurement contracts.
            measured_resources = (
                session.investigation_result.resources
                if session.investigation_result
                else {}
            )
            resource_mapping = {
                "model_calls": "model_invocations",
                "action_dispatches": "production_actions",
                "document_attempts": "document_attempts",
            }
            consumed = dict(supplied_consumption)
            for name, measured_name in resource_mapping.items():
                consumed[name] = consumed.get(name, 0) + measured_resources.get(
                    measured_name, 0
                )
            if isinstance(hard_limits, dict):
                for name, limit in hard_limits.items():
                    amount = getattr(estimate, name, None)
                    used = consumed.get(name, 0) if isinstance(consumed, dict) else 0
                    if amount is not None and amount + used > limit:
                        return persist(
                            state,
                            _replace(
                                session,
                                status="blocked",
                                termination_reason=f"hard_resource_limit:{name}",
                                limitations=tuple(
                                    dict.fromkeys(
                                        (
                                            *session.limitations,
                                            f"Operation blocked by hard {name} limit.",
                                        )
                                    )
                                ),
                            ),
                        )
            exceeded = any(
                (amount := getattr(estimate, name, None)) is not None
                and amount > threshold
                for name, threshold in policy.resource_approval_thresholds.items()
            )
            if exceeded:
                representation = {
                    "operation_id": operation_id,
                    "estimate": estimate.model_dump(mode="json"),
                    "thresholds": policy.resource_approval_thresholds,
                    "hard_limits": hard_limits,
                    "supplied_prior_consumption": supplied_consumption,
                    "measured_session_consumption": {
                        name: measured_resources.get(measured_name, 0)
                        for name, measured_name in resource_mapping.items()
                    },
                    "consumed": consumed,
                    "remaining": {
                        name: max(0, limit - consumed.get(name, 0))
                        for name, limit in hard_limits.items()
                        if isinstance(limit, (int, float))
                    },
                }
                request = InterventionRequest.identified(
                    session_id=session.session_id,
                    intervention_type="resource_approval",
                    representation=representation,
                    reason="The proposed operation exceeds a configured soft resource threshold.",
                    context=representation,
                    response_schema={"decision": ["approve", "reject"]},
                    operation_id=operation_id,
                    estimate=estimate,
                )
                known = any(
                    row.request.request_id == request.request_id
                    and row.outcome == "accepted"
                    for row in session.intervention_history
                )
                if not known:
                    return persist(
                        state,
                        _replace(
                            session, pending_intervention=request, status="planned"
                        ),
                    )
        return persist(state, session)

    def await_human_intervention(state: PersistentResearchGraphState):
        session = ResearchSession.from_json(state["session_json"])
        request = session.pending_intervention
        if request is None:
            raise ValueError("human intervention node has no pending request")
        response = interrupt(
            {
                "request_id": request.request_id,
                "session_id": request.session_id,
                "intervention_type": request.intervention_type,
                "reason": request.reason,
                "context": request.context,
                "response_schema": request.response_schema,
                "proposal_id": request.proposal_id,
                "operation_id": request.operation_id,
                "estimate": request.estimate.model_dump(mode="json")
                if request.estimate
                else None,
            },
            response_schema=_intervention_response_model(request),
        )
        if isinstance(response, BaseModel):
            response = response.model_dump(exclude_none=True)
        validated = _validate_intervention_response(request, response)
        decision = validated["decision"]
        outcome = (
            "unavailable"
            if decision == "unavailable"
            else "accepted"
            if decision in {"provide", "approve"}
            else "rejected"
        )
        record = HumanDecisionRecord(
            request=request.model_copy(
                update={"state": "resolved" if outcome == "accepted" else outcome}
            ),
            response=validated,
            outcome=outcome,
        )
        changes: dict[str, object] = {
            "pending_intervention": None,
            "intervention_history": (*session.intervention_history, record),
        }
        if request.intervention_type == "clarification":
            if outcome == "accepted":
                values = validated["values"]
                changes["clarifications"] = {**session.clarifications, **values}
                changes["progress"] = {
                    **session.progress,
                    "clarification_provenance": {
                        **session.progress.get("clarification_provenance", {}),
                        **{name: "user_clarification" for name in values},
                    },
                }
            else:
                changes["status"] = "blocked"
                changes["termination_reason"] = "required_information_unavailable"
        elif outcome == "rejected":
            changes["status"] = "stopped"
            changes["termination_reason"] = f"{request.intervention_type}_rejected"
        return persist(state, _replace(session, **changes))

    def investigation(state: PersistentResearchGraphState):
        session = ResearchSession.from_json(state["session_json"])
        configuration = _configuration(session)
        remaining = _remaining_seconds(session)
        started = time.monotonic()
        continuation = session.investigation_continuation
        budgets = (
            continuation.budgets
            if continuation is not None
            else investigation_budget_for_run(configuration, remaining)
        )
        suspended_seconds = (
            max(
                0.0,
                time.time()
                - float(
                    session.progress.get(
                        "investigation_unit_committed_epoch", time.time()
                    )
                ),
            )
            if continuation is not None
            else 0.0
        )
        runtime = None
        try:
            effective_question = session.original_question
            if session.clarifications:
                effective_question += "\nUser-provided clarifications: " + json.dumps(
                    session.clarifications, sort_keys=True
                )
            configuration, phase2_runtime = dependencies.bind_phase2(configuration)
            factory_arguments = {
                "question": effective_question,
                "run_id": configuration.run_id,
                "model": dependencies.model,
                "budgets": budgets,
                "model_execution_kind": dependencies.model_execution_kind,
                "overall_deadline": started
                + max(
                    0.0,
                    budgets.overall_timeout_seconds
                    - (
                        continuation.elapsed_budget_seconds + suspended_seconds
                        if continuation is not None
                        else 0.0
                    ),
                ),
            }
            if phase2_runtime is not None:
                factory_arguments["phase2_runtime"] = phase2_runtime
            runtime = dependencies.investigation_factory(**factory_arguments)
            production_runtime = getattr(runtime, "production", None)
            if (
                dependencies.operation_store is not None
                and production_runtime is not None
            ):
                production_runtime.configure_operation_recovery(
                    dependencies.operation_store,
                    session_id=session.session_id,
                    fail_after_outcome=dependencies.fail_after_operation_outcome,
                )
            if hasattr(runtime, "invoke_unit"):
                result = runtime.invoke_unit(
                    continuation,
                    suspended_since_last_boundary_seconds=suspended_seconds,
                )
            else:
                result = runtime.invoke()
            if isinstance(result, ProductionResearchResult):
                session = _session_from_plan_result(session, result, runtime)
            elif isinstance(result, ProgressiveResearchResult):
                session = _session_from_progressive_result(session, result, runtime)
            else:
                if not isinstance(result, InvestigationResult):
                    result = InvestigationResult.model_validate(result)
                session = _session_from_investigation(session, result, runtime)
            if dependencies.operation_store is not None:
                session = _replace(
                    session,
                    progress={
                        **session.progress,
                        "operation_attempts": _operation_history(
                            dependencies, session.session_id
                        ),
                    },
                )
        except OperationOutcomePersisted as exc:
            session = _replace(
                session,
                status="awaiting_continuation",
                termination_reason="operation_outcome_persisted_before_graph_update",
                progress={
                    **session.progress,
                    "operation_recovery_pending": True,
                    "operation_recovery_attempted": False,
                    "operation_attempts": _operation_history(
                        dependencies, session.session_id
                    ),
                    "operation_recovery_identity": {
                        "logical_operation_id": exc.logical_operation_id,
                        "attempt_id": exc.attempt_id,
                    },
                },
            )
        except Exception as exc:  # noqa: BLE001 - preserve prior session state and failure
            production = getattr(runtime, "production", None)
            changes = {
                "status": "blocked",
                "termination_reason": "investigation_failure",
                "source_workspace": production.workspace.snapshot()
                if production
                else session.source_workspace,
                "evidence_ledger": production.ledger.snapshot()
                if production
                else session.evidence_ledger,
                "limitations": tuple(
                    dict.fromkeys(
                        (
                            *session.limitations,
                            f"Investigation failed: {type(exc).__name__}.",
                        )
                    )
                ),
                "progress": {
                    **session.progress,
                    "operation_attempts": _operation_history(
                        dependencies, session.session_id
                    ),
                    "investigation_failure": {
                        "type": type(exc).__name__,
                        "message": str(exc)[:500],
                    },
                },
            }
            session = _replace(session, **changes)
        finally:
            if runtime is not None:
                try:
                    runtime.close()
                finally:
                    production = getattr(runtime, "production", None)
                    if production is not None:
                        production.close()
        if (
            session.progress.get("operation_recovery_attempted")
            and not session.progress.get("operation_recovery_pending")
            and session.status not in {"blocked", "stopped"}
        ):
            progress = dict(session.progress)
            for key in (
                "operation_recovery_pending",
                "operation_recovery_attempted",
                "operation_recovery_identity",
            ):
                progress.pop(key, None)
            session = _replace(session, progress=progress)
        return persist(state, session)

    def prepare_operation_recovery(state: PersistentResearchGraphState):
        session = ResearchSession.from_json(state["session_json"])
        if session.progress.get("operation_recovery_attempted"):
            return persist(
                state,
                _replace(
                    session,
                    status="blocked",
                    termination_reason="operation_recovery_attempt_limit",
                    progress={**session.progress, "operation_recovery_pending": False},
                ),
            )
        return persist(
            state,
            _replace(
                session,
                status="in_progress",
                progress={
                    **session.progress,
                    "operation_recovery_pending": False,
                    "operation_recovery_attempted": True,
                },
            ),
        )

    def await_operation_recovery(state: PersistentResearchGraphState):
        session = ResearchSession.from_json(state["session_json"])
        identity = session.progress.get("operation_recovery_identity", {})
        response = interrupt(
            {
                "kind": "completed_operation_recovery",
                "session_id": session.session_id,
                "logical_operation_id": identity.get("logical_operation_id"),
                "attempt_id": identity.get("attempt_id"),
                "response_schema": {"decision": "recover", "attempt_id": "string"},
            }
        )
        if (
            not isinstance(response, dict)
            or response.get("decision") != "recover"
            or response.get("attempt_id") != identity.get("attempt_id")
        ):
            raise ValueError(
                "operation recovery response does not match persisted attempt"
            )
        return {"operation_recovery_confirmed": True}

    def synthesize_stage(state: PersistentResearchGraphState):
        session = ResearchSession.from_json(state["session_json"])
        if (
            _route(session) == "direct_conceptual"
            or _investigation_data(session) is None
        ):
            session = _replace(
                session,
                progress={**session.progress, "synthesis_stage": "not_applicable"},
            )
            return persist(state, session)
        configuration = _configuration(session)
        investigation_data = _investigation_data(session)
        context = build_synthesis_context(
            investigation_data, limits=configuration.synthesis_limits
        )
        remaining_calls = max(
            0,
            configuration.model_call_budget - _known_model_attempts(investigation_data),
        )
        if _has_uncertain_server_execution(investigation_data):
            diagnostic = "Synthesis was not attempted because an upstream server execution remains uncertain."
            synthesis = SynthesisRunResult(
                status="skipped_uncertain_upstream_invocation",
                error_type="UncertainServerExecution",
                error_message=diagnostic,
                actual_model_invocations=0,
                elapsed_ms=0,
                structured_output_status="not_attempted",
                structural_validation_status="not_attempted",
            )
        elif _remaining_seconds(session) <= 0 or remaining_calls < max(
            1, configuration.reserved_synthesis_calls
        ):
            synthesis = None
        else:
            synthesis = synthesize(
                investigation_data,
                dependencies.model,
                timeout_seconds=min(
                    configuration.synthesis_timeout_seconds,
                    _remaining_seconds(session),
                ),
                limits=configuration.synthesis_limits,
                context=context,
            )[1]
        session = _replace(
            session,
            synthesis=synthesis,
            grounded_response=synthesis.response if synthesis is not None else None,
            progress={
                **session.progress,
                "synthesis_context": context.model_dump(mode="json"),
                "synthesis_stage": synthesis.status
                if synthesis is not None
                else "skipped_budget",
            },
            limitations=tuple(
                dict.fromkeys(
                    (
                        *session.limitations,
                        *(
                            (synthesis.error_message,)
                            if synthesis is not None and synthesis.error_message
                            else ()
                        ),
                    )
                )
            ),
        )
        return persist(state, session)

    def verify_stage(state: PersistentResearchGraphState):
        session = ResearchSession.from_json(state["session_json"])
        if (
            _route(session) == "direct_conceptual"
            or _investigation_data(session) is None
        ):
            return persist(state, session)
        configuration = _configuration(session)
        if configuration.verification_mode == "none":
            return persist(
                state,
                _replace(
                    session,
                    progress={
                        **session.progress,
                        "verification_stage": "disabled_by_configuration",
                    },
                ),
            )
        data = _investigation_data(session)
        procedural = verify_procedural_requirements(data, session.grounded_response)
        deterministic = None
        if session.grounded_response is not None:
            context = build_synthesis_context(
                data, limits=configuration.synthesis_limits
            )
            deterministic = verify_response_deterministically(
                session.grounded_response,
                data,
                run_id=configuration.run_id,
                synthesis_context=context,
                limits=configuration.verification_limits,
            )
        semantic = None
        if (
            configuration.verification_mode == "hybrid"
            and session.grounded_response is not None
        ):
            if _synthesis_has_uncertain_server_execution(session.synthesis):
                return persist(
                    state,
                    _replace(
                        session,
                        procedural_verification=procedural,
                        deterministic_verification=deterministic,
                        progress={
                            **session.progress,
                            "verification_stage": "semantic_skipped_uncertain_synthesis",
                        },
                    ),
                )
            used_calls = _known_model_attempts(data)
            if session.synthesis is not None:
                used_calls += session.synthesis.actual_model_invocations
            remaining_calls = max(0, configuration.model_call_budget - used_calls)
            verification_slots = min(
                configuration.reserved_verification_calls, remaining_calls
            )
            decomposition_slots = (
                min(
                    configuration.decomposition_call_budget,
                    max(0, verification_slots - 1),
                )
                if configuration.decomposition_enabled
                else 0
            )
            semantic_slots = min(
                configuration.verification_model_call_budget,
                max(0, verification_slots - decomposition_slots),
            )
            selected, _selection = select_verification_findings(
                session.grounded_response,
                run_id=configuration.run_id,
                maximum=min(
                    configuration.max_findings_for_model_verification,
                    semantic_slots,
                ),
            )
            decomposition = None
            if (
                configuration.decomposition_enabled
                and decomposition_slots > 0
                and selected
                and _remaining_seconds(session) > 0
            ):
                decomposition = decompose_response(
                    session.grounded_response,
                    data,
                    VerificationDependencies(
                        decomposition_model=dependencies.model,
                        execution_kind=dependencies.verification_execution_kind,
                    ),
                    run_id=configuration.run_id,
                    synthesis_context=build_synthesis_context(
                        data, limits=configuration.synthesis_limits
                    ),
                    limits=configuration.verification_limits,
                    timeout_seconds=min(
                        configuration.verification_timeout_seconds,
                        _remaining_seconds(session),
                    ),
                    finding_ids=selected[:decomposition_slots],
                )
                if any(call.status == "timeout" for call in decomposition.invocations):
                    selected = ()
            semantic = verify_response(
                session.grounded_response,
                data,
                dependencies.model,
                run_id=configuration.run_id,
                decomposition=decomposition,
                synthesis_context=build_synthesis_context(
                    data, limits=configuration.synthesis_limits
                ),
                limits=configuration.verification_limits,
                execution_kind=dependencies.verification_execution_kind,
                timeout_seconds=max(
                    0.001,
                    min(
                        configuration.verification_timeout_seconds,
                        _remaining_seconds(session),
                    ),
                ),
                finding_ids=selected[:semantic_slots],
            )
        return persist(
            state,
            _replace(
                session,
                procedural_verification=procedural,
                deterministic_verification=deterministic,
                semantic_verification=semantic,
                progress={
                    **session.progress,
                    "verification_stage": "completed"
                    if deterministic or procedural
                    else "not_run",
                },
            ),
        )

    def render_final(state: PersistentResearchGraphState):
        session = ResearchSession.from_json(state["session_json"])
        configuration = _configuration(session)
        if _route(session) == "direct_conceptual":
            rendered = (
                "# Direct conceptual response\n\n"
                + (session.direct_response or "")
                + "\n"
            )
        elif session.grounded_response is not None:
            rendered = render_markdown(session.grounded_response)
            rendered = _render_verification_summary(
                rendered,
                session.grounded_response,
                session.deterministic_verification,
                session.semantic_verification,
                session.procedural_verification,
                configuration.verification_mode,
            )
        else:
            data = _investigation_data(session)
            if data is None:
                rendered = "# Research outcome\n\nInvestigation did not produce a resumable result.\n"
            else:
                context = build_synthesis_context(
                    data, limits=configuration.synthesis_limits
                )
                report = _fallback(context, data, configuration, session.limitations)
                rendered = render_evidence_report(report)
                session = _replace(session, evidence_report=report)
        session = _replace(
            session,
            status=(
                session.status
                if session.status in {"blocked", "stopped"}
                else "finalised"
            ),
            rendered_result=rendered,
            progress={**session.progress, "persistent_graph_finalised": True},
        )
        return persist(state, session)

    def await_investigation_continuation(state: PersistentResearchGraphState):
        session = ResearchSession.from_json(state["session_json"])
        response = interrupt(
            {
                "kind": "investigation_unit_committed",
                "session_id": session.session_id,
                "original_question": session.original_question,
                "completed_units": (
                    session.investigation_continuation.graph_state.get(
                        "round_number", 0
                    )
                    if session.investigation_continuation
                    else 0
                ),
                "decision": "continue",
                "response_schema": {"decision": "continue"},
                "resources": session.investigation_result.resources
                if session.investigation_result
                else {},
                "remaining_requirements": [
                    item.model_dump(mode="json") for item in session.remaining_work
                ],
            }
        )
        if not isinstance(response, dict) or response.get("decision") != "continue":
            raise ValueError("investigation continuation expects decision=continue")
        return {"continue_investigation": True}

    builder = StateGraph(
        PersistentResearchGraphState,
        input_schema=input_schema,
    )
    builder.add_node("interpret_question_and_route", interpret_question)
    builder.add_node("prepare_human_intervention", prepare_intervention)
    builder.add_node("await_human_intervention", await_human_intervention)
    builder.add_node("prepare_operation_recovery", prepare_operation_recovery)
    builder.add_node("await_operation_recovery", await_operation_recovery)
    builder.add_node("execute_direct_response", direct_response)
    builder.add_node("execute_investigation", investigation)
    builder.add_node(
        "await_investigation_continuation", await_investigation_continuation
    )
    builder.add_node("synthesise_and_validate_grounding", synthesize_stage)
    builder.add_node("verify_candidate", verify_stage)
    builder.add_node("render_and_finalise", render_final)
    builder.add_edge(START, "interpret_question_and_route")
    builder.add_edge("interpret_question_and_route", "prepare_human_intervention")
    builder.add_conditional_edges(
        "prepare_human_intervention",
        lambda state: (
            "finalise"
            if ResearchSession.from_json(state["session_json"]).status
            in {"blocked", "stopped"}
            else "intervene"
            if ResearchSession.from_json(state["session_json"]).pending_intervention
            else "direct"
            if _route(ResearchSession.from_json(state["session_json"]))
            == "direct_conceptual"
            else "research"
        ),
        {
            "finalise": "render_and_finalise",
            "intervene": "await_human_intervention",
            "direct": "execute_direct_response",
            "research": "execute_investigation",
        },
    )
    builder.add_edge("await_human_intervention", "prepare_human_intervention")
    builder.add_edge("execute_direct_response", "render_and_finalise")
    builder.add_conditional_edges(
        "execute_investigation",
        lambda state: (
            "recover"
            if ResearchSession.from_json(state["session_json"]).progress.get(
                "operation_recovery_pending"
            )
            else "intervention"
            if ResearchSession.from_json(
                state["session_json"]
            ).investigation_continuation
            is not None
            and ResearchSession.from_json(state["session_json"]).progress.get(
                "require_intervention_before_next_unit"
            )
            else "await"
            if ResearchSession.from_json(
                state["session_json"]
            ).investigation_continuation
            is not None
            else "synthesise"
        ),
        {
            "recover": (
                "await_operation_recovery"
                if dependencies.defer_operation_recovery
                else "prepare_operation_recovery"
            ),
            "intervention": "prepare_human_intervention",
            "await": "await_investigation_continuation",
            "synthesise": "synthesise_and_validate_grounding",
        },
    )
    builder.add_conditional_edges(
        "prepare_operation_recovery",
        lambda state: (
            "finalise"
            if ResearchSession.from_json(state["session_json"]).status == "blocked"
            else "recover"
        ),
        {"finalise": "render_and_finalise", "recover": "execute_investigation"},
    )
    builder.add_edge("await_operation_recovery", "prepare_operation_recovery")
    builder.add_edge("await_investigation_continuation", "execute_investigation")
    builder.add_edge("synthesise_and_validate_grounding", "verify_candidate")
    builder.add_edge("verify_candidate", "render_and_finalise")
    builder.add_edge("render_and_finalise", END)
    if checkpointer is False:
        selected_checkpointer = None
    else:
        selected_checkpointer = checkpointer or InMemorySaver()
    return builder.compile(checkpointer=selected_checkpointer)


def invoke_persistent_research(
    session: ResearchSession,
    dependencies: ResearchDependencies,
    *,
    checkpointer=None,
    config: dict | None = None,
) -> tuple[ResearchSession, object]:
    """Invoke the sequential stage graph and return its validated final session."""
    graph = build_persistent_research_graph(dependencies, checkpointer=checkpointer)
    graph_config = config or {"configurable": {"thread_id": session.session_id}}
    result = graph.invoke({"session_json": session.to_json()}, graph_config)
    while any(
        getattr(task, "interrupts", ()) for task in graph.get_state(graph_config).tasks
    ):
        result = graph.invoke(Command(resume={"decision": "continue"}), graph_config)
    return ResearchSession.from_json(result["session_json"]), graph


def start_persistent_research_unit(
    session: ResearchSession,
    dependencies: ResearchDependencies,
    *,
    checkpointer=None,
    config: dict | None = None,
) -> tuple[ResearchSession, object]:
    """Run through one investigation unit and suspend at its committed boundary."""
    graph = build_persistent_research_graph(dependencies, checkpointer=checkpointer)
    graph_config = config or {"configurable": {"thread_id": session.session_id}}
    result = graph.invoke({"session_json": session.to_json()}, graph_config)
    return ResearchSession.from_json(result["session_json"]), graph


def continue_persistent_research_unit(
    dependencies: ResearchDependencies,
    *,
    checkpointer,
    config: dict,
) -> tuple[ResearchSession, object]:
    """Resume the currently pending committed-unit interrupt exactly once."""
    graph = build_persistent_research_graph(dependencies, checkpointer=checkpointer)
    result = graph.invoke(Command(resume={"decision": "continue"}), config)
    return ResearchSession.from_json(result["session_json"]), graph


def resume_research_intervention(
    graph, *, config: dict, request_id: str, response: object
) -> ResearchSession:
    """Validate the currently pending decision, then resume that exact interrupt."""
    validated = validate_pending_intervention(graph, config, request_id, response)
    result = graph.invoke(Command(resume=validated), config)
    return ResearchSession.from_json(result["session_json"])


def resume_persisted_operation_recovery(
    graph, *, config: dict, attempt_id: str
) -> ResearchSession:
    """Resume only the currently persisted completed-operation recovery boundary."""
    snapshot = graph.get_state(config)
    session = ResearchSession.from_json(snapshot.values["session_json"])
    identity = session.progress.get("operation_recovery_identity", {})
    if (
        not session.progress.get("operation_recovery_pending")
        or identity.get("attempt_id") != attempt_id
    ):
        raise ValueError("operation recovery attempt identity is stale")
    if not any(
        getattr(interrupt_item, "value", {}).get("attempt_id") == attempt_id
        for task in snapshot.tasks
        for interrupt_item in getattr(task, "interrupts", ())
    ):
        raise ValueError("matching operation recovery interrupt is not pending")
    result = graph.invoke(
        Command(resume={"decision": "recover", "attempt_id": attempt_id}), config
    )
    return ResearchSession.from_json(result["session_json"])
