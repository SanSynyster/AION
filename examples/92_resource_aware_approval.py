"""Deterministic resource-aware admission and approval experiment."""

from __future__ import annotations

import argparse
import json
import operator
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictInt,
    ValidationError,
)

from aion.plan_executor import (
    ActionOutcome,
    NumericalResultOutput,
    ResearchPlanExecutor,
    StepResourceMeasurements,
)
from aion.progressive_research import _sum_known
from aion.research_plans import ExecutableResearchPlan, ExecutableStep, MeanInputs
from aion.tools import calculate_mean

RESULT_PREFIX = "RESULT:"


class ResourceEstimate(BaseModel):
    """Fixture estimate; cost is integer GBP pence, never provider pricing."""

    model_config = ConfigDict(extra="forbid", strict=True)

    operation_id: str = Field(min_length=1)
    estimated_model_calls: StrictInt | None = Field(default=None, ge=0)
    estimated_total_tokens: StrictInt | None = Field(default=None, ge=0)
    estimated_external_requests: StrictInt | None = Field(default=None, ge=0)
    estimated_duration_seconds: FiniteFloat | None = Field(default=None, ge=0)
    estimated_cost_minor_units: StrictInt | None = Field(default=None, ge=0)
    currency: Literal["GBP"] = "GBP"
    estimation_origin: str = Field(min_length=1)


class ResourceLimits(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    model_calls: StrictInt | None = Field(default=6, ge=0)
    total_tokens: StrictInt | None = Field(default=15_000, ge=0)
    external_requests: StrictInt | None = Field(default=10, ge=0)
    duration_seconds: FiniteFloat | None = Field(default=120.0, ge=0)
    cost_minor_units: StrictInt | None = Field(default=20, ge=0)


class ResourcePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    approval_model_calls: StrictInt = Field(default=2, ge=0)
    approval_total_tokens: StrictInt = Field(default=5_000, ge=0)
    approval_external_requests: StrictInt = Field(default=3, ge=0)
    approval_duration_seconds: FiniteFloat = Field(default=30.0, ge=0)
    approval_cost_minor_units: StrictInt = Field(default=5, ge=0)
    hard_limits: ResourceLimits = Field(default_factory=ResourceLimits)
    unknown_soft_estimate_requires_approval: bool = True


class ResourceApproval(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    decision: Literal["approve", "reject"]
    operation_id: str = Field(min_length=1)
    operation_fingerprint: str = Field(min_length=1)
    estimate_fingerprint: str = Field(min_length=1)
    note: str | None = None


class ActualResourceObservation(BaseModel):
    """Existing action measurements plus the experiment-only cost dimension."""

    model_config = ConfigDict(extra="forbid", strict=True)

    measurements: StepResourceMeasurements
    cost_minor_units: StrictInt | None = Field(default=None, ge=0)
    currency: Literal["GBP"] | None = None
    origin: Literal["aion_executor", "deterministic_fixture"]


class ProposedOperation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    operation_id: str = Field(min_length=1)
    kind: Literal["aion_numerical", "simulated_hosted_model"]
    estimate: ResourceEstimate
    inputs: dict[str, Any] = Field(default_factory=dict)
    fixture_result: str | None = None
    fixture_actual: dict[str, Any] | None = None


class ResourceState(TypedDict, total=False):
    question: str
    operations: list[dict[str, Any]]
    operation_index: int
    current_operation: dict[str, Any]
    estimate: dict[str, Any]
    policy: dict[str, Any]
    policy_assessment: dict[str, Any]
    approval_decision: dict[str, Any]
    approval_history: Annotated[list[dict[str, Any]], operator.add]
    execution_records: Annotated[list[dict[str, Any]], operator.add]
    actual_usage: dict[str, Any]
    current_result: dict[str, Any]
    cumulative_usage: dict[str, Any]
    remaining_budget: dict[str, Any]
    status: str
    result: str
    completed_stages: Annotated[list[str], operator.add]
    execution_count: Annotated[int, operator.add]


class Metrics(TypedDict):
    node_entries: dict[str, int]
    handler_dispatches: int
    simulated_dispatches: int
    numerical_dispatches: int


def fresh_metrics() -> Metrics:
    return {
        "node_entries": {},
        "handler_dispatches": 0,
        "simulated_dispatches": 0,
        "numerical_dispatches": 0,
    }


def enter(metrics: Metrics, node: str) -> None:
    metrics["node_entries"][node] = metrics["node_entries"].get(node, 0) + 1


def estimate_json(estimate: ResourceEstimate) -> dict[str, Any]:
    return estimate.model_dump(mode="json")


def estimate_fingerprint(estimate: dict[str, Any]) -> str:
    return json.dumps(estimate, sort_keys=True, separators=(",", ":"))


def operation_fingerprint(operation: ProposedOperation | dict[str, Any]) -> str:
    data = (
        operation.model_dump(mode="json")
        if isinstance(operation, ProposedOperation)
        else operation
    )
    reviewed = {
        key: data.get(key)
        for key in ("operation_id", "kind", "inputs", "fixture_result")
    }
    return json.dumps(reviewed, sort_keys=True, separators=(",", ":"))


def initial_cumulative() -> dict[str, int | float | None]:
    return {
        "model_calls": 0,
        "total_tokens": 0,
        "external_requests": 0,
        "duration_seconds": 0.0,
        "cost_minor_units": 0,
    }


def remaining_budget(
    cumulative: dict[str, int | float | None], policy: ResourcePolicy
) -> dict[str, int | float | None]:
    limits = policy.hard_limits
    return {
        "model_calls": None
        if cumulative["model_calls"] is None or limits.model_calls is None
        else limits.model_calls - cumulative["model_calls"],
        "total_tokens": None
        if cumulative["total_tokens"] is None or limits.total_tokens is None
        else limits.total_tokens - cumulative["total_tokens"],
        "external_requests": None
        if cumulative["external_requests"] is None or limits.external_requests is None
        else limits.external_requests - cumulative["external_requests"],
        "duration_seconds": None
        if cumulative["duration_seconds"] is None or limits.duration_seconds is None
        else limits.duration_seconds - cumulative["duration_seconds"],
        "cost_minor_units": None
        if cumulative["cost_minor_units"] is None or limits.cost_minor_units is None
        else limits.cost_minor_units - cumulative["cost_minor_units"],
    }


def assess_resource_policy(
    estimate: ResourceEstimate,
    cumulative: dict[str, int | float | None],
    policy: ResourcePolicy,
) -> dict[str, Any]:
    est = {
        "model_calls": estimate.estimated_model_calls,
        "total_tokens": estimate.estimated_total_tokens,
        "external_requests": estimate.estimated_external_requests,
        "duration_seconds": estimate.estimated_duration_seconds,
        "cost_minor_units": estimate.estimated_cost_minor_units,
    }
    soft = {
        "model_calls": policy.approval_model_calls,
        "total_tokens": policy.approval_total_tokens,
        "external_requests": policy.approval_external_requests,
        "duration_seconds": policy.approval_duration_seconds,
        "cost_minor_units": policy.approval_cost_minor_units,
    }
    limits = policy.hard_limits.model_dump(mode="python")
    reasons: list[str] = []
    unknown_hard: list[str] = []
    exceeded: list[str] = []
    for field, value in est.items():
        limit = limits[field]
        if limit is None:
            continue
        if value is None or cumulative[field] is None:
            unknown_hard.append(field)
            continue
        if cumulative[field] + value > limit:
            exceeded.append(field)
    if exceeded:
        decision = "hard_budget_blocked"
    elif unknown_hard:
        decision = "resource_estimate_required"
        reasons.extend(
            f"unknown estimate or actual usage for hard-constrained {field}"
            for field in unknown_hard
        )
    else:
        for field, value in est.items():
            threshold = soft[field]
            if value is None:
                if (
                    threshold is not None
                    and policy.unknown_soft_estimate_requires_approval
                ):
                    reasons.append(f"unknown soft-threshold estimate: {field}")
            elif threshold is not None and value > threshold:
                reasons.append(
                    f"estimated {field} exceeds approval threshold {threshold}"
                )
        decision = "approval_required" if reasons else "autonomous"
    return {
        "decision": decision,
        "approval_reasons": reasons,
        "hard_exceeded": exceeded,
        "unknown_hard": unknown_hard,
        "remaining_budget": remaining_budget(cumulative, policy),
        "estimate": est,
    }


def aggregate_actual(
    current: dict[str, int | float | None], observation: ActualResourceObservation
) -> dict[str, int | float | None]:
    measurements = observation.measurements
    increments: dict[str, int | float | None] = {
        "model_calls": measurements.model_invocations,
        "total_tokens": None
        if measurements.input_tokens is None or measurements.output_tokens is None
        else measurements.input_tokens + measurements.output_tokens,
        "external_requests": measurements.http_requests,
        "duration_seconds": None
        if measurements.elapsed_ms is None
        else measurements.elapsed_ms / 1000,
        "cost_minor_units": observation.cost_minor_units,
    }
    return {key: _sum_known(current[key], value) for key, value in increments.items()}


def actual_overrun(
    estimate: ResourceEstimate, observation: ActualResourceObservation
) -> dict[str, Any]:
    measurements = observation.measurements
    actual = {
        "model_calls": measurements.model_invocations,
        "total_tokens": None
        if measurements.input_tokens is None or measurements.output_tokens is None
        else measurements.input_tokens + measurements.output_tokens,
        "external_requests": measurements.http_requests,
        "duration_seconds": None
        if measurements.elapsed_ms is None
        else measurements.elapsed_ms / 1000,
        "cost_minor_units": observation.cost_minor_units,
    }
    estimates = {
        "model_calls": estimate.estimated_model_calls,
        "total_tokens": estimate.estimated_total_tokens,
        "external_requests": estimate.estimated_external_requests,
        "duration_seconds": estimate.estimated_duration_seconds,
        "cost_minor_units": estimate.estimated_cost_minor_units,
    }
    return {
        key: None
        if actual[key] is None or estimates[key] is None
        else actual[key] - estimates[key]
        for key in actual
    }


def simulated_operation(
    operation_id: str,
    *,
    tokens: int | None,
    actual_tokens: int | None,
    cost: int | None = 1,
    actual_cost: int | None = 1,
    model_calls: int | None = 1,
    actual_model_calls: int | None = 1,
    requests: int | None = 1,
    actual_requests: int | None = 1,
    duration: float | None = 10.0,
    actual_duration: float | None = 10.0,
) -> dict[str, Any]:
    estimate = ResourceEstimate(
        operation_id=operation_id,
        estimated_model_calls=model_calls,
        estimated_total_tokens=tokens,
        estimated_external_requests=requests,
        estimated_duration_seconds=duration,
        estimated_cost_minor_units=cost,
        estimation_origin="deterministic educational estimate fixture",
    )
    return ProposedOperation(
        operation_id=operation_id,
        kind="simulated_hosted_model",
        estimate=estimate,
        fixture_result=f"Synthetic result for {operation_id}.",
        fixture_actual={
            "model_calls": actual_model_calls,
            "total_tokens": actual_tokens,
            "external_requests": actual_requests,
            "duration_seconds": actual_duration,
            "cost_minor_units": actual_cost,
            "origin": "deterministic_fixture",
        },
    ).model_dump(mode="json")


def numerical_operation() -> dict[str, Any]:
    estimate = ResourceEstimate(
        operation_id="local-mean-001",
        estimated_model_calls=0,
        estimated_total_tokens=0,
        estimated_external_requests=0,
        estimated_duration_seconds=0.01,
        estimated_cost_minor_units=0,
        estimation_origin="local deterministic numerical fixture",
    )
    return ProposedOperation(
        operation_id="local-mean-001",
        kind="aion_numerical",
        estimate=estimate,
        inputs={"values": [12.0, 18.0, 24.0, 30.0]},
    ).model_dump(mode="json")


def policy_fixture(*, hard_cost: int | None = 20) -> ResourcePolicy:
    return ResourcePolicy(hard_limits=ResourceLimits(cost_minor_units=hard_cost))


def build_graph(checkpointer: Any, metrics: Metrics):
    def prepare(state: ResourceState):
        enter(metrics, "prepare_operation")
        index = state.get("operation_index", 0)
        if index >= len(state["operations"]):
            return {"status": "completed"}
        current = state["operations"][index]
        return {
            "current_operation": current,
            "completed_stages": [f"prepare:{current['operation_id']}"],
            "execution_count": 1,
        }

    def estimate_node(state: ResourceState):
        enter(metrics, "estimate_resources")
        op = ProposedOperation.model_validate_json(
            json.dumps(state["current_operation"])
        )
        estimate = op.estimate
        if estimate.operation_id != op.operation_id:
            raise ValueError("estimate operation identity mismatch")
        return {
            "estimate": estimate_json(estimate),
            "completed_stages": [f"estimate:{op.operation_id}"],
            "execution_count": 1,
        }

    def assess_node(state: ResourceState):
        enter(metrics, "assess_resource_policy")
        policy = ResourcePolicy.model_validate_json(json.dumps(state["policy"]))
        estimate = ResourceEstimate.model_validate_json(json.dumps(state["estimate"]))
        assessment = assess_resource_policy(estimate, state["cumulative_usage"], policy)
        return {
            "policy_assessment": assessment,
            "remaining_budget": assessment["remaining_budget"],
            "completed_stages": [f"assess:{estimate.operation_id}"],
            "execution_count": 1,
        }

    def request_approval(state: ResourceState):
        enter(metrics, "request_resource_approval")
        operation = ProposedOperation.model_validate_json(
            json.dumps(state["current_operation"])
        )
        estimate = ResourceEstimate.model_validate_json(json.dumps(state["estimate"]))
        fp = estimate_fingerprint(state["estimate"])
        response = interrupt(
            {
                "kind": "resource_approval",
                "operation": operation.model_dump(mode="json"),
                "resource_estimate": state["estimate"],
                "policy_assessment": state["policy_assessment"],
                "thresholds": ResourcePolicy.model_validate_json(
                    json.dumps(state["policy"])
                ).model_dump(mode="json"),
                "remaining_budget": state["remaining_budget"],
                "currency": estimate.currency,
                "fixture_notice": "Simulated operation/resource values are educational fixtures only.",
            },
            response_schema=ResourceApproval.model_json_schema(),
        )
        decision = ResourceApproval.model_validate(response)
        if (
            decision.operation_id != operation.operation_id
            or decision.operation_fingerprint != operation_fingerprint(operation)
            or decision.estimate_fingerprint != fp
        ):
            raise ValueError(
                "approval does not match the current operation and estimate"
            )
        record = decision.model_dump(mode="json") | {"estimate_fingerprint": fp}
        return {
            "approval_decision": record,
            "approval_history": [record],
            "completed_stages": [f"approval:{operation.operation_id}"],
            "execution_count": 1,
        }

    def execute_node(state: ResourceState):
        enter(metrics, "execute_operation")
        operation = ProposedOperation.model_validate_json(
            json.dumps(state["current_operation"])
        )
        estimate = ResourceEstimate.model_validate_json(json.dumps(state["estimate"]))
        if state["policy_assessment"]["decision"] == "approval_required":
            approval = state.get("approval_decision")
            if not approval_matches(approval, operation, estimate):
                return {"status": "approval_mismatch", "execution_count": 1}
        metrics["handler_dispatches"] += 1
        if operation.kind == "aion_numerical":
            metrics["numerical_dispatches"] += 1
            plan = ExecutableResearchPlan(
                plan_id=f"{operation.operation_id}-plan",
                objective="Calculate the arithmetic mean using the existing AION numerical action.",
                steps=(
                    ExecutableStep(
                        step_id="mean",
                        action="calculate_mean",
                        description="Calculate the arithmetic mean of the supplied values.",
                        inputs=MeanInputs(values=tuple(operation.inputs["values"])),
                        expected_output_type="numerical_result",
                    ),
                ),
            )

            def mean_handler(step, inputs, context):
                result = calculate_mean.invoke({"values": list(inputs.values)})
                return ActionOutcome(
                    output=NumericalResultOutput(
                        output_type="numerical_result", value=result
                    ),
                    resources=StepResourceMeasurements(
                        model_invocations=0,
                        tool_requests=1,
                        http_requests=0,
                        input_tokens=0,
                        output_tokens=0,
                    ),
                )

            execution = ResearchPlanExecutor({"calculate_mean": mean_handler}).invoke(
                plan, run_id=operation.operation_id
            )
            result_value = execution.output_summaries[0].numerical_value
            usage = ActualResourceObservation(
                measurements=StepResourceMeasurements(
                    model_invocations=execution.resources.model_invocations,
                    tool_requests=execution.resources.tool_requests,
                    http_requests=execution.resources.http_requests,
                    input_tokens=execution.resources.input_tokens,
                    output_tokens=execution.resources.output_tokens,
                    elapsed_ms=execution.resources.action_elapsed_ms,
                ),
                cost_minor_units=0,
                currency="GBP",
                origin="aion_executor",
            )
            record = {
                "operation_id": operation.operation_id,
                "status": execution.status,
                "result": result_value,
                "actual_usage": usage.model_dump(mode="json"),
                "execution_result": execution.model_dump(mode="json"),
                "measurement_origin": "aion_executor",
            }
        else:
            metrics["simulated_dispatches"] += 1
            fixture = operation.fixture_actual or {}
            usage = ActualResourceObservation(
                measurements=StepResourceMeasurements(
                    model_invocations=fixture.get("model_calls"),
                    tool_requests=0,
                    http_requests=fixture.get("external_requests"),
                    input_tokens=fixture.get("total_tokens"),
                    output_tokens=0
                    if fixture.get("total_tokens") is not None
                    else None,
                    elapsed_ms=None
                    if fixture.get("duration_seconds") is None
                    else fixture["duration_seconds"] * 1000,
                ),
                cost_minor_units=fixture.get("cost_minor_units"),
                currency="GBP" if fixture.get("cost_minor_units") is not None else None,
                origin="deterministic_fixture",
            )
            record = {
                "operation_id": operation.operation_id,
                "status": "completed",
                "result": operation.fixture_result,
                "actual_usage": usage.model_dump(mode="json"),
                "measurement_origin": "deterministic_fixture",
                "simulated": True,
            }
        return {
            "actual_usage": usage.model_dump(mode="json"),
            "current_result": record,
            "completed_stages": [f"execute:{operation.operation_id}"],
            "execution_count": 1,
        }

    def record_node(state: ResourceState):
        enter(metrics, "record_actual_usage")
        usage = ActualResourceObservation.model_validate_json(
            json.dumps(state["actual_usage"])
        )
        estimate = ResourceEstimate.model_validate_json(json.dumps(state["estimate"]))
        cumulative = aggregate_actual(state["cumulative_usage"], usage)
        record = state["current_result"] | {
            "estimate": state["estimate"],
            "over_or_under_estimate": actual_overrun(estimate, usage),
            "cumulative_actual_after": cumulative,
        }
        policy = ResourcePolicy.model_validate_json(json.dumps(state["policy"]))
        remaining = remaining_budget(cumulative, policy)
        next_index = state.get("operation_index", 0) + 1
        return {
            "execution_records": [record],
            "cumulative_usage": cumulative,
            "remaining_budget": remaining,
            "operation_index": next_index,
            "completed_stages": [f"record:{record['operation_id']}"],
            "execution_count": 1,
        }

    def finalise_rejected(state: ResourceState):
        enter(metrics, "finalise_rejected_operation")
        return {
            "status": "operation_rejected",
            "result": "Operation was rejected before dispatch.",
            "completed_stages": ["operation_rejected"],
            "execution_count": 1,
        }

    def finalise_hard_block(state: ResourceState):
        enter(metrics, "finalise_budget_blocked")
        status = (
            "partial_budget_exhausted"
            if state.get("execution_records")
            else "hard_budget_blocked"
        )
        return {
            "status": status,
            "result": "Operation blocked by the cumulative hard resource budget.",
            "completed_stages": ["hard_budget_blocked"],
            "execution_count": 1,
        }

    def finalise_estimate_required(state: ResourceState):
        enter(metrics, "finalise_estimate_unavailable")
        return {
            "status": "resource_estimate_required",
            "result": "A hard-constrained resource estimate or cumulative actual usage is unknown; admission cannot be assessed.",
            "completed_stages": ["resource_estimate_required"],
            "execution_count": 1,
        }

    def finalise(state: ResourceState):
        enter(metrics, "finalise_execution")
        return {
            "status": "completed",
            "result": "All admitted operations completed.",
            "completed_stages": ["finalise_execution"],
            "execution_count": 1,
        }

    def route_policy(state: ResourceState):
        decision = state["policy_assessment"]["decision"]
        if decision == "autonomous":
            return "execute_operation"
        if decision == "approval_required":
            return "request_resource_approval"
        if decision == "hard_budget_blocked":
            return "finalise_budget_blocked"
        return "finalise_estimate_unavailable"

    def route_approval(state: ResourceState):
        if state.get("approval_decision", {}).get("decision") == "approve":
            return "execute_operation"
        return "finalise_rejected_operation"

    def after_record(state: ResourceState):
        return (
            "prepare_operation"
            if state["operation_index"] < len(state["operations"])
            else "finalise_execution"
        )

    graph = StateGraph(ResourceState)
    for name, node in (
        ("prepare_operation", prepare),
        ("estimate_resources", estimate_node),
        ("assess_resource_policy", assess_node),
        ("request_resource_approval", request_approval),
        ("execute_operation", execute_node),
        ("record_actual_usage", record_node),
        ("finalise_rejected_operation", finalise_rejected),
        ("finalise_budget_blocked", finalise_hard_block),
        ("finalise_estimate_unavailable", finalise_estimate_required),
        ("finalise_execution", finalise),
    ):
        graph.add_node(name, node)
    graph.add_edge(START, "prepare_operation")
    graph.add_edge("prepare_operation", "estimate_resources")
    graph.add_edge("estimate_resources", "assess_resource_policy")
    graph.add_conditional_edges("assess_resource_policy", route_policy)
    graph.add_conditional_edges("request_resource_approval", route_approval)
    graph.add_edge("execute_operation", "record_actual_usage")
    graph.add_conditional_edges("record_actual_usage", after_record)
    for terminal in (
        "finalise_rejected_operation",
        "finalise_budget_blocked",
        "finalise_estimate_unavailable",
        "finalise_execution",
    ):
        graph.add_edge(terminal, END)
    return graph.compile(checkpointer=checkpointer)


def approval_matches(
    decision: dict[str, Any] | None,
    operation: ProposedOperation,
    estimate: ResourceEstimate,
) -> bool:
    if not decision:
        return False
    try:
        parsed = ResourceApproval.model_validate(decision)
    except ValidationError:
        return False
    return (
        parsed.decision == "approve"
        and parsed.operation_id == operation.operation_id
        and parsed.operation_fingerprint == operation_fingerprint(operation)
        and parsed.estimate_fingerprint == estimate_fingerprint(estimate_json(estimate))
    )


def resume_approval(
    graph: Any, config: dict[str, Any], response: dict[str, Any]
) -> bool:
    snapshot = graph.get_state(config)
    pending = [item for task in snapshot.tasks for item in task.interrupts]
    if len(pending) != 1 or pending[0].value.get("kind") != "resource_approval":
        return False
    operation = pending[0].value["operation"]
    estimate = pending[0].value["resource_estimate"]
    try:
        decision = ResourceApproval.model_validate(response)
    except ValidationError:
        return False
    if (
        decision.operation_id != operation["operation_id"]
        or decision.operation_fingerprint != operation_fingerprint(operation)
        or decision.estimate_fingerprint != estimate_fingerprint(estimate)
    ):
        return False
    graph.invoke(
        Command(resume={pending[0].id: decision.model_dump(mode="json")}), config
    )
    return True


def initial_state(
    operations: list[dict[str, Any]],
    *,
    policy: ResourcePolicy | None = None,
    question: str = "Evaluate the proposed operation sequence under the educational resource policy.",
) -> ResourceState:
    chosen_policy = policy or ResourcePolicy()
    return {
        "question": question,
        "operations": operations,
        "operation_index": 0,
        "policy": chosen_policy.model_dump(mode="json"),
        "cumulative_usage": initial_cumulative(),
        "remaining_budget": remaining_budget(initial_cumulative(), chosen_policy),
        "approval_history": [],
        "execution_records": [],
        "completed_stages": [],
        "execution_count": 0,
    }


def run_sequence(
    operations: list[dict[str, Any]],
    approvals: list[str] | None = None,
    *,
    policy: ResourcePolicy | None = None,
    thread_id: str = "resource-run",
) -> dict[str, Any]:
    metrics = fresh_metrics()
    graph = build_graph(InMemorySaver(), metrics)
    config = {"configurable": {"thread_id": thread_id}}
    graph.invoke(initial_state(operations, policy=policy), config)
    approval_iter = iter(approvals or [])
    observed_approvals = []
    while graph.get_state(config).next:
        snapshot = graph.get_state(config)
        pending = [item for task in snapshot.tasks for item in task.interrupts]
        if not pending:
            break
        observed_approvals.append(
            {
                "id": pending[0].id,
                "value": pending[0].value,
                "response_schema": pending[0].response_schema,
            }
        )
        try:
            decision = next(approval_iter)
        except StopIteration:
            break
        operation_id = snapshot.values["current_operation"]["operation_id"]
        estimate = snapshot.values["estimate"]
        response = {
            "decision": decision,
            "operation_id": operation_id,
            "operation_fingerprint": operation_fingerprint(
                snapshot.values["current_operation"]
            ),
            "estimate_fingerprint": estimate_fingerprint(estimate),
            "note": "educational resource approval fixture",
        }
        resume_approval(graph, config, response)
    latest = graph.get_state(config)
    return {
        "snapshot": latest,
        "metrics": metrics,
        "observed_approvals": observed_approvals,
        "graph": graph,
        "config": config,
    }


def expensive_operation(operation_id: str = "hosted-fixture-001") -> dict[str, Any]:
    return simulated_operation(
        operation_id,
        tokens=7_000,
        actual_tokens=7_600,
        cost=7,
        actual_cost=8,
        duration=20,
        actual_duration=21,
    )


def durable_worker(role: str, database: str) -> dict[str, Any]:
    metrics = fresh_metrics()
    with SqliteSaver.from_conn_string(database) as saver:
        graph = build_graph(saver, metrics)
        config = {"configurable": {"thread_id": "resource-approval-durable"}}
        if role == "A":
            graph.invoke(initial_state([expensive_operation()]), config)
            saved = graph.get_state(config)
            return {
                "role": role,
                "pid": os.getpid(),
                "returncode": 0,
                "snapshot": snapshot_view(saved),
                "metrics": metrics,
            }
        restored = graph.get_state(config)
        accepted = resume_approval(
            graph,
            config,
            {
                "decision": "approve",
                "operation_id": restored.values["current_operation"]["operation_id"],
                "operation_fingerprint": operation_fingerprint(
                    restored.values["current_operation"]
                ),
                "estimate_fingerprint": estimate_fingerprint(
                    restored.values["estimate"]
                ),
                "note": "approved after restoration",
            },
        )
        final = graph.get_state(config)
        return {
            "role": role,
            "pid": os.getpid(),
            "returncode": 0,
            "restored": snapshot_view(restored),
            "accepted": accepted,
            "final": snapshot_view(final),
            "metrics": metrics,
        }


def snapshot_view(snapshot: Any) -> dict[str, Any]:
    return {
        "values": snapshot.values,
        "checkpoint_id": snapshot.config["configurable"].get("checkpoint_id"),
        "next": snapshot.next,
        "interrupts": [
            {
                "id": item.id,
                "value": item.value,
                "response_schema": item.response_schema,
            }
            for task in snapshot.tasks
            for item in task.interrupts
        ],
    }


def run_durable() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="aion-81c-") as directory:
        database = str(Path(directory) / "resource-approval.sqlite")
        workers = []
        for role in ("A", "B"):
            process = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    role,
                    "--database",
                    database,
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if process.returncode != 0:
                raise RuntimeError(
                    f"Worker {role} exited {process.returncode}: {process.stderr}"
                )
            lines = [
                line
                for line in process.stdout.splitlines()
                if line.startswith(RESULT_PREFIX)
            ]
            if len(lines) != 1:
                raise RuntimeError(
                    f"Worker {role} returned malformed result: {process.stdout}\n{process.stderr}"
                )
            workers.append(json.loads(lines[0][len(RESULT_PREFIX) :]))
        first, second = workers
        report = {
            "workers": workers,
            "checkpoint_preserved": first["snapshot"]["checkpoint_id"]
            == second["restored"]["checkpoint_id"],
            "interrupt_preserved": first["snapshot"]["interrupts"]
            == second["restored"]["interrupts"],
            "state_preserved": first["snapshot"]["values"]
            == second["restored"]["values"],
        }
    report["database_removed"] = not Path(directory).exists()
    return report


def summary(run: dict[str, Any]) -> dict[str, Any]:
    state = run["snapshot"].values
    return {
        "status": state.get("status"),
        "policy_decision": state.get("policy_assessment", {}).get("decision"),
        "operation_id": state.get("current_operation", {}).get("operation_id"),
        "estimate": state.get("estimate"),
        "approval_requests": len(run["observed_approvals"]),
        "execution_records": state.get("execution_records", []),
        "approval_history": state.get("approval_history", []),
        "cumulative_usage": state.get("cumulative_usage"),
        "remaining_budget": state.get("remaining_budget"),
        "result": state.get("result"),
        "metrics": run["metrics"],
        "pending_nodes": run["snapshot"].next,
    }


def run_experiment() -> dict[str, Any]:
    autonomous = run_sequence([numerical_operation()], thread_id="resource-numerical")
    approved = run_sequence(
        [expensive_operation()], ["approve"], thread_id="resource-expensive-approve"
    )
    rejected = run_sequence(
        [expensive_operation("hosted-rejected")],
        ["reject"],
        thread_id="resource-expensive-reject",
    )
    hard = run_sequence(
        [simulated_operation("hard-token-block", tokens=18_000, actual_tokens=18_000)],
        thread_id="resource-hard-block",
    )

    soft_policy = ResourcePolicy()
    threshold_cases = {}
    for name, current, estimate in (
        ("below_soft", 0, 4_999),
        ("at_soft", 0, 5_000),
        ("above_soft", 0, 5_001),
        ("exact_remaining_hard", 12_000, 3_000),
        ("above_remaining_hard", 12_000, 3_001),
    ):
        cumulative = initial_cumulative()
        cumulative["total_tokens"] = current
        op = ResourceEstimate(
            operation_id=name,
            estimated_model_calls=0,
            estimated_total_tokens=estimate,
            estimated_external_requests=0,
            estimated_duration_seconds=0.0,
            estimated_cost_minor_units=0,
            estimation_origin="boundary fixture",
        )
        threshold_cases[name] = assess_resource_policy(op, cumulative, soft_policy)

    unknown_hard = run_sequence(
        [simulated_operation("unknown-hard-tokens", tokens=None, actual_tokens=500)],
        thread_id="resource-unknown-hard",
    )
    soft_only_policy = ResourcePolicy(hard_limits=ResourceLimits(cost_minor_units=None))
    unknown_soft_op = simulated_operation(
        "unknown-soft-cost", tokens=100, actual_tokens=100, cost=None, actual_cost=6
    )
    unknown_soft = run_sequence(
        [unknown_soft_op],
        ["approve"],
        policy=soft_only_policy,
        thread_id="resource-unknown-soft",
    )

    cumulative_ops = [
        simulated_operation(
            "sequence-1",
            tokens=4_000,
            actual_tokens=4_500,
            cost=4,
            actual_cost=4,
            duration=10,
            actual_duration=12,
        ),
        simulated_operation(
            "sequence-2",
            tokens=7_000,
            actual_tokens=7_500,
            cost=7,
            actual_cost=8,
            duration=20,
            actual_duration=18,
        ),
        simulated_operation(
            "sequence-3",
            tokens=4_000,
            actual_tokens=4_000,
            cost=1,
            actual_cost=1,
            duration=5,
            actual_duration=5,
        ),
    ]
    cumulative = run_sequence(
        cumulative_ops, ["approve"], thread_id="resource-cumulative"
    )

    overrun = run_sequence(
        [
            simulated_operation(
                "overrun-op", tokens=7_000, actual_tokens=16_000, cost=7, actual_cost=9
            ),
            simulated_operation(
                "after-overrun", tokens=100, actual_tokens=100, cost=1, actual_cost=1
            ),
        ],
        ["approve"],
        thread_id="resource-overrun",
    )

    unknown_actual = run_sequence(
        [
            simulated_operation("unknown-actual", tokens=100, actual_tokens=None),
            simulated_operation("after-unknown-actual", tokens=100, actual_tokens=100),
        ],
        ["approve"],
        thread_id="resource-unknown-actual",
    )

    consistency_run = run_sequence(
        [expensive_operation("identity-control")], thread_id="resource-identity"
    )
    pending = consistency_run["snapshot"]
    op = ProposedOperation.model_validate_json(
        json.dumps(pending.values["current_operation"])
    )
    est = ResourceEstimate.model_validate_json(json.dumps(pending.values["estimate"]))
    changed = est.model_copy(update={"estimated_total_tokens": 8_000})
    changed_decision = ResourceApproval(
        decision="approve",
        operation_id=op.operation_id,
        operation_fingerprint=operation_fingerprint(op),
        estimate_fingerprint=estimate_fingerprint(estimate_json(est)),
    )
    mismatch_detected = not approval_matches(
        changed_decision.model_dump(mode="json"), op, changed
    )
    changed_operation = op.model_copy(update={"inputs": {"values": [99.0]}})
    operation_mismatch_detected = not approval_matches(
        changed_decision.model_dump(mode="json"), changed_operation, est
    )
    wrong_response = {
        "decision": "approve",
        "operation_id": "different-operation",
        "operation_fingerprint": operation_fingerprint(op),
        "estimate_fingerprint": estimate_fingerprint(estimate_json(est)),
    }
    latest_before = pending.config["configurable"].get("checkpoint_id")
    wrong_identity_rejected = not resume_approval(
        consistency_run["graph"], consistency_run["config"], wrong_response
    )
    unchanged_after_wrong_identity = (
        consistency_run["graph"]
        .get_state(consistency_run["config"])
        .config["configurable"]
        .get("checkpoint_id")
        == latest_before
    )

    unknown_aggregation = {
        "current_known_zero_plus_unknown_actual": _sum_known(0, None),
        "unknown_plus_known_afterward": _sum_known(_sum_known(0, None), 10),
    }

    return {
        "scenarios": {
            "autonomous_numerical": summary(autonomous),
            "expensive_approved": summary(approved),
            "expensive_rejected": summary(rejected),
            "hard_budget_exceeded": summary(hard),
            "unknown_hard_estimate": summary(unknown_hard),
            "unknown_soft_estimate_approved": summary(unknown_soft),
            "cumulative_budget": summary(cumulative),
            "actual_overrun": summary(overrun),
            "unknown_actual_usage": summary(unknown_actual),
        },
        "threshold_cases": threshold_cases,
        "approval_consistency": {
            "changed_estimate_rejected": mismatch_detected,
            "changed_operation_rejected": operation_mismatch_detected,
            "wrong_operation_identity_rejected_before_invoke": wrong_identity_rejected,
            "checkpoint_unchanged": unchanged_after_wrong_identity,
        },
        "unknown_aggregation": unknown_aggregation,
        "durable": run_durable(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("A", "B"))
    parser.add_argument("--database")
    args = parser.parse_args()
    if args.worker:
        print(
            RESULT_PREFIX
            + json.dumps(durable_worker(args.worker, args.database), default=str)
        )
        return
    result = run_experiment()
    print("=== Resource-aware operation approval experiment ===")
    compact = {
        "scenarios": {
            name: {
                "status": value["status"],
                "policy_decision": value["policy_decision"],
                "approval_requests": value["approval_requests"],
                "execution_records": [
                    {
                        "operation_id": record["operation_id"],
                        "result": record["result"],
                        "estimate": record["estimate"],
                        "actual_usage": record["actual_usage"],
                        "deviation": record["over_or_under_estimate"],
                    }
                    for record in value["execution_records"]
                ],
                "node_entries": value["metrics"]["node_entries"],
                "handler_dispatches": value["metrics"]["handler_dispatches"],
                "cumulative_usage": value["cumulative_usage"],
                "remaining_budget": value["remaining_budget"],
            }
            for name, value in result["scenarios"].items()
        },
        "threshold_cases": result["threshold_cases"],
        "approval_consistency": result["approval_consistency"],
        "unknown_aggregation": result["unknown_aggregation"],
        "durable": result["durable"],
    }
    print(json.dumps(compact, indent=2, default=str))


if __name__ == "__main__":
    main()
