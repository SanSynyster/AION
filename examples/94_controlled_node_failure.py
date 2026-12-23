"""Controlled LangGraph node-failure observations using AION numerical tools."""

from __future__ import annotations

import json
import operator
from dataclasses import dataclass
from importlib.metadata import version
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from aion.plan_executor import StepExecutionResult
from aion.research_plans import (
    ExecutableResearchPlan,
    ExecutableStep,
    MeanInputs,
    OutputReference,
    PercentageChangeInputs,
    StepResourceMeasurements,
)
from aion.tools import calculate_mean, calculate_percentage_change

QUESTION = (
    "Calculate the mean of 70%, 80% and 90%, then calculate the relative "
    "percentage improvement from that mean to 92%."
)


class InvestigationState(TypedDict, total=False):
    question: str
    numerical_inputs: dict[str, Any]
    plan: dict[str, Any]
    mean_result: float
    percentage_change_result: float
    execution_records: Annotated[list[dict[str, Any]], operator.add]
    completed_stages: Annotated[list[str], operator.add]
    status: str
    execution_count: Annotated[int, operator.add]


@dataclass
class Fault:
    stage: str
    point: str
    remaining: int = 1


class InjectedNodeFailure(RuntimeError):
    """A deliberate, deterministic exception used only by this experiment."""


def initial_state() -> InvestigationState:
    return {
        "question": QUESTION,
        "numerical_inputs": {"values": [70.0, 80.0, 90.0], "new_value": 92.0},
        "execution_records": [],
        "completed_stages": [],
        "execution_count": 0,
    }


def executable_plan() -> ExecutableResearchPlan:
    return ExecutableResearchPlan(
        plan_id="failure-study-plan-v1",
        objective="Calculate a mean and its relative percentage improvement to 92%.",
        steps=(
            ExecutableStep(
                step_id="mean",
                action="calculate_mean",
                description="Calculate the mean of 70%, 80% and 90%.",
                inputs=MeanInputs(values=(70.0, 80.0, 90.0)),
                expected_output_type="numerical_result",
            ),
            ExecutableStep(
                step_id="percentage_change",
                action="calculate_percentage_change",
                description="Calculate percentage change from the actual mean to 92%.",
                inputs=PercentageChangeInputs(
                    old_value=OutputReference(
                        step_id="mean",
                        output_type="numerical_result",
                        selection="first_result",
                    ),
                    new_value=92.0,
                ),
                expected_output_type="numerical_result",
                dependencies=("mean",),
            ),
        ),
        limitations=("Deterministic local arithmetic; no retrieval or inference.",),
    )


def metrics() -> dict[str, Any]:
    return {
        "node_entries": {
            "prepare": 0,
            "mean": 0,
            "percentage_change": 0,
            "finalise": 0,
        },
        "node_returns": {
            "prepare": 0,
            "mean": 0,
            "percentage_change": 0,
            "finalise": 0,
        },
        "operation_attempts": {"mean": 0, "percentage_change": 0},
        "operation_completions": {"mean": 0, "percentage_change": 0},
        "events": [],
        "injected_exceptions": [],
        "recovery_decisions": [],
        "reused_results": {"mean": 0, "percentage_change": 0},
        "reuse_observations": [],
        "blocked_recoveries": [],
    }


def build_graph(
    checkpointer: Any,
    observed: dict[str, Any],
    fault: Fault | None,
    operation_tracker: Any | None = None,
    investigation_id: str = "failure-study",
):
    graph = StateGraph(InvestigationState)

    def entry(node: str) -> None:
        observed["node_entries"][node] += 1
        observed["events"].append(f"enter:{node}")

    def returned(node: str) -> None:
        observed["node_returns"][node] += 1
        observed["events"].append(f"return:{node}")

    def maybe_fail(stage: str, point: str) -> None:
        if fault and fault.remaining and fault.stage == stage and fault.point == point:
            fault.remaining -= 1
            observed["injected_exceptions"].append(f"{stage}:{point}")
            observed["events"].append(f"raise:{stage}:{point}")
            raise InjectedNodeFailure(f"controlled failure at {stage}:{point}")

    def recovery_update(
        node: str,
        state: InvestigationState,
        planned_inputs: dict[str, Any],
        resolved_inputs: dict[str, Any],
        dependency_references: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        if operation_tracker is None or not hasattr(
            operation_tracker, "recovery_decision"
        ):
            return None
        action = "calculate_mean" if node == "mean" else "calculate_percentage_change"
        decision = operation_tracker.recovery_decision(
            investigation_id,
            node,
            action,
            planned_inputs,
            resolved_inputs,
            dependency_references,
            "v1",
        )
        observed["recovery_decisions"].append(
            {"step_id": node, "decision": decision["decision"]}
        )
        if decision["decision"] == "dispatch_new_operation":
            return None
        if decision["decision"] != "reuse_completed_result":
            observed["blocked_recoveries"].append(node)
            return {
                "status": decision["decision"],
                "completed_stages": ["recovery_blocked"],
                "execution_count": 1,
            }

        record = decision["record"]["execution_record"]
        value = decision["record"]["result"]["value"]
        records = list(state.get("execution_records", []))
        new_records = []
        if not any(
            item.get("step_id") == node and item.get("status") == "completed"
            for item in records
        ):
            new_records.append(record.model_dump(mode="json"))
        observed["reused_results"][node] += 1
        observed["reuse_observations"].append(
            {"step_id": node, "attempt_id": decision["attempt_id"]}
        )
        result_key = "mean_result" if node == "mean" else "percentage_change_result"
        return {
            result_key: value,
            "execution_records": new_records,
            "completed_stages": [f"execute_{node}"],
            "execution_count": 1,
        }

    def prepare(state: InvestigationState):
        entry("prepare")
        plan = executable_plan()
        result = {
            "plan": plan.model_dump(mode="json"),
            "completed_stages": ["prepare_investigation"],
            "execution_count": 1,
        }
        returned("prepare")
        return result

    def mean_node(state: InvestigationState):
        entry("mean")
        planned_inputs = {"values": state["numerical_inputs"]["values"]}
        recovered = recovery_update("mean", state, planned_inputs, planned_inputs, [])
        if recovered is not None:
            returned("mean")
            return recovered
        attempt_id = None
        if operation_tracker is not None:
            attempt_id = operation_tracker.create_attempt(
                investigation_id,
                "mean",
                "calculate_mean",
                {"values": state["numerical_inputs"]["values"]},
                {"values": state["numerical_inputs"]["values"]},
                [],
                representation_version="v1",
            )
        maybe_fail("mean", "before_operation")
        observed["operation_attempts"]["mean"] += 1
        observed["events"].append("attempt:mean")
        value = calculate_mean.invoke({"values": state["numerical_inputs"]["values"]})
        observed["operation_completions"]["mean"] += 1
        observed["events"].append(f"complete:mean:{value}")
        record = StepExecutionResult(
            step_id="mean",
            action="calculate_mean",
            status="completed",
            output_type="numerical_result",
            output_count=1,
            run_id="failure-study",
            resources=StepResourceMeasurements(tool_requests=1),
        )
        if operation_tracker is not None:
            maybe_fail("mean", "after_tool_return_before_outcome")
            operation_tracker.record_success(attempt_id, value, record)
        result = {
            "mean_result": value,
            "execution_records": [record.model_dump(mode="json")],
            "completed_stages": ["execute_mean"],
            "execution_count": 1,
        }
        maybe_fail("mean", "after_operation")
        returned("mean")
        return result

    def percentage_change_node(state: InvestigationState):
        entry("percentage_change")
        plan = ExecutableResearchPlan.model_validate_json(json.dumps(state["plan"]))
        dependency = plan.steps[1].inputs.old_value
        planned_inputs = {
            "old_value": dependency.model_dump(mode="json"),
            "new_value": state["numerical_inputs"]["new_value"],
        }
        resolved_inputs = {
            "old_value": state["mean_result"],
            "new_value": state["numerical_inputs"]["new_value"],
        }
        dependency_references = [
            {
                "step_id": dependency.step_id,
                "output_type": dependency.output_type,
                "selection": dependency.selection,
                "source_operation_id": f"{investigation_id}:mean:v1",
            }
        ]
        recovered = recovery_update(
            "percentage_change",
            state,
            planned_inputs,
            resolved_inputs,
            dependency_references,
        )
        if recovered is not None:
            returned("percentage_change")
            return recovered
        attempt_id = None
        if operation_tracker is not None:
            attempt_id = operation_tracker.create_attempt(
                investigation_id,
                "percentage_change",
                "calculate_percentage_change",
                planned_inputs,
                resolved_inputs,
                dependency_references,
                representation_version="v1",
            )
        maybe_fail("percentage_change", "before_operation")
        observed["operation_attempts"]["percentage_change"] += 1
        observed["events"].append("attempt:percentage_change")
        value = calculate_percentage_change.invoke(
            {
                "old_value": state["mean_result"],
                "new_value": state["numerical_inputs"]["new_value"],
            }
        )
        observed["operation_completions"]["percentage_change"] += 1
        observed["events"].append(f"complete:percentage_change:{value}")
        record = StepExecutionResult(
            step_id="percentage_change",
            action="calculate_percentage_change",
            status="completed",
            output_type="numerical_result",
            output_count=1,
            run_id="failure-study",
            resources=StepResourceMeasurements(tool_requests=1),
        )
        if operation_tracker is not None:
            maybe_fail("percentage_change", "after_tool_return_before_outcome")
            operation_tracker.record_success(attempt_id, value, record)
        update = {
            "percentage_change_result": value,
            "execution_records": [record.model_dump(mode="json")],
            "completed_stages": ["execute_percentage_change"],
            "execution_count": 1,
        }
        maybe_fail("percentage_change", "after_operation")
        returned("percentage_change")
        return update

    def finalise(state: InvestigationState):
        entry("finalise")
        maybe_fail("finalise", "before_return")
        returned("finalise")
        if state.get("status") in {
            "blocked_representation_mismatch",
            "blocked_unresolved_attempt",
            "blocked_confirmed_failure",
            "blocked_inconsistent_completed_results",
        }:
            return {"completed_stages": ["finalise_result"], "execution_count": 1}
        return {
            "status": "completed",
            "completed_stages": ["finalise_result"],
            "execution_count": 1,
        }

    graph.add_node("prepare_investigation", prepare)
    graph.add_node("execute_mean", mean_node)
    graph.add_node("execute_percentage_change", percentage_change_node)
    graph.add_node("finalise_result", finalise)
    graph.add_edge(START, "prepare_investigation")
    graph.add_edge("prepare_investigation", "execute_mean")
    graph.add_edge("execute_mean", "execute_percentage_change")
    graph.add_edge("execute_percentage_change", "finalise_result")
    graph.add_edge("finalise_result", END)
    return graph.compile(checkpointer=checkpointer)


def invoke_catching(
    graph: Any, config: dict[str, Any], input_value: Any = None
) -> dict[str, Any] | None:
    try:
        graph.invoke(input_value, config)
    except InjectedNodeFailure as exc:
        return {"type": type(exc).__name__, "message": str(exc)}
    return None


def snapshot_view(snapshot: Any) -> dict[str, Any]:
    return {
        "values": snapshot.values,
        "next": snapshot.next,
        "checkpoint_id": snapshot.config.get("configurable", {}).get("checkpoint_id"),
        "parent_checkpoint_id": (snapshot.parent_config or {})
        .get("configurable", {})
        .get("checkpoint_id"),
        "metadata": snapshot.metadata,
        "tasks": [
            {
                "name": task.name,
                "error": task.error,
                "interrupts": [item.value for item in task.interrupts],
            }
            for task in snapshot.tasks
        ],
    }


def _run_case(
    name: str, fault_spec: tuple[str, str] | None = None, repeat_once: bool = False
) -> dict[str, Any]:
    observed = metrics()
    fault = (
        Fault(*fault_spec, remaining=2 if repeat_once else 1) if fault_spec else None
    )
    graph = build_graph(InMemorySaver(), observed, fault)
    config = {"configurable": {"thread_id": f"82a-{name}"}}
    failure = invoke_catching(graph, config, initial_state())
    boundary = snapshot_view(graph.get_state(config)) if failure else None
    before_history_inspection = json.loads(json.dumps(observed))
    history_at_failure = (
        [snapshot_view(item) for item in graph.get_state_history(config)]
        if failure
        else []
    )
    history_inspection_unchanged = observed == before_history_inspection
    if failure and fault:
        repeated_failure = invoke_catching(graph, config) if repeat_once else None
        second_boundary = (
            snapshot_view(graph.get_state(config)) if repeat_once else None
        )
        fault.remaining = 0
        continuation_failure = invoke_catching(graph, config)
    else:
        repeated_failure = None
        second_boundary = None
        continuation_failure = None
    latest = graph.get_state(config)
    history_after = [snapshot_view(item) for item in graph.get_state_history(config)]
    return {
        "name": name,
        "failure": failure,
        "repeated_failure": repeated_failure,
        "continuation_failure": continuation_failure,
        "boundary": boundary,
        "history_at_failure": history_at_failure,
        "history_inspection_unchanged": history_inspection_unchanged,
        "second_boundary": second_boundary,
        "history_after": history_after,
        "final": snapshot_view(latest),
        "metrics": observed,
        "fault_remaining": fault.remaining if fault else 0,
    }


def no_checkpointer_control() -> dict[str, Any]:
    observed = metrics()
    fault = Fault("percentage_change", "before_operation")
    graph = build_graph(None, observed, fault)
    failure = invoke_catching(graph, {}, initial_state())
    state_inspection_error = None
    try:
        graph.get_state({})
    except Exception as exc:  # noqa: BLE001 - capture public API behavior in control
        state_inspection_error = f"{type(exc).__name__}: {exc}"
    fault.remaining = 0
    continuation_error = None
    try:
        graph.invoke(initial_state(), {})
    except Exception as exc:  # noqa: BLE001 - capture bounded continuation behavior
        continuation_error = f"{type(exc).__name__}: {exc}"
    return {
        "failure": failure,
        "state_inspection_error": state_inspection_error,
        "continuation_error": continuation_error,
        "metrics": observed,
    }


def interrupt_control() -> dict[str, Any]:
    observed = {"node_entries": 0}
    graph_builder = StateGraph(InvestigationState)

    def wait_for_input(state: InvestigationState):
        observed["node_entries"] += 1
        answer = interrupt(
            {"kind": "continue", "question": state["question"]},
            response_schema={"type": "boolean"},
        )
        return {"status": "completed" if answer else "cancelled", "execution_count": 1}

    graph_builder.add_node("wait_for_input", wait_for_input)
    graph_builder.add_edge(START, "wait_for_input")
    graph_builder.add_edge("wait_for_input", END)
    graph = graph_builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "82a-interrupt-control"}}
    graph.invoke({"question": QUESTION}, config)
    pending = graph.get_state(config)
    interrupt_data = next(item for task in pending.tasks for item in task.interrupts)
    resume_result = graph.invoke(Command(resume=True), config)
    return {
        "node_entries": observed["node_entries"],
        "pending_next": pending.next,
        "pending_task_error": pending.tasks[0].error,
        "interrupt_payload": interrupt_data.value,
        "response_schema": interrupt_data.response_schema,
        "resume_status": resume_result.get("status"),
        "pending_after_resume": bool(graph.get_state(config).next),
    }


def run_experiment() -> dict[str, Any]:
    successful = _run_case("success")
    before_mean = _run_case("before-mean", ("mean", "before_operation"))
    before_change = _run_case(
        "before-change", ("percentage_change", "before_operation")
    )
    after_change = _run_case(
        "after-change-operation", ("percentage_change", "after_operation")
    )
    finalise_failure = _run_case("finalise-failure", ("finalise", "before_return"))
    repeated_failure = _run_case(
        "repeated-failure", ("percentage_change", "before_operation"), repeat_once=True
    )
    no_saver = no_checkpointer_control()
    interrupt = interrupt_control()
    cases = (
        successful,
        before_mean,
        before_change,
        after_change,
        finalise_failure,
        repeated_failure,
    )
    comparison = []
    for case in cases:
        boundary = case["boundary"] or case["final"]
        comparison.append(
            {
                "scenario": case["name"],
                "injected_failure": case["failure"],
                "mean_node_entries": case["metrics"]["node_entries"]["mean"],
                "percentage_node_entries": case["metrics"]["node_entries"][
                    "percentage_change"
                ],
                "mean_attempts": case["metrics"]["operation_attempts"]["mean"],
                "percentage_attempts": case["metrics"]["operation_attempts"][
                    "percentage_change"
                ],
                "boundary_results": {
                    key: boundary["values"].get(key)
                    for key in ("mean_result", "percentage_change_result")
                },
                "pending": boundary["next"],
                "final_status": case["final"]["values"].get("status"),
                "final_results": {
                    key: case["final"]["values"].get(key)
                    for key in ("mean_result", "percentage_change_result")
                },
                "repeated_percentage_operation": max(
                    0, case["metrics"]["operation_attempts"]["percentage_change"] - 1
                ),
            }
        )
    return {
        "framework": {
            "langgraph": version("langgraph"),
            "langgraph_checkpoint": version("langgraph-checkpoint"),
        },
        "continuation_mechanism": "graph.invoke(None, same_thread_config) after disabling the fault",
        "successful": successful,
        "failure_before_mean": before_mean,
        "failure_before_percentage": before_change,
        "failure_after_percentage_return": after_change,
        "failure_in_finalise": finalise_failure,
        "repeated_failure": repeated_failure,
        "no_checkpointer": no_saver,
        "interrupt_control": interrupt,
        "comparison": comparison,
    }


def compact_case(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "failure": case["failure"],
        "repeated_failure": case["repeated_failure"],
        "continuation_failure": case["continuation_failure"],
        "boundary": case["boundary"],
        "final": case["final"],
        "metrics": case["metrics"],
        "history_inspection_unchanged": case["history_inspection_unchanged"],
        "failure_history": case["history_at_failure"],
        "history_after": case["history_after"],
    }


def main() -> None:
    result = run_experiment()
    output = {
        "framework": result["framework"],
        "continuation_mechanism": result["continuation_mechanism"],
        "comparison": result["comparison"],
        "cases": {
            key: compact_case(result[key])
            for key in (
                "successful",
                "failure_before_mean",
                "failure_before_percentage",
                "failure_after_percentage_return",
                "failure_in_finalise",
                "repeated_failure",
            )
        },
        "no_checkpointer": result["no_checkpointer"],
        "interrupt_control": result["interrupt_control"],
    }
    print(json.dumps(output, indent=2, default=str))


if __name__ == "__main__":
    main()
