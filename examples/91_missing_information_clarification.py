"""Fixture-bounded human clarification for incomplete AION operations."""

from __future__ import annotations

import argparse
import json
import math
import operator
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Annotated, Any, TypedDict, get_args

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    ValidationError,
    model_validator,
)

from aion.plan_executor import (
    ActionOutcome,
    NumericalResultOutput,
    PlanExecutionResult,
    ResearchPlanExecutor,
    StepResourceMeasurements,
)
from aion.planning import is_evidence_routing_consistent
from aion.progressive_research import ResearchRequirement
from aion.research_plans import (
    AccuracyInputs,
    Action,
    ExecutableResearchPlan,
    ExecutableStep,
    MeanInputs,
    OutputReference,
    PercentageChangeInputs,
)
from aion.schemas import QuestionAnalysis, ResearchPlan, ResearchStep
from aion.tools import calculate_accuracy, calculate_mean, calculate_percentage_change

QUESTIONS = {
    "complete_accuracy": "A classifier correctly classified 80 out of 100 observations. Calculate its accuracy.",
    "missing_denominator": "A classifier correctly classified 80 observations. Calculate its accuracy.",
    "missing_baseline": "The new execution latency is 42 seconds. Calculate the relative percentage change.",
    "dependent": "Calculate the mean of 70%, 80% and 90%, then calculate the relative percentage improvement to 92%.",
    "evidence": "How do multi-agent AI systems compare with single-agent systems in research accuracy and computational efficiency?",
    "unsupported": "Calculate the variance of these measurements.",
}
MAX_INVALID_ATTEMPTS = 3
RESULT_PREFIX = "RESULT:"


class AccuracyClarification(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    available: StrictBool
    total_predictions: StrictInt | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def value_matches_availability(self):
        if self.available and self.total_predictions is None:
            raise ValueError("total_predictions is required when available is true")
        if not self.available and self.total_predictions is not None:
            raise ValueError("total_predictions must be null when unavailable")
        return self


class BaselineClarification(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    available: StrictBool
    old_value: StrictInt | StrictFloat | None = None

    @model_validator(mode="after")
    def value_matches_availability(self):
        if self.available and self.old_value is None:
            raise ValueError("old_value is required when available is true")
        if not self.available and self.old_value is not None:
            raise ValueError("old_value must be null when unavailable")
        if self.old_value is not None and not math.isfinite(float(self.old_value)):
            raise ValueError("old_value must be finite")
        return self


class ClarificationState(TypedDict, total=False):
    question: str
    scenario: str
    analysis: dict[str, Any]
    requirement: dict[str, Any]
    high_level_plan: dict[str, Any]
    evidence_routing_consistent: bool
    operation: str
    available_inputs: dict[str, Any]
    input_provenance: dict[str, str]
    required_inputs: list[str]
    missing_inputs: list[str]
    initially_missing_inputs: list[str]
    accepted_clarification: dict[str, Any]
    clarification_errors: list[str]
    rejected_clarifications: Annotated[list[dict[str, Any]], operator.add]
    clarification_attempts: Annotated[int, operator.add]
    clarification_requests: Annotated[int, operator.add]
    clarification_outcome: str
    clarification_unavailable: list[str]
    executable_plan: dict[str, Any]
    execution: dict[str, Any]
    resource_measurements: dict[str, Any]
    status: str
    result_text: str
    completed_stages: Annotated[list[str], operator.add]
    execution_count: Annotated[int, operator.add]


class Metrics(TypedDict):
    node_entries: dict[str, int]
    clarification_interrupt_entries: int
    accepted_responses: int
    rejected_responses: int
    operation_attempts: int
    operation_completed: int
    operation_inputs: list[dict[str, Any]]


def fresh_metrics() -> Metrics:
    return {
        "node_entries": {},
        "clarification_interrupt_entries": 0,
        "accepted_responses": 0,
        "rejected_responses": 0,
        "operation_attempts": 0,
        "operation_completed": 0,
        "operation_inputs": [],
    }


def enter(metrics: Metrics, node: str) -> None:
    metrics["node_entries"][node] = metrics["node_entries"].get(node, 0) + 1


def json_model(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json")


def initial_state(scenario: str) -> ClarificationState:
    inputs: dict[str, Any] = {}
    operation = {
        "complete_accuracy": "calculate_accuracy",
        "missing_denominator": "calculate_accuracy",
        "missing_baseline": "calculate_percentage_change",
        "dependent": "dependent_numerical_plan",
        "evidence": "search_scholarly_literature",
        "unsupported": "calculate_variance",
    }[scenario]
    if scenario == "complete_accuracy":
        inputs = {"correct_predictions": 80, "total_predictions": 100}
    elif scenario == "missing_denominator":
        inputs = {"correct_predictions": 80}
    elif scenario == "missing_baseline":
        inputs = {"new_value": 42.0}
    elif scenario == "dependent":
        inputs = {"mean_values": [70.0, 80.0, 90.0], "new_value": 92.0}
    return {
        "question": QUESTIONS[scenario],
        "scenario": scenario,
        "operation": operation,
        "available_inputs": inputs,
        "input_provenance": {key: "original_question" for key in inputs},
        "completed_stages": [],
        "execution_count": 0,
        "clarification_attempts": 0,
        "clarification_requests": 0,
        "rejected_clarifications": [],
        "clarification_errors": [],
    }


def question_analysis(question: str, scenario: str) -> QuestionAnalysis:
    is_evidence = scenario == "evidence"
    return QuestionAnalysis(
        topic="research-system comparison" if is_evidence else "fixture operation",
        intent="comparison" if is_evidence else "calculation",
        complexity="high" if is_evidence else "low",
        requires_external_evidence=is_evidence,
        rationale=(
            "This comparison requires empirical external research evidence."
            if is_evidence
            else "The fixed fixture identifies a deterministic operation and its inputs."
        ),
    )


def evidence_fixture_plan() -> ResearchPlan:
    return ResearchPlan(
        objective="Compare accuracy and computational efficiency across multi-agent and single-agent research systems.",
        research_questions=[
            "How is accuracy measured?",
            "How is computational efficiency measured?",
        ],
        steps=[
            ResearchStep(
                action="retrieve",
                description="Retrieve empirical studies of both system types.",
                expected_output="Candidate research sources.",
            ),
            ResearchStep(
                action="analyse",
                description="Compare reported accuracy and computational efficiency.",
                expected_output="Evidence-linked comparison with method limitations.",
            ),
        ],
        evidence_requirements=["Comparative study results"],
        limitations=["No retrieval provider is configured in this experiment."],
    )


def required_for(scenario: str, inputs: dict[str, Any]) -> list[str]:
    if scenario in {"complete_accuracy", "missing_denominator"}:
        return [
            name
            for name in ("correct_predictions", "total_predictions")
            if name not in inputs
        ]
    if scenario == "missing_baseline":
        return [name for name in ("old_value", "new_value") if name not in inputs]
    if scenario == "dependent":
        # The intermediate value is emitted by the first executable operation.
        return []
    return []


def accuracy_plan(inputs: dict[str, Any]) -> ExecutableResearchPlan:
    validated = AccuracyInputs.model_validate(
        {
            "correct_predictions": inputs["correct_predictions"],
            "total_predictions": inputs["total_predictions"],
        }
    )
    return ExecutableResearchPlan(
        plan_id="accuracy-input-complete",
        objective="Calculate correct classifications as a percentage of all observations.",
        steps=(
            ExecutableStep(
                step_id="accuracy",
                action="calculate_accuracy",
                description="Calculate accuracy from the supplied correct and total counts.",
                inputs=validated,
                expected_output_type="numerical_result",
            ),
        ),
    )


def baseline_plan(inputs: dict[str, Any]) -> ExecutableResearchPlan:
    validated = validate_baseline_inputs(
        {
            "old_value": float(inputs["old_value"]),
            "new_value": float(inputs["new_value"]),
        }
    )
    return ExecutableResearchPlan(
        plan_id="latency-change-input-complete",
        objective="Calculate signed relative latency change from the original to new latency.",
        steps=(
            ExecutableStep(
                step_id="latency_change",
                action="calculate_percentage_change",
                description="Calculate signed percentage change from baseline latency to new latency.",
                inputs=validated,
                expected_output_type="numerical_result",
            ),
        ),
    )


def validate_baseline_inputs(inputs: dict[str, Any]) -> PercentageChangeInputs:
    validated = PercentageChangeInputs.model_validate(inputs)
    if validated.old_value == 0:
        raise ValueError("old_value must be nonzero for percentage change")
    return validated


def dependent_plan(inputs: dict[str, Any]) -> ExecutableResearchPlan:
    mean = ExecutableStep(
        step_id="mean",
        action="calculate_mean",
        description="Calculate the mean of the supplied percentages.",
        inputs=MeanInputs(values=tuple(inputs["mean_values"])),
        expected_output_type="numerical_result",
    )
    change = ExecutableStep(
        step_id="improvement",
        action="calculate_percentage_change",
        description="Calculate improvement using the actual preceding mean output.",
        inputs=PercentageChangeInputs(
            old_value=OutputReference(
                step_id="mean", output_type="numerical_result", selection="first_result"
            ),
            new_value=float(inputs["new_value"]),
        ),
        dependencies=("mean",),
        expected_output_type="numerical_result",
    )
    return ExecutableResearchPlan(
        plan_id="dependent-percentage-plan",
        objective="Calculate the supplied mean and then its relative improvement to 92%.",
        steps=(mean, change),
    )


def build_executable(scenario: str, inputs: dict[str, Any]) -> ExecutableResearchPlan:
    if scenario in {"complete_accuracy", "missing_denominator"}:
        return accuracy_plan(inputs)
    if scenario == "missing_baseline":
        return baseline_plan(inputs)
    if scenario == "dependent":
        return dependent_plan(inputs)
    raise ValueError(f"No executable plan mapping for {scenario}.")


def build_graph(checkpointer: Any, metrics: Metrics):
    def interpret(state: ClarificationState):
        enter(metrics, "interpret_question")
        scenario = state["scenario"]
        analysis = question_analysis(state["question"], scenario)
        operation = state["operation"]
        supported = operation in get_args(Action) or scenario == "dependent"
        is_evidence = analysis.requires_external_evidence
        requirement = ResearchRequirement(
            requirement_id=f"requirement-{scenario}",
            operation=operation,
            origin="unsupported" if not supported else "explicit",
            supported=supported,
            satisfied=False,
            limitation=(
                "No external retrieval provider is configured."
                if is_evidence
                else "Operation is not supported by AION's executable action interface."
                if not supported
                else None
            ),
        )
        high_level = evidence_fixture_plan() if scenario == "evidence" else None
        routing_consistent = (
            is_evidence_routing_consistent(analysis, high_level)
            if high_level is not None
            else True
        )
        return {
            "analysis": json_model(analysis),
            "requirement": json_model(requirement),
            "high_level_plan": json_model(high_level) if high_level is not None else {},
            "evidence_routing_consistent": routing_consistent,
            "completed_stages": ["interpret_question"],
            "execution_count": 1,
        }

    def assess(state: ClarificationState):
        enter(metrics, "assess_input_completeness")
        scenario = state["scenario"]
        analysis = QuestionAnalysis.model_validate(state["analysis"])
        requirement = ResearchRequirement.model_validate_json(
            json.dumps(state["requirement"])
        )
        missing = required_for(scenario, state["available_inputs"])
        initially_missing = state.get("initially_missing_inputs")
        update: dict[str, Any] = {
            "missing_inputs": missing,
            "completed_stages": ["assess_input_completeness"],
            "execution_count": 1,
        }
        if initially_missing is None:
            update["initially_missing_inputs"] = missing
        if analysis.requires_external_evidence:
            update["status"] = (
                "external_evidence_required"
                if state.get("evidence_routing_consistent")
                else "evidence_routing_incomplete"
            )
        elif not requirement.supported:
            update["status"] = "unsupported_operation"
        elif not missing:
            update["status"] = "inputs_complete"
        else:
            update["status"] = "awaiting_required_input"
        return update

    def construct_plan(state: ClarificationState):
        enter(metrics, "construct_executable_plan")
        plan = build_executable(state["scenario"], state["available_inputs"])
        provenance = dict(state["input_provenance"])
        if state["scenario"] == "dependent":
            provenance["improvement.old_value"] = "previous_operation"
        return {
            "executable_plan": json_model(plan),
            "input_provenance": provenance,
            "completed_stages": ["construct_executable_plan"],
            "execution_count": 1,
        }

    def clarify(state: ClarificationState):
        enter(metrics, "request_clarification")
        metrics["clarification_interrupt_entries"] += 1
        scenario = state["scenario"]
        if scenario == "missing_denominator":
            schema = AccuracyClarification
            prompt = "How many observations were classified in total?"
            constraints = {
                "total_predictions": "strict positive integer; must be >= correct_predictions (80)"
            }
        else:
            schema = BaselineClarification
            prompt = "What was the original execution latency in seconds?"
            constraints = {
                "old_value": "finite, non-zero numeric seconds; strings are rejected"
            }
        response = interrupt(
            {
                "kind": "required_operation_input",
                "question": state["question"],
                "operation": state["operation"],
                "available_inputs": state["available_inputs"],
                "missing_required_inputs": state["missing_inputs"],
                "clarification_question": prompt,
                "constraints": constraints,
                "current_validation_errors": state.get("clarification_errors", []),
                "attempt_number": state.get("clarification_attempts", 0) + 1,
            },
            response_schema=schema.model_json_schema(),
        )
        try:
            parsed = schema.model_validate(response)
            if not parsed.available:
                metrics["accepted_responses"] += 1
                return {
                    "clarification_outcome": "unavailable",
                    "clarification_unavailable": list(state["missing_inputs"]),
                    "accepted_clarification": json_model(parsed),
                    "clarification_errors": [],
                    "clarification_attempts": 1,
                    "completed_stages": ["clarification_unavailable"],
                    "execution_count": 1,
                }
            new_value = (
                {"total_predictions": parsed.total_predictions}
                if scenario == "missing_denominator"
                else {"old_value": float(parsed.old_value)}
            )
            combined = dict(state["available_inputs"]) | new_value
            if scenario == "missing_denominator":
                AccuracyInputs.model_validate(combined)
            else:
                validate_baseline_inputs(
                    {
                        "old_value": combined["old_value"],
                        "new_value": combined["new_value"],
                    }
                )
        except (ValidationError, ValueError) as exc:
            metrics["rejected_responses"] += 1
            if isinstance(exc, ValidationError):
                errors = [f"{item['loc']}: {item['msg']}" for item in exc.errors()]
            else:
                errors = [str(exc)]
            return {
                "clarification_outcome": "invalid",
                "clarification_errors": errors,
                "rejected_clarifications": [{"response": response, "errors": errors}],
                "clarification_attempts": 1,
                "completed_stages": ["clarification_rejected"],
                "execution_count": 1,
            }
        metrics["accepted_responses"] += 1
        provenance = dict(state["input_provenance"])
        provenance.update({key: "user_clarification" for key in new_value})
        return {
            "available_inputs": combined,
            "input_provenance": provenance,
            "accepted_clarification": json_model(parsed),
            "clarification_errors": [],
            "clarification_outcome": "accepted",
            "clarification_attempts": 1,
            "completed_stages": ["clarification_accepted"],
            "execution_count": 1,
        }

    def execute(state: ClarificationState):
        enter(metrics, "execute_plan")
        plan = ExecutableResearchPlan.model_validate_json(
            json.dumps(state["executable_plan"])
        )

        def numerical(action: str):
            def handler(step: ExecutableStep, inputs: Any, context: Any):
                metrics["operation_attempts"] += 1
                metrics["operation_inputs"].append(
                    {
                        "step_id": step.step_id,
                        "action": action,
                        "inputs": inputs.model_dump(mode="json"),
                    }
                )
                if action == "calculate_accuracy":
                    value = calculate_accuracy.invoke(
                        {
                            "correct_predictions": inputs.correct_predictions,
                            "total_predictions": inputs.total_predictions,
                        }
                    )
                elif action == "calculate_mean":
                    value = calculate_mean.invoke({"values": list(inputs.values)})
                else:
                    value = calculate_percentage_change.invoke(
                        {"old_value": inputs.old_value, "new_value": inputs.new_value}
                    )
                metrics["operation_completed"] += 1
                return ActionOutcome(
                    output=NumericalResultOutput(
                        output_type="numerical_result", value=value
                    ),
                    resources=StepResourceMeasurements(tool_requests=1),
                )

            return handler

        handlers = {
            action: numerical(action)
            for action in (
                "calculate_accuracy",
                "calculate_mean",
                "calculate_percentage_change",
            )
        }
        result = ResearchPlanExecutor(handlers).invoke(
            plan, run_id=f"clarification-{state['scenario']}"
        )
        values = [item.numerical_value for item in result.output_summaries]
        return {
            "execution": json_model(result),
            "resource_measurements": json_model(result.resources),
            "status": result.status,
            "result_text": json.dumps(values),
            "completed_stages": ["execute_plan"],
            "execution_count": 1,
        }

    def finalise(state: ClarificationState):
        enter(metrics, "finalise_result")
        result = PlanExecutionResult.model_validate_json(json.dumps(state["execution"]))
        values = [item.numerical_value for item in result.output_summaries]
        requirement = ResearchRequirement.model_validate_json(
            json.dumps(state["requirement"])
        )
        requirement = requirement.model_copy(
            update={"satisfied": result.status == "completed"}
        )
        if state["scenario"] == "missing_baseline":
            text = f"Signed latency change: {values[0]:g}%; this is a {abs(values[0]):g}% reduction."
        elif state["scenario"] == "dependent":
            text = f"Mean: {values[0]:g}%; relative percentage improvement: {values[1]:g}%."
        else:
            text = f"Accuracy: {values[0]:g}%."
        return {
            "status": result.status,
            "result_text": text,
            "requirement": json_model(requirement),
            "completed_stages": ["finalise_result"],
            "execution_count": 1,
        }

    def insufficient(state: ClarificationState):
        enter(metrics, "finalise_insufficient_information")
        return {
            "status": "insufficient_information",
            "result_text": "Cannot calculate accuracy: total_predictions was not supplied.",
            "completed_stages": ["finalise_insufficient_information"],
            "execution_count": 1,
        }

    def attempt_limit(state: ClarificationState):
        enter(metrics, "clarification_limit")
        return {
            "status": "clarification_limit",
            "result_text": f"Required inputs remain invalid after {state['clarification_attempts']} attempts.",
            "completed_stages": ["clarification_limit"],
            "execution_count": 1,
        }

    def evidence_boundary(state: ClarificationState):
        enter(metrics, "retrieval_required_boundary")
        return {
            "status": "external_evidence_required",
            "result_text": "External research evidence is required; no retrieval was performed and no conclusion is asserted.",
            "completed_stages": ["retrieval_required_boundary"],
            "execution_count": 1,
        }

    def unsupported(state: ClarificationState):
        enter(metrics, "unsupported_operation_boundary")
        return {
            "status": "unsupported_operation",
            "result_text": f"AION has no configured executable action for {state['operation']}.",
            "completed_stages": ["unsupported_operation_boundary"],
            "execution_count": 1,
        }

    def after_assessment(state: ClarificationState):
        analysis = QuestionAnalysis.model_validate(state["analysis"])
        requirement = ResearchRequirement.model_validate_json(
            json.dumps(state["requirement"])
        )
        if analysis.requires_external_evidence:
            return (
                "retrieval_required_boundary"
                if state.get("evidence_routing_consistent")
                else "unsupported_operation_boundary"
            )
        if not requirement.supported:
            return "unsupported_operation_boundary"
        if state["missing_inputs"]:
            return "request_clarification"
        return "construct_executable_plan"

    def after_clarification(state: ClarificationState):
        outcome = state["clarification_outcome"]
        if outcome == "accepted":
            return "assess_input_completeness"
        if outcome == "unavailable":
            return "finalise_insufficient_information"
        if state["clarification_attempts"] >= MAX_INVALID_ATTEMPTS:
            return "clarification_limit"
        return "request_clarification"

    graph = StateGraph(ClarificationState)
    for name, node in (
        ("interpret_question", interpret),
        ("assess_input_completeness", assess),
        ("request_clarification", clarify),
        ("construct_executable_plan", construct_plan),
        ("execute_plan", execute),
        ("finalise_result", finalise),
        ("finalise_insufficient_information", insufficient),
        ("clarification_limit", attempt_limit),
        ("retrieval_required_boundary", evidence_boundary),
        ("unsupported_operation_boundary", unsupported),
    ):
        graph.add_node(name, node)
    graph.add_edge(START, "interpret_question")
    graph.add_edge("interpret_question", "assess_input_completeness")
    graph.add_conditional_edges("assess_input_completeness", after_assessment)
    graph.add_conditional_edges("request_clarification", after_clarification)
    graph.add_edge("construct_executable_plan", "execute_plan")
    graph.add_edge("execute_plan", "finalise_result")
    graph.add_edge("finalise_result", END)
    for terminal in (
        "finalise_insufficient_information",
        "clarification_limit",
        "retrieval_required_boundary",
        "unsupported_operation_boundary",
    ):
        graph.add_edge(terminal, END)
    return graph.compile(checkpointer=checkpointer)


def resume_current(
    graph: Any, config: dict[str, Any], requested_id: str, response: dict[str, Any]
) -> bool:
    snapshot = graph.get_state(config)
    pending = [item for task in snapshot.tasks for item in task.interrupts]
    if (
        len(pending) != 1
        or pending[0].id != requested_id
        or pending[0].value.get("kind") != "required_operation_input"
    ):
        return False
    graph.invoke(Command(resume={requested_id: response}), config)
    return True


def run_scenario(
    scenario: str, responses: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    metrics = fresh_metrics()
    graph = build_graph(InMemorySaver(), metrics)
    config = {"configurable": {"thread_id": f"clarification-{scenario}"}}
    graph.invoke(initial_state(scenario), config)
    response_iter = iter(responses or [])
    observed_interrupts = []
    first_suspension = None
    while graph.get_state(config).next:
        snapshot = graph.get_state(config)
        interrupts = [item for task in snapshot.tasks for item in task.interrupts]
        if not interrupts:
            break
        observed_interrupts.append(
            {
                "id": interrupts[0].id,
                "value": interrupts[0].value,
                "response_schema": interrupts[0].response_schema,
            }
        )
        if first_suspension is None:
            first_suspension = {
                "checkpoint_id": snapshot.config["configurable"].get("checkpoint_id"),
                "values": snapshot.values,
                "interrupt": observed_interrupts[-1],
                "operation_attempts": metrics["operation_attempts"],
            }
        try:
            response = next(response_iter)
        except StopIteration:
            break
        resume_current(graph, config, interrupts[0].id, response)
    latest = graph.get_state(config)
    return {
        "snapshot": latest,
        "metrics": metrics,
        "graph": graph,
        "config": config,
        "observed_interrupts": observed_interrupts,
        "first_suspension": first_suspension,
    }


def durable_worker(role: str, database: str) -> dict[str, Any]:
    metrics = fresh_metrics()
    with SqliteSaver.from_conn_string(database) as saver:
        graph = build_graph(saver, metrics)
        config = {"configurable": {"thread_id": "clarification-durable-001"}}
        if role == "A":
            graph.invoke(initial_state("missing_denominator"), config)
            snapshot = graph.get_state(config)
            return {
                "role": role,
                "pid": os.getpid(),
                "checkpoint_id": snapshot.config["configurable"].get("checkpoint_id"),
                "snapshot": snapshot_view(snapshot),
                "metrics": metrics,
                "returncode": 0,
            }
        restored = graph.get_state(config)
        pending = restored.tasks[0].interrupts[0]
        accepted = resume_current(
            graph, config, pending.id, {"available": True, "total_predictions": 100}
        )
        final = graph.get_state(config)
        return {
            "role": role,
            "pid": os.getpid(),
            "restored": snapshot_view(restored),
            "accepted": accepted,
            "final": snapshot_view(final),
            "metrics": metrics,
            "returncode": 0,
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
    with tempfile.TemporaryDirectory(prefix="aion-81b-") as directory:
        database = str(Path(directory) / "clarification.sqlite")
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
            "checkpoint_preserved": first["checkpoint_id"]
            == second["restored"]["checkpoint_id"],
            "interrupt_preserved": first["snapshot"]["interrupts"]
            == second["restored"]["interrupts"],
            "state_preserved": first["snapshot"]["values"]
            == second["restored"]["values"],
        }
    report["database_removed"] = not Path(directory).exists()
    return report


def _scenario_report(run: dict[str, Any]) -> dict[str, Any]:
    state = run["snapshot"].values
    return {
        "status": state.get("status"),
        "evidence_routing_consistent": state.get("evidence_routing_consistent"),
        "inputs": state.get("available_inputs"),
        "provenance": state.get("input_provenance"),
        "initially_missing": state.get("initially_missing_inputs", []),
        "clarification_attempts": state.get("clarification_attempts", 0),
        "clarification_requests": len(run["observed_interrupts"]),
        "interrupt_call_evaluations": run["metrics"]["clarification_interrupt_entries"],
        "clarification_errors": state.get("clarification_errors", []),
        "rejected_response_count": len(state.get("rejected_clarifications", [])),
        "accepted_clarification": state.get("accepted_clarification"),
        "result": state.get("result_text"),
        "operation_attempts": run["metrics"]["operation_attempts"],
        "operation_completed": run["metrics"]["operation_completed"],
        "operation_inputs": run["metrics"]["operation_inputs"],
        "node_entries": run["metrics"]["node_entries"],
        "execution": state.get("execution"),
        "next": run["snapshot"].next,
        "interrupts": run["observed_interrupts"],
        "first_suspension": run["first_suspension"],
        "committed_application_updates": state.get("execution_count", 0),
    }


def run_experiment() -> dict[str, Any]:
    complete = run_scenario("complete_accuracy")
    denominator = run_scenario(
        "missing_denominator", [{"available": True, "total_predictions": 100}]
    )
    baseline = run_scenario("missing_baseline", [{"available": True, "old_value": 60}])
    dependent = run_scenario("dependent")
    evidence = run_scenario("evidence")
    unsupported = run_scenario("unsupported")
    corrected = run_scenario(
        "missing_denominator",
        [
            {"available": True, "total_predictions": 50},
            {"available": True, "total_predictions": 100},
        ],
    )
    unavailable = run_scenario(
        "missing_denominator", [{"available": False, "total_predictions": None}]
    )
    bounded = run_scenario(
        "missing_denominator",
        [
            {"available": True, "total_predictions": 50},
            {"available": True, "total_predictions": 0},
            {"available": True, "total_predictions": -1},
        ],
    )
    durable = run_durable()
    focused_invalid = validate_invalid_fixtures()
    scenarios = {
        name: _scenario_report(run)
        for name, run in (
            ("A complete accuracy", complete),
            ("B clarified accuracy", denominator),
            ("C clarified latency baseline", baseline),
            ("D dependent calculation", dependent),
            ("E external evidence", evidence),
            ("F unsupported operation", unsupported),
        )
    }
    return {
        "scenarios": scenarios,
        "invalid_correction": _scenario_report(corrected),
        "unavailable": _scenario_report(unavailable),
        "bounded_attempts": _scenario_report(bounded),
        "durable": durable,
        "focused_invalid_fixtures": focused_invalid,
    }


def validate_invalid_fixtures() -> dict[str, bool]:
    controls: dict[str, bool] = {}
    for name, payload in (
        ("zero_total", {"available": True, "total_predictions": 0}),
        ("negative_total", {"available": True, "total_predictions": -1}),
        ("string_total", {"available": True, "total_predictions": "100"}),
        (
            "extra_field",
            {"available": True, "total_predictions": 100, "guess": 100},
        ),
    ):
        try:
            AccuracyClarification.model_validate(payload)
        except ValidationError:
            controls[name] = True
        else:
            controls[name] = False
    try:
        validate_baseline_inputs({"old_value": 0.0, "new_value": 42.0})
    except ValueError:
        controls["zero_latency_baseline"] = True
    else:
        controls["zero_latency_baseline"] = False
    try:
        AccuracyInputs.model_validate(
            {"correct_predictions": 80, "total_predictions": 50}
        )
    except ValidationError:
        controls["denominator_less_than_correct_count"] = True
    else:
        controls["denominator_less_than_correct_count"] = False
    return controls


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
    summary = {
        "scenario_table": {
            name: {
                "initial_missing": row["initially_missing"],
                "clarification_requests": row["clarification_requests"],
                "accepted_clarification": row["accepted_clarification"],
                "attempts": row["clarification_attempts"],
                "operation_attempts": row["operation_attempts"],
                "completed_operations": row["operation_completed"],
                "status": row["status"],
                "result": row["result"],
            }
            for name, row in result["scenarios"].items()
        },
        "clarification_payloads": {
            name: row["interrupts"]
            for name, row in result["scenarios"].items()
            if row["interrupts"]
        },
        "input_provenance": {
            name: row["provenance"] for name, row in result["scenarios"].items()
        },
        "operation_inputs": {
            name: row["operation_inputs"]
            for name, row in result["scenarios"].items()
            if row["operation_inputs"]
        },
        "process_local_node_entries": {
            name: row["node_entries"] for name, row in result["scenarios"].items()
        },
        "invalid_response_correction": {
            key: result["invalid_correction"][key]
            for key in (
                "status",
                "inputs",
                "provenance",
                "clarification_attempts",
                "rejected_response_count",
                "clarification_errors",
                "operation_attempts",
                "result",
            )
        },
        "unavailable_information": {
            key: result["unavailable"][key]
            for key in (
                "status",
                "inputs",
                "initially_missing",
                "operation_attempts",
                "result",
                "next",
            )
        },
        "bounded_attempts": {
            key: result["bounded_attempts"][key]
            for key in (
                "status",
                "clarification_attempts",
                "rejected_response_count",
                "operation_attempts",
                "next",
            )
        },
        "durable_restoration": {
            "workers": [
                {key: worker[key] for key in ("role", "pid", "returncode")}
                for worker in result["durable"]["workers"]
            ],
            "checkpoint_preserved": result["durable"]["checkpoint_preserved"],
            "interrupt_preserved": result["durable"]["interrupt_preserved"],
            "state_preserved": result["durable"]["state_preserved"],
            "operation_attempts": result["durable"]["workers"][1]["metrics"][
                "operation_attempts"
            ],
            "final_result": result["durable"]["workers"][1]["final"]["values"].get(
                "result_text"
            ),
            "database_removed": result["durable"]["database_removed"],
        },
        "focused_invalid_fixtures": result["focused_invalid_fixtures"],
    }
    print("=== Missing-information clarification experiment ===")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
