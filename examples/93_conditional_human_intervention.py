"""Compose information-, plan-, and resource-aware intervention fixtures."""

from __future__ import annotations

import argparse
import importlib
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
from pydantic import BaseModel, ConfigDict, StrictInt

from aion.plan_executor import (
    ActionOutcome,
    NumericalResultOutput,
    ResearchPlanExecutor,
)
from aion.research_plans import (
    AccuracyInputs,
    ExecutableResearchPlan,
    ExecutableStep,
    MeanInputs,
    OutputReference,
    PercentageChangeInputs,
)
from aion.schemas import QuestionAnalysis, ResearchPlan, ResearchStep
from aion.tools import calculate_accuracy, calculate_mean, calculate_percentage_change

# Compose the already-tested educational policies/contracts from 81A–81C.
EXAMPLES = Path(__file__).resolve().parent
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))
approval_example = importlib.import_module("90_research_plan_approval")
clarification_example = importlib.import_module("91_missing_information_clarification")
resource_example = importlib.import_module("92_resource_aware_approval")

PlanDecision = approval_example.PlanDecision
AccuracyClarification = clarification_example.AccuracyClarification
ResourceApproval = resource_example.ResourceApproval
ResourceEstimate = resource_example.ResourceEstimate
ResourcePolicy = resource_example.ResourcePolicy
ProposedOperation = resource_example.ProposedOperation

RESULT_PREFIX = "RESULT:"
PROFILES = ("autonomous", "guided", "approval_based")
MEAN_QUESTION = "Calculate the mean of 12, 18, 24 and 30."
ACCURACY_QUESTION = (
    "A classifier correctly classified 80 observations. Calculate its accuracy."
)
DEPENDENT_QUESTION = (
    "Calculate the mean of 70%, 80% and 90%, then calculate the relative "
    "percentage improvement to 92%."
)
EXPENSIVE_QUESTION = "Perform the proposed synthetic analytical operation."
EVIDENCE_QUESTION = (
    "How do multi-agent AI systems compare with single-agent systems in research "
    "accuracy and computational efficiency?"
)


class InterventionState(TypedDict, total=False):
    question: str
    scenario: str
    profile: str
    objective: str
    analysis: dict[str, Any]
    requirement: dict[str, Any]
    required_inputs: list[str]
    available_inputs: dict[str, Any]
    input_provenance: dict[str, str]
    plan: dict[str, Any]
    plan_version: int
    plan_review_required: bool
    review_flag: bool
    plan_fingerprint: str
    accepted_plan: dict[str, Any]
    operation_index: int
    operations: list[dict[str, Any]]
    current_operation: dict[str, Any]
    current_result: dict[str, Any]
    clarification: dict[str, Any]
    missing_inputs: list[str]
    estimate: dict[str, Any]
    policy: dict[str, Any]
    policy_assessment: dict[str, Any]
    result: str
    current_decision: dict[str, Any]
    intervention_history: Annotated[list[dict[str, Any]], operator.add]
    execution_records: Annotated[list[dict[str, Any]], operator.add]
    results: Annotated[list[dict[str, Any]], operator.add]
    cumulative_usage: dict[str, Any]
    remaining_budget: dict[str, Any]
    status: str
    result_text: str
    completed_stages: Annotated[list[str], operator.add]
    execution_count: Annotated[int, operator.add]


class PlanApproval(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    decision: Literal["approve", "reject"]
    plan_version: StrictInt


def initial_state(scenario: str, profile: str) -> InterventionState:
    table = {
        "mean": (MEAN_QUESTION, {"values": [12.0, 18.0, 24.0, 30.0]}, False),
        "accuracy": (ACCURACY_QUESTION, {"correct_predictions": 80}, False),
        "dependent": (
            DEPENDENT_QUESTION,
            {"values": [70.0, 80.0, 90.0], "new_value": 92.0},
            True,
        ),
        "expensive": (EXPENSIVE_QUESTION, {}, False),
        "combined": (ACCURACY_QUESTION, {"correct_predictions": 80}, True),
        "hard_block": (EXPENSIVE_QUESTION, {}, True),
        "unsupported": ("Calculate the variance of these measurements.", {}, False),
        "evidence": (EVIDENCE_QUESTION, {}, True),
    }
    question, inputs, review_flag = table[scenario]
    return {
        "question": question,
        "scenario": scenario,
        "profile": profile,
        "available_inputs": inputs,
        "input_provenance": {key: "original_question" for key in inputs},
        "operations": [],
        "operation_index": 0,
        "intervention_history": [],
        "execution_records": [],
        "results": [],
        "cumulative_usage": resource_example.initial_cumulative(),
        "policy": ResourcePolicy().model_dump(mode="json"),
        "review_flag": review_flag,
        "completed_stages": [],
        "execution_count": 0,
    }


def mean_plan() -> ExecutableResearchPlan:
    return ExecutableResearchPlan(
        plan_id="conditional-mean-v1",
        objective="Calculate a deterministic arithmetic mean.",
        steps=(
            ExecutableStep(
                step_id="mean",
                action="calculate_mean",
                description="Calculate mean of supplied values.",
                inputs=MeanInputs(values=(12.0, 18.0, 24.0, 30.0)),
                expected_output_type="numerical_result",
            ),
        ),
        limitations=("Deterministic numerical fixture; no external evidence.",),
    )


def dependent_plan() -> ExecutableResearchPlan:
    return ExecutableResearchPlan(
        plan_id="conditional-dependent-v1",
        objective="Calculate a mean and then its relative percentage change to 92.",
        steps=(
            ExecutableStep(
                step_id="mean",
                action="calculate_mean",
                description="Mean of 70, 80 and 90 percent.",
                inputs=MeanInputs(values=(70.0, 80.0, 90.0)),
                expected_output_type="numerical_result",
            ),
            ExecutableStep(
                step_id="improvement",
                action="calculate_percentage_change",
                description="Relative change from the actual mean to 92 percent.",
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
        limitations=("Deterministic arithmetic only; no external evidence.",),
    )


def _estimate(operation: dict[str, Any]) -> ResourceEstimate:
    if operation["kind"] == "simulated_hosted_model":
        return ResourceEstimate(
            operation_id=operation["operation_id"],
            estimated_model_calls=1,
            estimated_total_tokens=7_000,
            estimated_external_requests=1,
            estimated_duration_seconds=20.0,
            estimated_cost_minor_units=7,
            estimation_origin="81C educational fixture estimate",
        )
    return ResourceEstimate(
        operation_id=operation["operation_id"],
        estimated_model_calls=0,
        estimated_total_tokens=0,
        estimated_external_requests=0,
        estimated_duration_seconds=0.01,
        estimated_cost_minor_units=0,
        estimation_origin="deterministic local numerical fixture",
    )


def _aion_operation(
    operation_id: str, action: str, inputs: dict[str, Any]
) -> dict[str, Any]:
    return {
        "operation_id": operation_id,
        "kind": "aion_numerical",
        "action": action,
        "inputs": inputs,
        "estimate": _estimate(
            {"operation_id": operation_id, "kind": "aion_numerical"}
        ).model_dump(mode="json"),
    }


def _simulated_operation() -> dict[str, Any]:
    operation = resource_example.expensive_operation("combined-expensive-001")
    return {
        **operation,
        "action": "simulated_fixture",
        "inputs": {"fixture_notice": "synthetic analytical operation"},
        "estimate": operation["estimate"],
    }


def _make_plan(
    scenario: str, inputs: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if scenario == "mean":
        plan = mean_plan()
        operations = [
            _aion_operation("mean-001", "calculate_mean", {"values": inputs["values"]})
        ]
    elif scenario == "accuracy" or scenario == "combined":
        typed = AccuracyInputs.model_validate(inputs)
        high = ResearchPlan(
            objective="Calculate classification accuracy from observed counts.",
            research_questions=[ACCURACY_QUESTION],
            steps=[
                ResearchStep(
                    action="calculate",
                    description="Calculate accuracy.",
                    expected_output="Accuracy percentage.",
                )
            ],
            evidence_requirements=[],
            limitations=["Numerical inputs are fixture/user supplied; no retrieval."],
        )
        plan = ExecutableResearchPlan(
            plan_id="conditional-accuracy-v1",
            objective=high.objective,
            steps=(
                ExecutableStep(
                    step_id="accuracy",
                    action="calculate_accuracy",
                    description="Calculate accuracy using validated counts.",
                    inputs=typed,
                    expected_output_type="numerical_result",
                ),
            ),
            limitations=tuple(high.limitations),
            high_level_plan=high,
        )
        operations = [
            _aion_operation(
                "accuracy-001", "calculate_accuracy", typed.model_dump(mode="json")
            )
        ]
        if scenario == "combined":
            operations.append(_simulated_operation())
    elif scenario == "dependent":
        plan = dependent_plan()
        operations = [
            _aion_operation(
                "dependent-plan-001",
                "execute_dependent_plan",
                {"plan": plan.model_dump(mode="json")},
            ),
        ]
    elif scenario == "expensive":
        plan = ResearchPlan(
            objective="Perform an educational simulated operation.",
            research_questions=[EXPENSIVE_QUESTION],
            steps=[
                ResearchStep(
                    action="analyse",
                    description="Synthetic fixture only.",
                    expected_output="Fixture output.",
                )
            ],
            evidence_requirements=[],
            limitations=["No actual model or external agent is invoked."],
        )
        operations = [_simulated_operation()]
    else:
        raise ValueError(f"no executable plan fixture for {scenario}")
    if isinstance(plan, ExecutableResearchPlan):
        plan_json = plan.model_dump(mode="json")
    else:
        plan_json = plan.model_dump(mode="json")
    return plan_json, operations


def build_graph(checkpointer: Any, metrics: dict[str, Any]):
    graph = StateGraph(InterventionState)

    def enter(name: str) -> None:
        metrics["node_entries"][name] = metrics["node_entries"].get(name, 0) + 1

    def interpret(state: InterventionState):
        enter("interpret_question")
        scenario = state["scenario"]
        if scenario == "unsupported":
            requirement = clarification_example.ResearchRequirement(
                requirement_id="unsupported-001",
                operation="calculate_variance",
                origin="unsupported",
                supported=False,
                satisfied=False,
                limitation="The selected executable-action interface has no variance action.",
            )
            return {
                "requirement": requirement.model_dump(mode="json"),
                "status": "unsupported_operation",
                "result_text": requirement.limitation,
                "completed_stages": ["unsupported"],
                "execution_count": 1,
            }
        if scenario == "evidence":
            requirement = clarification_example.ResearchRequirement(
                requirement_id="evidence-001",
                operation="search_scholarly_literature",
                origin="explicit",
                supported=True,
                branch="scholarly",
                limitation="No retrieval provider is configured in this fixture.",
            )
            analysis = QuestionAnalysis(
                topic="research-system comparison",
                intent="comparison",
                complexity="high",
                requires_external_evidence=True,
                rationale="This question requires external empirical evidence.",
            )
            return {
                "analysis": analysis.model_dump(mode="json"),
                "requirement": requirement.model_dump(mode="json"),
                "status": "retrieval_required",
                "result_text": f"External evidence operation {requirement.operation} is required; {requirement.limitation}",
                "completed_stages": ["evidence_boundary"],
                "execution_count": 1,
            }
        if scenario == "hard_block":
            return {
                "status": "hard_budget_blocked",
                "result_text": "Known 18,000-token estimate exceeds the 15,000-token hard budget.",
                "completed_stages": ["known_hard_block"],
                "execution_count": 1,
            }
        missing = ["total_predictions"] if scenario in {"accuracy", "combined"} else []
        objective = "Calculate a deterministic result from the supplied inputs."
        analysis = QuestionAnalysis.model_validate(
            {
                "topic": "fixture operation",
                "intent": "calculation" if scenario != "expensive" else "investigation",
                "complexity": "low",
                "requires_external_evidence": False,
                "rationale": "The fixed fixture provides the operation and its required input fields.",
            }
        )
        return {
            "objective": objective,
            "analysis": analysis.model_dump(mode="json"),
            "required_inputs": ["total_predictions"]
            if scenario in {"accuracy", "combined"}
            else [],
            "missing_inputs": missing,
            "completed_stages": ["interpret_question"],
            "execution_count": 1,
        }

    def route_after_interpret(state: InterventionState) -> str:
        if state.get("status"):
            return "terminal"
        if state.get("missing_inputs"):
            return "request_clarification"
        return "construct_plan"

    def ask_clarification(state: InterventionState):
        enter("request_clarification")
        response = interrupt(
            {
                "intervention_type": "required_input_clarification",
                "question": state["question"],
                "objective": state["objective"],
                "reason": "Accuracy requires a positive total_predictions value, which was absent.",
                "missing_inputs": state["missing_inputs"],
                "available_inputs": state["available_inputs"],
                "request_identity": "clarification:total_predictions",
            },
            response_schema=AccuracyClarification.model_json_schema(),
        )
        parsed = AccuracyClarification.model_validate({"available": True, **response})
        inputs = state["available_inputs"] | {
            "total_predictions": parsed.total_predictions
        }
        return {
            "available_inputs": inputs,
            "input_provenance": state["input_provenance"]
            | {"total_predictions": "user_clarification"},
            "missing_inputs": [],
            "clarification": parsed.model_dump(mode="json"),
            "completed_stages": ["clarification_accepted"],
            "execution_count": 1,
        }

    def construct_plan(state: InterventionState):
        enter("construct_plan")
        plan_json, operations = _make_plan(state["scenario"], state["available_inputs"])
        profile = state["profile"]
        review = profile == "approval_based" or (
            profile == "guided" and state.get("review_flag", False)
        )
        return {
            "plan": plan_json,
            "plan_version": 1,
            "operations": operations,
            "plan_review_required": review,
            "plan_fingerprint": json.dumps(
                {"plan": plan_json, "operations": operations},
                sort_keys=True,
                separators=(",", ":"),
            ),
            "completed_stages": ["plan_constructed_validated"],
            "execution_count": 1,
        }

    def route_plan(state: InterventionState) -> str:
        return (
            "request_plan_approval"
            if state.get("plan_review_required")
            else "prepare_operation"
        )

    def ask_plan_approval(state: InterventionState):
        enter("request_plan_approval")
        response = interrupt(
            {
                "intervention_type": "research_plan_approval",
                "question": state["question"],
                "objective": state["objective"],
                "reason": "The configured execution profile requires review of this plan.",
                "request_identity": f"plan:v{state['plan_version']}",
                "plan_version": state["plan_version"],
                "plan": state["plan"],
                "operation_sequence": state["operations"],
            },
            response_schema=PlanApproval.model_json_schema(),
        )
        decision = PlanApproval.model_validate(response)
        if decision.plan_version != state["plan_version"]:
            raise ValueError("plan decision version does not match current plan")
        accepted = {
            "decision": decision.decision,
            "plan_version": decision.plan_version,
            "plan_fingerprint": state["plan_fingerprint"],
        }
        return {
            "accepted_plan": accepted,
            "current_decision": accepted,
            "intervention_history": [{"type": "research_plan_approval", **accepted}],
            "status": "plan_rejected"
            if decision.decision == "reject"
            else "plan_approved",
            "completed_stages": ["plan_decision"],
            "execution_count": 1,
        }

    def route_after_plan(state: InterventionState) -> str:
        if state.get("status") == "plan_rejected":
            return "rejected"
        return "prepare_operation"

    def prepare_operation(state: InterventionState):
        enter("prepare_operation")
        if state.get("plan_review_required"):
            accepted = state.get("accepted_plan", {})
            expected = json.dumps(
                {"plan": state["plan"], "operations": state["operations"]},
                sort_keys=True,
                separators=(",", ":"),
            )
            if (
                accepted.get("decision") != "approve"
                or accepted.get("plan_version") != state["plan_version"]
                or accepted.get("plan_fingerprint") != expected
            ):
                return {
                    "status": "plan_approval_mismatch",
                    "result_text": "The approved plan representation no longer matches dispatch.",
                    "completed_stages": ["plan_approval_mismatch"],
                    "execution_count": 1,
                }
        index = state.get("operation_index", 0)
        operation = state["operations"][index]
        estimate = ResourceEstimate.model_validate(operation["estimate"])
        return {
            "current_operation": operation,
            "estimate": estimate.model_dump(mode="json"),
            "completed_stages": [f"prepare:{operation['operation_id']}"],
            "execution_count": 1,
        }

    def assess_resource(state: InterventionState):
        enter("assess_resource_policy")
        operation = state["current_operation"]
        estimate = ResourceEstimate.model_validate(state["estimate"])
        policy = ResourcePolicy.model_validate(state["policy"])
        assessment = resource_example.assess_resource_policy(
            estimate, state["cumulative_usage"], policy
        )
        return {
            "policy_assessment": assessment,
            "remaining_budget": assessment["remaining_budget"],
            "completed_stages": [f"resource_assessed:{operation['operation_id']}"],
            "execution_count": 1,
        }

    def route_resource(state: InterventionState) -> str:
        decision = state["policy_assessment"]["decision"]
        return {
            "autonomous": "execute_operation",
            "approval_required": "request_resource_approval",
            "hard_budget_blocked": "hard_blocked",
            "resource_estimate_required": "estimate_required",
        }[decision]

    def ask_resource_approval(state: InterventionState):
        enter("request_resource_approval")
        operation = ProposedOperation.model_validate(
            {
                "operation_id": state["current_operation"]["operation_id"],
                "kind": state["current_operation"]["kind"],
                "estimate": state["estimate"],
                "inputs": state["current_operation"].get("inputs", {}),
                "fixture_result": state["current_operation"].get("fixture_result"),
                "fixture_actual": state["current_operation"].get("fixture_actual"),
            }
        )
        response = interrupt(
            {
                "intervention_type": "resource_operation_approval",
                "question": state["question"],
                "objective": state["objective"],
                "reason": state["policy_assessment"]["approval_reasons"],
                "request_identity": f"resource:{operation.operation_id}",
                "operation": operation.model_dump(mode="json"),
                "resource_estimate": state["estimate"],
                "remaining_budget": state["remaining_budget"],
                "policy": state["policy"],
            },
            response_schema=ResourceApproval.model_json_schema(),
        )
        decision = ResourceApproval.model_validate(response)
        expected_operation = resource_example.operation_fingerprint(operation)
        expected_estimate = resource_example.estimate_fingerprint(state["estimate"])
        if (
            decision.operation_id != operation.operation_id
            or decision.operation_fingerprint != expected_operation
            or decision.estimate_fingerprint != expected_estimate
        ):
            raise ValueError(
                "resource approval does not match the pending operation and estimate"
            )
        accepted = decision.model_dump(mode="json")
        return {
            "current_decision": accepted,
            "intervention_history": [
                {"type": "resource_operation_approval", **accepted}
            ],
            "status": "resource_rejected"
            if decision.decision == "reject"
            else "resource_approved",
            "completed_stages": [f"resource_decision:{operation.operation_id}"],
            "execution_count": 1,
        }

    def route_after_resource(state: InterventionState) -> str:
        return (
            "resource_rejected"
            if state.get("status") == "resource_rejected"
            else "execute_operation"
        )

    def execute_operation(state: InterventionState):
        enter("execute_operation")
        operation = state["current_operation"]
        if operation["kind"] == "simulated_hosted_model":
            metrics["operation_attempts"] += 1
            metrics["simulated_dispatches"] += 1
            actual = operation["fixture_actual"]
            result = operation["fixture_result"]
            measurement = {
                "model_invocations": actual["model_calls"],
                "tool_requests": 0,
                "http_requests": actual["external_requests"],
                "input_tokens": actual["total_tokens"],
                "output_tokens": 0,
                "elapsed_ms": actual["duration_seconds"] * 1000,
                "cost_minor_units": actual["cost_minor_units"],
                "origin": "deterministic_fixture",
            }
        else:
            metrics["aion_dispatches"] += 1
            if operation["action"] == "execute_dependent_plan":
                executable = ExecutableResearchPlan.model_validate_json(
                    json.dumps(operation["inputs"]["plan"])
                )
            else:
                action = operation["action"]
                raw = operation["inputs"]
                if action == "calculate_mean":
                    inputs: Any = MeanInputs(values=tuple(raw["values"]))
                elif action == "calculate_accuracy":
                    inputs = AccuracyInputs.model_validate(raw)
                else:
                    inputs = PercentageChangeInputs.model_validate(raw)
                executable = ExecutableResearchPlan(
                    plan_id=f"dispatch-{operation['operation_id']}",
                    objective=state["objective"],
                    steps=(
                        ExecutableStep(
                            step_id=operation["operation_id"],
                            action=action,
                            description=action,
                            inputs=inputs,
                            expected_output_type="numerical_result",
                        ),
                    ),
                )
            metrics["operation_attempts"] += len(executable.steps)

            def numerical_handler(
                step: Any, inputs: Any, context: Any
            ) -> ActionOutcome:
                del step, context
                if inputs.__class__ is MeanInputs:
                    value = calculate_mean.invoke({"values": list(inputs.values)})
                elif inputs.__class__ is AccuracyInputs:
                    value = calculate_accuracy.invoke(
                        {
                            "correct_predictions": inputs.correct_predictions,
                            "total_predictions": inputs.total_predictions,
                        }
                    )
                elif inputs.__class__ is PercentageChangeInputs:
                    value = calculate_percentage_change.invoke(
                        {"old_value": inputs.old_value, "new_value": inputs.new_value}
                    )
                else:
                    raise ValueError(
                        f"unsupported numerical input type: {type(inputs)!r}"
                    )
                return ActionOutcome(
                    output=NumericalResultOutput(
                        output_type="numerical_result", value=value
                    ),
                    resources=resource_example.StepResourceMeasurements(
                        model_invocations=0,
                        tool_requests=1,
                        http_requests=0,
                        input_tokens=0,
                        output_tokens=0,
                    ),
                )

            handlers = {
                "calculate_mean": numerical_handler,
                "calculate_accuracy": numerical_handler,
                "calculate_percentage_change": numerical_handler,
            }
            result_obj = ResearchPlanExecutor(handlers).invoke(
                executable, run_id=operation["operation_id"]
            )
            step_results = [
                {"operation_id": item.step_id, "value": item.numerical_value}
                for item in result_obj.output_summaries
            ]
            result = (
                step_results[0]["value"]
                if len(step_results) == 1
                else [item["value"] for item in step_results]
            )
            measurement = result_obj.resources.model_dump(mode="json") | {
                "origin": "aion_executor"
            }
        record = {
            "operation_id": operation["operation_id"],
            "result": result,
            "step_results": step_results
            if operation["kind"] == "aion_numerical"
            else [],
            "kind": operation["kind"],
            "measurement": measurement,
            "estimate": state["estimate"],
        }
        return {
            "current_result": record,
            "completed_stages": [f"executed:{operation['operation_id']}"],
            "execution_count": 1,
        }

    def record_outcome(state: InterventionState):
        enter("record_outcome")
        record = state["current_result"]
        if record["kind"] == "simulated_hosted_model":
            actual = record["measurement"]
            usage = {
                "model_calls": actual["model_invocations"],
                "total_tokens": actual["input_tokens"],
                "external_requests": actual["http_requests"],
                "duration_seconds": actual["elapsed_ms"] / 1000,
                "cost_minor_units": actual["cost_minor_units"],
            }
        else:
            elapsed = record["measurement"].get("action_elapsed_ms")
            usage = {
                "model_calls": record["measurement"].get("model_invocations"),
                "total_tokens": record["measurement"].get("input_tokens"),
                "external_requests": record["measurement"].get("http_requests"),
                "duration_seconds": None if elapsed is None else elapsed / 1000,
                "cost_minor_units": 0,
            }
        cumulative = state["cumulative_usage"]
        for key, value in usage.items():
            cumulative[key] = resource_example._sum_known(cumulative.get(key), value)
        index = state["operation_index"] + 1
        results = record.get("step_results") or [
            {"operation_id": record["operation_id"], "value": record["result"]}
        ]
        return {
            "execution_records": [record],
            "results": results,
            "cumulative_usage": cumulative,
            "remaining_budget": resource_example.remaining_budget(
                cumulative, ResourcePolicy.model_validate(state["policy"])
            ),
            "operation_index": index,
            "completed_stages": [f"recorded:{record['operation_id']}"],
            "execution_count": 1,
        }

    def after_record(state: InterventionState) -> str:
        return (
            "prepare_operation"
            if state["operation_index"] < len(state["operations"])
            else "finalise_result"
        )

    def terminal(name: str, status: str, text: str):
        def node(state: InterventionState):
            enter(name)
            return {
                "status": status,
                "result_text": text,
                "completed_stages": [status],
                "execution_count": 1,
            }

        return node

    def finalise(state: InterventionState):
        enter("finalise_result")
        return {
            "status": "completed",
            "result_text": "All admitted operations completed.",
            "completed_stages": ["finalised"],
            "execution_count": 1,
        }

    for name, node in (
        ("interpret_question", interpret),
        ("request_clarification", ask_clarification),
        ("construct_plan", construct_plan),
        ("request_plan_approval", ask_plan_approval),
        ("prepare_operation", prepare_operation),
        ("assess_resource_policy", assess_resource),
        ("request_resource_approval", ask_resource_approval),
        ("execute_operation", execute_operation),
        ("record_outcome", record_outcome),
        (
            "plan_rejected",
            terminal(
                "plan_rejected", "plan_rejected", "Plan rejected before execution."
            ),
        ),
        (
            "resource_rejected",
            terminal(
                "resource_rejected",
                "partial_resource_rejected",
                "Earlier operations completed; the current operation was rejected.",
            ),
        ),
        (
            "hard_blocked",
            terminal(
                "hard_blocked",
                "partial_budget_exhausted",
                "Operation blocked by a hard resource limit.",
            ),
        ),
        (
            "estimate_required",
            terminal(
                "estimate_required",
                "resource_estimate_required",
                "Unknown hard-constrained usage prevents admission.",
            ),
        ),
        ("finalise_result", finalise),
    ):
        graph.add_node(name, node)
    graph.add_edge(START, "interpret_question")
    graph.add_conditional_edges(
        "interpret_question",
        route_after_interpret,
        {
            "terminal": END,
            "request_clarification": "request_clarification",
            "construct_plan": "construct_plan",
        },
    )
    graph.add_edge("request_clarification", "construct_plan")
    graph.add_conditional_edges(
        "construct_plan",
        route_plan,
        {
            "request_plan_approval": "request_plan_approval",
            "prepare_operation": "prepare_operation",
        },
    )
    graph.add_conditional_edges(
        "request_plan_approval",
        route_after_plan,
        {"rejected": "plan_rejected", "prepare_operation": "prepare_operation"},
    )
    graph.add_edge("prepare_operation", "assess_resource_policy")
    graph.add_conditional_edges(
        "assess_resource_policy",
        route_resource,
        {
            "execute_operation": "execute_operation",
            "request_resource_approval": "request_resource_approval",
            "hard_blocked": "hard_blocked",
            "estimate_required": "estimate_required",
        },
    )
    graph.add_conditional_edges(
        "request_resource_approval",
        route_after_resource,
        {
            "resource_rejected": "resource_rejected",
            "execute_operation": "execute_operation",
        },
    )
    graph.add_edge("execute_operation", "record_outcome")
    graph.add_conditional_edges(
        "record_outcome",
        after_record,
        {
            "prepare_operation": "prepare_operation",
            "finalise_result": "finalise_result",
        },
    )
    for terminal_name in (
        "plan_rejected",
        "resource_rejected",
        "hard_blocked",
        "estimate_required",
        "finalise_result",
    ):
        graph.add_edge(terminal_name, END)
    return graph.compile(checkpointer=checkpointer)


def new_metrics() -> dict[str, Any]:
    return {
        "node_entries": {},
        "operation_attempts": 0,
        "aion_dispatches": 0,
        "simulated_dispatches": 0,
        "visible_requests": {"clarification": 0, "plan": 0, "resource": 0},
    }


def _pending(snapshot: Any) -> list[Any]:
    return [item for task in snapshot.tasks for item in task.interrupts]


def drive(
    graph: Any,
    config: dict[str, Any],
    metrics: dict[str, Any],
    *,
    resource_decision: str = "approve",
) -> dict[str, Any]:
    accepted = []
    seen_ids: set[str] = set()
    while True:
        snapshot = graph.get_state(config)
        pending = _pending(snapshot)
        if not pending:
            break
        item = pending[0]
        kind = item.value["intervention_type"]
        if item.id not in seen_ids:
            bucket = {
                "required_input_clarification": "clarification",
                "research_plan_approval": "plan",
                "resource_operation_approval": "resource",
            }[kind]
            metrics["visible_requests"][bucket] += 1
            seen_ids.add(item.id)
        value = item.value
        if kind == "required_input_clarification":
            response = {"total_predictions": 100}
        elif kind == "research_plan_approval":
            response = {"decision": "approve", "plan_version": value["plan_version"]}
        else:
            operation = ProposedOperation.model_validate(value["operation"])
            response = {
                "decision": resource_decision,
                "operation_id": operation.operation_id,
                "operation_fingerprint": resource_example.operation_fingerprint(
                    operation
                ),
                "estimate_fingerprint": resource_example.estimate_fingerprint(
                    value["resource_estimate"]
                ),
            }
        # Reject wrong stage/identity before graph invocation.
        latest = graph.get_state(config)
        current = _pending(latest)
        if (
            len(current) != 1
            or current[0].id != item.id
            or current[0].value["intervention_type"] != kind
        ):
            raise ValueError("pending intervention changed before response submission")
        if (
            kind == "research_plan_approval"
            and response["plan_version"] != latest.values["plan_version"]
        ):
            raise ValueError("plan decision references a stale plan version")
        if kind == "resource_operation_approval":
            op = latest.values["current_operation"]
            if response["operation_id"] != op["operation_id"]:
                raise ValueError("resource response references a different operation")
        accepted.append({"type": kind, "id": item.id, "response": response})
        graph.invoke(Command(resume={item.id: response}), config)
    final = graph.get_state(config)
    return {"snapshot": final, "accepted": accepted}


def run_profile(
    scenario: str, profile: str, *, resource_decision: str = "approve"
) -> dict[str, Any]:
    metrics = new_metrics()
    graph = build_graph(InMemorySaver(), metrics)
    config = {
        "configurable": {"thread_id": f"81d-{scenario}-{profile}-{resource_decision}"}
    }
    graph.invoke(initial_state(scenario, profile), config)
    driven = drive(graph, config, metrics, resource_decision=resource_decision)
    snapshot = driven["snapshot"]
    return {
        "state": snapshot.values,
        "metrics": metrics,
        "accepted": driven["accepted"],
        "pending": bool(snapshot.next),
        "checkpoint_id": snapshot.config["configurable"].get("checkpoint_id"),
    }


def _worker(role: str, db: str) -> dict[str, Any]:
    metrics = new_metrics()
    with SqliteSaver.from_conn_string(db) as saver:
        graph = build_graph(saver, metrics)
        config = {"configurable": {"thread_id": "81d-durable-combined"}}
        if role == "A":
            graph.invoke(initial_state("combined", "approval_based"), config)
            restored_snapshot = None
        else:
            restored_snapshot = graph.get_state(config)
            if role == "B":
                _resume_one(
                    graph,
                    config,
                    metrics,
                    "required_input_clarification",
                    {"total_predictions": 100},
                )
            elif role == "C":
                _resume_one(
                    graph,
                    config,
                    metrics,
                    "research_plan_approval",
                    {"decision": "approve", "plan_version": 1},
                )
            elif role == "D":
                snapshot = graph.get_state(config)
                item = _pending(snapshot)[0]
                op = ProposedOperation.model_validate(item.value["operation"])
                response = {
                    "decision": "approve",
                    "operation_id": op.operation_id,
                    "operation_fingerprint": resource_example.operation_fingerprint(op),
                    "estimate_fingerprint": resource_example.estimate_fingerprint(
                        item.value["resource_estimate"]
                    ),
                }
                _resume_one(
                    graph, config, metrics, "resource_operation_approval", response
                )
        snapshot = graph.get_state(config)
        pending = _pending(snapshot)
        restored_pending = (
            _pending(restored_snapshot) if restored_snapshot is not None else []
        )
        return {
            "role": role,
            "pid": os.getpid(),
            "returncode": 0,
            "checkpoint_id": snapshot.config["configurable"].get("checkpoint_id"),
            "restored_checkpoint_id": restored_snapshot.config["configurable"].get(
                "checkpoint_id"
            )
            if restored_snapshot
            else None,
            "restored_interrupt_id": restored_pending[0].id
            if restored_pending
            else None,
            "restored_interrupt": restored_pending[0].value
            if restored_pending
            else None,
            "restored_schema": restored_pending[0].response_schema
            if restored_pending
            else None,
            "restored_values": restored_snapshot.values if restored_snapshot else None,
            "status": snapshot.values.get("status"),
            "values": snapshot.values,
            "interrupt": pending[0].value if pending else None,
            "interrupt_id": pending[0].id if pending else None,
            "schema": pending[0].response_schema if pending else None,
            "metrics": metrics,
        }


def _resume_one(
    graph: Any,
    config: dict[str, Any],
    metrics: dict[str, Any],
    expected: str,
    response: dict[str, Any],
) -> None:
    snapshot = graph.get_state(config)
    pending = _pending(snapshot)
    if len(pending) != 1 or pending[0].value["intervention_type"] != expected:
        raise ValueError(f"expected pending {expected}, observed {len(pending)}")
    item = pending[0]
    if (
        expected == "research_plan_approval"
        and response.get("plan_version") != snapshot.values["plan_version"]
    ):
        raise ValueError("stale plan version")
    if expected == "resource_operation_approval":
        op = ProposedOperation.model_validate(item.value["operation"])
        if response.get("operation_id") != op.operation_id:
            raise ValueError("wrong operation identity")
    graph.invoke(Command(resume={item.id: response}), config)


def _run_worker_process(role: str, database: str) -> dict[str, Any]:
    completed = subprocess.run(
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
    if completed.returncode != 0:
        raise RuntimeError(
            f"worker {role} failed ({completed.returncode}): {completed.stderr}"
        )
    line = next(
        (
            item
            for item in completed.stdout.splitlines()
            if item.startswith(RESULT_PREFIX)
        ),
        None,
    )
    if line is None:
        raise RuntimeError(
            f"worker {role} returned malformed output: {completed.stdout!r}"
        )
    payload = json.loads(line[len(RESULT_PREFIX) :])
    payload["returncode"] = completed.returncode
    return payload


def run_durable() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="aion-81d-") as directory:
        database = str(Path(directory) / "approval.sqlite")
        workers = [_run_worker_process(role, database) for role in "ABCD"]
        by_role = {item["role"]: item for item in workers}
        report = {
            "workers": workers,
            "checkpoint_ids": [by_role[role]["checkpoint_id"] for role in "ABCD"],
            "interrupt_ids": [by_role[role]["interrupt_id"] for role in "ABC"],
            "all_exit_zero": all(worker["returncode"] == 0 for worker in workers),
            "a_to_b_checkpoint_preserved": by_role["A"]["checkpoint_id"]
            == by_role["B"]["restored_checkpoint_id"],
            "a_to_b_clarification_preserved": by_role["A"]["interrupt_id"]
            == by_role["B"]["restored_interrupt_id"]
            and by_role["A"]["interrupt"] == by_role["B"]["restored_interrupt"],
            "a_to_b_schema_preserved": by_role["A"]["schema"]
            == by_role["B"]["restored_schema"],
            "b_to_c_checkpoint_preserved": by_role["B"]["checkpoint_id"]
            == by_role["C"]["restored_checkpoint_id"],
            "b_to_c_plan_preserved": by_role["B"]["interrupt_id"]
            == by_role["C"]["restored_interrupt_id"]
            and by_role["B"]["interrupt"] == by_role["C"]["restored_interrupt"],
            "b_to_c_schema_preserved": by_role["B"]["schema"]
            == by_role["C"]["restored_schema"],
            "c_to_d_checkpoint_preserved": by_role["C"]["checkpoint_id"]
            == by_role["D"]["restored_checkpoint_id"],
            "c_to_d_resource_preserved": by_role["C"]["interrupt_id"]
            == by_role["D"]["restored_interrupt_id"]
            and by_role["C"]["interrupt"] == by_role["D"]["restored_interrupt"],
            "c_to_d_schema_preserved": by_role["C"]["schema"]
            == by_role["D"]["restored_schema"],
            "numeric_result_preserved_c_to_d": by_role["C"]["values"]["results"]
            == by_role["D"]["restored_values"]["results"],
            "final_status": by_role["D"]["status"],
            "final_results": by_role["D"]["values"].get("results"),
            "aion_dispatches": sum(
                worker["metrics"]["aion_dispatches"] for worker in workers
            ),
            "simulated_dispatches": sum(
                worker["metrics"]["simulated_dispatches"] for worker in workers
            ),
        }
    report["database_removed"] = not Path(directory).exists()
    return report


def _visible_counts(result: dict[str, Any]) -> dict[str, int]:
    return result["metrics"]["visible_requests"]


def run_experiment() -> dict[str, Any]:
    matched: dict[str, dict[str, dict[str, Any]]] = {}
    for scenario in ("mean", "accuracy", "dependent", "expensive"):
        matched[scenario] = {
            profile: run_profile(scenario, profile) for profile in PROFILES
        }
    combined_approved = run_profile("combined", "approval_based")
    combined_rejected = run_profile(
        "combined", "approval_based", resource_decision="reject"
    )
    approved_state = combined_approved["state"]
    accepted_plan = approved_state["accepted_plan"]
    original_plan_representation = json.dumps(
        {"plan": approved_state["plan"], "operations": approved_state["operations"]},
        sort_keys=True,
        separators=(",", ":"),
    )
    changed_plan = dict(approved_state["plan"])
    changed_plan["objective"] = "Changed after review."
    changed_plan_representation = json.dumps(
        {"plan": changed_plan, "operations": approved_state["operations"]},
        sort_keys=True,
        separators=(",", ":"),
    )
    resource_decision = next(
        {key: value for key, value in item.items() if key != "type"}
        for item in approved_state["intervention_history"]
        if item["type"] == "resource_operation_approval"
    )
    approved_operation = ProposedOperation.model_validate(
        {
            "operation_id": approved_state["current_operation"]["operation_id"],
            "kind": approved_state["current_operation"]["kind"],
            "estimate": approved_state["estimate"],
            "inputs": approved_state["current_operation"].get("inputs", {}),
            "fixture_result": approved_state["current_operation"].get("fixture_result"),
            "fixture_actual": approved_state["current_operation"].get("fixture_actual"),
        }
    )
    approved_estimate = ResourceEstimate.model_validate(approved_state["estimate"])
    changed_estimate = approved_estimate.model_copy(
        update={"estimated_total_tokens": 9_000}
    )
    changed_operation = approved_operation.model_copy(
        update={"inputs": {"fixture_notice": "changed after approval"}}
    )
    hard = {profile: run_profile("hard_block", profile) for profile in PROFILES}
    unsupported = run_profile("unsupported", "autonomous")
    evidence = run_profile("evidence", "autonomous")

    table = []
    for scenario, by_profile in matched.items():
        for profile, result in by_profile.items():
            state = result["state"]
            table.append(
                {
                    "scenario": scenario,
                    "profile": profile,
                    **_visible_counts(result),
                    "total_requests": sum(_visible_counts(result).values()),
                    "accepted_responses": len(result["accepted"]),
                    "operation_attempts": result["metrics"]["operation_attempts"],
                    "completed_operations": sum(
                        len(record.get("step_results", [])) or 1
                        for record in state.get("execution_records", [])
                    ),
                    "status": state.get("status"),
                    "results": state.get("results", []),
                    "estimates": [
                        operation["estimate"]
                        for operation in state.get("operations", [])
                    ],
                    "actual_measurements": [
                        record["measurement"]
                        for record in state.get("execution_records", [])
                    ],
                }
            )

    numerical_equal = {
        scenario: len(
            {
                json.dumps(result["state"].get("results", []), sort_keys=True)
                for result in by_profile.values()
            }
        )
        == 1
        for scenario, by_profile in matched.items()
        if scenario != "expensive"
    }
    return {
        "matched_profiles": matched,
        "comparison_table": table,
        "numerical_results_equal": numerical_equal,
        "combined_approved": combined_approved,
        "combined_rejected": combined_rejected,
        "approval_consistency": {
            "plan_matches_approval": accepted_plan["plan_fingerprint"]
            == original_plan_representation,
            "changed_plan_rejected": accepted_plan["plan_fingerprint"]
            != changed_plan_representation,
            "operation_matches_approval": resource_example.approval_matches(
                resource_decision, approved_operation, approved_estimate
            ),
            "changed_operation_rejected": not resource_example.approval_matches(
                resource_decision, changed_operation, approved_estimate
            ),
            "changed_estimate_rejected": not resource_example.approval_matches(
                resource_decision, approved_operation, changed_estimate
            ),
        },
        "hard_controls": {
            profile: {
                "status": result["state"].get("status"),
                "requests": _visible_counts(result),
                "dispatches": result["metrics"]["operation_attempts"],
            }
            for profile, result in hard.items()
        },
        "unsupported": {
            "status": unsupported["state"].get("status"),
            "requests": _visible_counts(unsupported),
            "dispatches": unsupported["metrics"]["operation_attempts"],
        },
        "evidence": {
            "status": evidence["state"].get("status"),
            "requests": _visible_counts(evidence),
            "dispatches": evidence["metrics"]["operation_attempts"],
        },
        "durable": run_durable(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=tuple("ABCD"))
    parser.add_argument("--database")
    args = parser.parse_args()
    if args.worker:
        print(
            RESULT_PREFIX + json.dumps(_worker(args.worker, args.database), default=str)
        )
        return
    result = run_experiment()
    print("=== Conditional human intervention experiment ===")
    combined = {
        name: {
            "status": value["state"].get("status"),
            "visible_requests": value["metrics"]["visible_requests"],
            "accepted_decisions": [item["type"] for item in value["accepted"]],
            "results": value["state"].get("results", []),
            "execution_records": value["state"].get("execution_records", []),
            "simulated_dispatches": value["metrics"]["simulated_dispatches"],
            "remaining_budget": value["state"].get("remaining_budget"),
        }
        for name, value in (
            ("approved", result["combined_approved"]),
            ("resource_rejected", result["combined_rejected"]),
        )
    }
    print(
        json.dumps(
            {
                "comparison_table": result["comparison_table"],
                "numerical_results_equal": result["numerical_results_equal"],
                "approval_consistency": result["approval_consistency"],
                "combined_workflow": combined,
                "hard_controls": result["hard_controls"],
                "unsupported": result["unsupported"],
                "evidence": result["evidence"],
                "durable": result["durable"],
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
