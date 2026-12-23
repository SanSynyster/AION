"""Human-guided approval of validated AION research plans."""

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
    StrictInt,
    ValidationError,
    model_validator,
)

from aion.plan_executor import (
    ActionOutcome,
    NumericalResultOutput,
    ResearchPlanExecutor,
    StepResourceMeasurements,
)
from aion.planning import is_evidence_routing_consistent
from aion.research_plans import (
    ExecutableResearchPlan,
    ExecutableStep,
    MeanInputs,
    OutputReference,
    PercentageChangeInputs,
    SearchInputs,
    assess_high_level_plan,
)
from aion.schemas import QuestionAnalysis, ResearchPlan, ResearchStep
from aion.tools import calculate_mean, calculate_percentage_change

NUMERICAL_QUESTION = (
    "Calculate the mean of 70%, 80% and 90%, then calculate the relative "
    "percentage improvement from that mean to 92%."
)
EVIDENCE_QUESTION = (
    "How do multi-agent AI systems compare with single-agent systems in research "
    "accuracy and computational efficiency?"
)


class PlanDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    decision: Literal["approve", "reject", "revise"]
    plan_version: StrictInt = Field(ge=1)
    revision_note: str | None = None

    @model_validator(mode="after")
    def revision_note_required(self):
        if self.decision == "revise" and not (self.revision_note or "").strip():
            raise ValueError("revision requires a nonempty revision_note")
        return self


class ApprovalState(TypedDict, total=False):
    question: str
    scenario: str
    analysis: dict[str, Any]
    objective: str
    current_plan: dict[str, Any]
    plan_version: int
    plan_versions: Annotated[list[dict[str, Any]], operator.add]
    decision: dict[str, Any]
    decision_history: Annotated[list[dict[str, Any]], operator.add]
    revision_count: int
    validation: dict[str, Any]
    execution: dict[str, Any]
    execution_status: str
    output: str
    completed_stages: Annotated[list[str], operator.add]
    execution_count: Annotated[int, operator.add]


class Metrics(TypedDict):
    node_entries: dict[str, int]
    numerical_attempts: int
    numerical_completed: int
    operation_inputs: list[dict[str, Any]]


def fresh_metrics() -> Metrics:
    return {
        "node_entries": {},
        "numerical_attempts": 0,
        "numerical_completed": 0,
        "operation_inputs": [],
    }


def _enter(metrics: Metrics, node: str) -> None:
    metrics["node_entries"][node] = metrics["node_entries"].get(node, 0) + 1


def _step(step_id: str, action: str, description: str, inputs: Any) -> ExecutableStep:
    outputs = {
        "calculate_mean": "numerical_result",
        "calculate_percentage_change": "numerical_result",
        "search_scholarly_literature": "candidate_sources",
        "generate_structured_claims": "claim_generation_result",
    }
    return ExecutableStep(
        step_id=step_id,
        action=action,
        description=description,
        inputs=inputs,
        expected_output_type=outputs[action],
    )


def numerical_plans(version: int = 1, revision_note: str | None = None):
    objective = "Calculate a mean, then the relative percentage improvement to 92%."
    high = ResearchPlan(
        objective=objective,
        research_questions=[NUMERICAL_QUESTION],
        steps=[
            ResearchStep(
                action="calculate",
                description="Calculate the arithmetic mean of 70%, 80% and 90%.",
                expected_output="The calculated mean percentage.",
            ),
            ResearchStep(
                action="calculate",
                description="Calculate relative percentage improvement from the mean to 92%.",
                expected_output="Relative percentage change from the calculated mean.",
            ),
        ],
        evidence_requirements=[],
        limitations=["Deterministic arithmetic only; no external evidence required."],
    )
    mean = _step(
        "mean",
        "calculate_mean",
        "Calculate the mean of the three supplied percentages.",
        MeanInputs(values=(70.0, 80.0, 90.0)),
    )
    improvement = _step(
        "improvement",
        "calculate_percentage_change",
        "Use the actual mean result as old_value and 92 as new_value.",
        PercentageChangeInputs(
            old_value=OutputReference(
                step_id="mean", output_type="numerical_result", selection="first_result"
            ),
            new_value=92.0,
        ),
    ).model_copy(update={"dependencies": ("mean",)})
    executable = ExecutableResearchPlan(
        plan_id=f"numerical-plan-v{version}",
        objective=objective,
        steps=(mean, improvement),
        limitations=("No external evidence or model inference is used.",),
        high_level_plan=high,
    )
    return high, executable, objective, revision_note


def evidence_plans(version: int = 1, revision_note: str | None = None):
    objective = "Compare multi-agent and single-agent research systems on accuracy and efficiency."
    method = (
        "Assess methodological comparability between multi-agent and single-agent studies."
        if revision_note
        else "Record study methods and assess whether compared results are methodologically comparable."
    )
    high = ResearchPlan(
        objective=objective,
        research_questions=[
            "How is research accuracy evaluated?",
            "How is computational efficiency evaluated?",
        ],
        steps=[
            ResearchStep(
                action="retrieve",
                description="Retrieve peer-reviewed comparative studies for both system types.",
                expected_output="Candidate scholarly sources and study metadata.",
            ),
            ResearchStep(
                action="analyse",
                description=method,
                expected_output="A structured comparison of methods and reported metrics.",
            ),
            ResearchStep(
                action="synthesise",
                description="Summarise evidence and limitations without overstating causality.",
                expected_output="An evidence-linked comparative synthesis.",
            ),
        ],
        evidence_requirements=[
            "Peer-reviewed studies",
            "Accuracy and efficiency measures",
        ],
        limitations=["Cross-study methods and workloads may not be comparable."],
    )
    executable = ExecutableResearchPlan(
        plan_id=f"evidence-plan-v{version}",
        objective=objective,
        steps=(
            _step(
                "retrieve",
                "search_scholarly_literature",
                "Retrieve studies reporting both requested comparison dimensions.",
                SearchInputs(
                    query="multi-agent versus single-agent research accuracy computational efficiency",
                    limit=5,
                ),
            ),
        ),
        limitations=(
            "Execution requires an explicitly configured retrieval provider.",
        ),
        high_level_plan=high,
    )
    return high, executable, objective, revision_note


def _json(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json")


def validate_plan(
    plan_data: dict[str, Any], analysis_data: dict[str, Any]
) -> dict[str, Any]:
    try:
        executable = ExecutableResearchPlan.model_validate_json(json.dumps(plan_data))
        analysis = QuestionAnalysis.model_validate(analysis_data)
        high = executable.high_level_plan
        routing_ok = high is None or is_evidence_routing_consistent(analysis, high)
        capability = (
            assess_high_level_plan(high).model_dump(mode="json") if high else None
        )
        if not routing_ok:
            return {
                "valid": False,
                "errors": ["required evidence retrieval is absent"],
                "capability_assessment": capability,
            }
        return {"valid": True, "errors": [], "capability_assessment": capability}
    except ValidationError as exc:
        return {
            "valid": False,
            "errors": [f"{type(exc).__name__}: {exc}"],
            "capability_assessment": None,
        }


def fingerprint(plan: dict[str, Any]) -> str:
    return json.dumps(plan, sort_keys=True, separators=(",", ":"))


def public_decision_fields(decision: dict[str, Any]) -> dict[str, Any]:
    return {
        key: decision.get(key)
        for key in ("decision", "plan_version", "revision_note", "origin")
    }


def approval_matches(decision: dict[str, Any], current_version: int) -> bool:
    try:
        accepted = PlanDecision.model_validate(
            {
                "decision": decision["decision"],
                "plan_version": decision["plan_version"],
                "revision_note": decision.get("revision_note"),
            }
        )
    except ValidationError:
        return False
    return accepted.decision == "approve" and accepted.plan_version == current_version


def approved_representation_matches(
    decision: dict[str, Any], executable_plan: dict[str, Any]
) -> bool:
    return decision.get("reviewed_plan_fingerprint") == fingerprint(executable_plan)


def build_graph(checkpointer: Any, metrics: Metrics):
    def interpret(state: ApprovalState):
        _enter(metrics, "interpret_question")
        numerical = state["scenario"] == "numerical"
        analysis = QuestionAnalysis(
            topic="numerical percentage calculation"
            if numerical
            else "comparative research systems",
            intent="calculation" if numerical else "comparison",
            complexity="low" if numerical else "high",
            requires_external_evidence=not numerical,
            rationale="The question asks for deterministic arithmetic."
            if numerical
            else "The question compares empirical research-system outcomes.",
        )
        return {
            "analysis": _json(analysis),
            "objective": "Answer the numerical question with two dependent calculations."
            if numerical
            else "Compare accuracy and computational efficiency using evidence.",
            "completed_stages": ["interpret_question"],
            "execution_count": 1,
        }

    def construct(state: ApprovalState):
        _enter(metrics, "construct_research_plan")
        builder = (
            numerical_plans if state["scenario"] == "numerical" else evidence_plans
        )
        high, executable, objective, _ = builder(1)
        current = {
            "plan_version": 1,
            "high_level_plan": _json(high),
            "executable_plan": _json(executable),
            "origin": "deterministic educational fixture",
            "approval_status": "pending",
        }
        if state["scenario"] == "invalid":
            current["executable_plan"]["steps"][0]["inputs"] = {}
        return {
            "current_plan": current,
            "plan_version": 1,
            "plan_versions": [current],
            "objective": objective,
            "completed_stages": ["construct_research_plan"],
            "execution_count": 1,
        }

    def validate(state: ApprovalState):
        _enter(metrics, "validate_research_plan")
        result = validate_plan(
            state["current_plan"]["executable_plan"], state["analysis"]
        )
        return {
            "validation": result,
            "completed_stages": ["validate_research_plan"],
            "execution_count": 1,
        }

    def request_decision(state: ApprovalState):
        _enter(metrics, "request_plan_decision")
        plan = state["current_plan"]
        answer = interrupt(
            {
                "kind": "research_plan_approval",
                "question": state["question"],
                "objective": state["objective"],
                "plan_version": state["plan_version"],
                "validated_plan": plan,
                "validation": state["validation"],
                "decisions": ["approve", "reject", "revise"],
                "plan_origin": plan["origin"],
            },
            response_schema=PlanDecision.model_json_schema(),
        )
        decision = PlanDecision.model_validate(answer)
        if decision.plan_version != state["plan_version"]:
            raise ValueError("decision plan_version does not match the reviewed plan")
        record = _json(decision) | {
            "origin": "user_supplied",
            "reviewed_plan_fingerprint": fingerprint(plan["executable_plan"]),
        }
        return {
            "decision": record,
            "decision_history": [record],
            "current_plan": plan | {"approval_status": decision.decision},
            "completed_stages": ["request_plan_decision"],
            "execution_count": 1,
        }

    def revise(state: ApprovalState):
        _enter(metrics, "revise_research_plan")
        count = state.get("revision_count", 0)
        if count >= 1:
            return {
                "execution_status": "revision_limit",
                "completed_stages": ["revision_limit"],
                "execution_count": 1,
            }
        builder = (
            numerical_plans if state["scenario"] == "numerical" else evidence_plans
        )
        high, executable, objective, note = builder(
            2, state["decision"]["revision_note"]
        )
        current = {
            "plan_version": 2,
            "high_level_plan": _json(high),
            "executable_plan": _json(executable),
            "origin": "deterministic revision from user request",
            "revision_note": note,
            "approval_status": "pending",
        }
        valid = validate_plan(current["executable_plan"], state["analysis"])
        return {
            "current_plan": current,
            "plan_version": 2,
            "plan_versions": [current],
            "revision_count": 1,
            "objective": objective,
            "validation": valid,
            "completed_stages": ["revise_research_plan"],
            "execution_count": 1,
        }

    def execute(state: ApprovalState):
        _enter(metrics, "execute_approved_plan")
        plan_data = state["current_plan"]["executable_plan"]
        if not approval_matches(state["decision"], state["plan_version"]):
            return {
                "execution_status": "blocked_no_matching_approval",
                "execution_count": 1,
            }
        if not approved_representation_matches(state["decision"], plan_data):
            return {"execution_status": "blocked_plan_mismatch", "execution_count": 1}
        if state["scenario"] != "numerical":
            return {
                "execution_status": "approved_plan_boundary_only",
                "execution_count": 1,
            }
        plan = ExecutableResearchPlan.model_validate_json(json.dumps(plan_data))
        handlers = {
            "calculate_mean": lambda step, inputs, context: numerical_handler(
                metrics, step, inputs, context, "mean"
            ),
            "calculate_percentage_change": lambda step, inputs, context: (
                numerical_handler(metrics, step, inputs, context, "percentage_change")
            ),
        }
        result = ResearchPlanExecutor(handlers).invoke(
            plan, run_id="approval-experiment"
        )
        return {
            "execution": _json(result),
            "execution_status": result.status,
            "completed_stages": ["execute_approved_plan"],
            "execution_count": 1,
        }

    def finalise(state: ApprovalState):
        _enter(metrics, "finalise_execution")
        results = state["execution"]["output_summaries"]
        values = {item["step_id"]: item["numerical_value"] for item in results}
        mean_value = values["mean"]
        relative = values["improvement"]
        return {
            "output": (
                f"Mean: {mean_value:g}%. Relative percentage improvement to 92%: "
                f"{relative:g}%. This is relative change, not a percentage-point difference."
            ),
            "execution_status": "completed",
            "completed_stages": ["finalise_execution"],
            "execution_count": 1,
        }

    def cancel(state: ApprovalState):
        _enter(metrics, "cancel_research")
        return {
            "execution_status": "cancelled_by_reviewer",
            "completed_stages": ["cancel_research"],
            "execution_count": 1,
        }

    def invalid(state: ApprovalState):
        _enter(metrics, "validation_failure")
        return {
            "execution_status": "invalid_plan",
            "completed_stages": ["validation_failure"],
            "execution_count": 1,
        }

    def route_validation(state):
        return (
            "request_plan_decision"
            if state["validation"]["valid"]
            else "validation_failure"
        )

    def route_decision(state):
        decision = state["decision"]["decision"]
        if decision == "approve":
            return "execute_approved_plan"
        if decision == "reject":
            return "cancel_research"
        return "revise_research_plan"

    def route_execution(state):
        return (
            "finalise_execution"
            if state.get("execution_status") == "completed"
            else END
        )

    graph = StateGraph(ApprovalState)
    for name, node in (
        ("interpret_question", interpret),
        ("construct_research_plan", construct),
        ("validate_research_plan", validate),
        ("request_plan_decision", request_decision),
        ("revise_research_plan", revise),
        ("execute_approved_plan", execute),
        ("finalise_execution", finalise),
        ("cancel_research", cancel),
        ("validation_failure", invalid),
    ):
        graph.add_node(name, node)
    graph.add_edge(START, "interpret_question")
    graph.add_edge("interpret_question", "construct_research_plan")
    graph.add_edge("construct_research_plan", "validate_research_plan")
    graph.add_conditional_edges("validate_research_plan", route_validation)
    graph.add_conditional_edges("request_plan_decision", route_decision)
    graph.add_conditional_edges(
        "revise_research_plan",
        lambda s: (
            "validate_research_plan"
            if s.get("execution_status") != "revision_limit"
            else END
        ),
    )
    graph.add_conditional_edges("execute_approved_plan", route_execution)
    graph.add_edge("finalise_execution", END)
    graph.add_edge("cancel_research", END)
    graph.add_edge("validation_failure", END)
    return graph.compile(checkpointer=checkpointer)


def numerical_handler(
    metrics: Metrics, step: Any, inputs: Any, context: Any, kind: str
):
    metrics["numerical_attempts"] += 1
    metrics["operation_inputs"].append(
        {"step_id": step.step_id, "inputs": inputs.model_dump(mode="json")}
    )
    if kind == "mean":
        value = calculate_mean.invoke({"values": list(inputs.values)})
    else:
        value = calculate_percentage_change.invoke(
            {"old_value": inputs.old_value, "new_value": inputs.new_value}
        )
    metrics["numerical_completed"] += 1
    return ActionOutcome(
        output=NumericalResultOutput(output_type="numerical_result", value=value),
        resources=StepResourceMeasurements(tool_requests=1),
    )


def initial(
    question: str = NUMERICAL_QUESTION, scenario: str = "numerical"
) -> ApprovalState:
    return {
        "question": question,
        "scenario": scenario,
        "completed_stages": [],
        "execution_count": 0,
        "plan_versions": [],
        "decision_history": [],
        "revision_count": 0,
    }


def decide(
    graph: Any, config: dict[str, Any], decision: dict[str, Any]
) -> dict[str, Any]:
    snapshot = graph.get_state(config)
    pending = [interrupt for task in snapshot.tasks for interrupt in task.interrupts]
    if len(pending) != 1:
        return {
            "accepted": False,
            "reason": "no single pending approval",
            "snapshot": snapshot,
        }
    try:
        parsed = PlanDecision.model_validate(decision)
    except ValidationError as exc:
        return {"accepted": False, "reason": type(exc).__name__, "snapshot": snapshot}
    if parsed.plan_version != snapshot.values.get("plan_version"):
        return {
            "accepted": False,
            "reason": "plan_version_mismatch",
            "snapshot": snapshot,
        }
    if parsed.decision == "approve" and not snapshot.values.get("validation", {}).get(
        "valid"
    ):
        return {"accepted": False, "reason": "invalid_plan", "snapshot": snapshot}
    result = graph.invoke(Command(resume={pending[0].id: _json(parsed)}), config)
    return {"accepted": True, "result": result}


def summary(snapshot: Any) -> dict[str, Any]:
    return {
        "values": snapshot.values,
        "next": snapshot.next,
        "checkpoint_id": snapshot.config["configurable"].get("checkpoint_id"),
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


def durable_worker(role: str, db: str) -> dict[str, Any]:
    process_id = os.getpid()
    with SqliteSaver.from_conn_string(db) as saver:
        metrics = fresh_metrics()
        graph = build_graph(saver, metrics)
        config = {"configurable": {"thread_id": "approval-durable-001"}}
        if role == "A":
            graph.invoke(initial(), config)
            snapshot = graph.get_state(config)
            return {
                "role": role,
                "pid": process_id,
                "returncode": 0,
                "suspension": summary(snapshot),
                "node_entries": metrics["node_entries"],
                "operations": metrics["numerical_attempts"],
            }
        restored = graph.get_state(config)
        pending = restored.tasks[0].interrupts[0]
        decision_result = decide(
            graph,
            config,
            {"decision": "approve", "plan_version": 1, "revision_note": None},
        )
        final = graph.get_state(config)
        return {
            "role": role,
            "pid": process_id,
            "returncode": 0,
            "restored": summary(restored),
            "pending_id": pending.id,
            "decision_accepted": decision_result["accepted"],
            "final": summary(final),
            "node_entries": metrics["node_entries"],
            "operations": metrics["numerical_attempts"],
        }


def run_durable() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="aion-81a-") as directory:
        db = str(Path(directory) / "approval.sqlite")
        results = []
        for role in ("A", "B"):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    role,
                    "--database",
                    db,
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode:
                raise RuntimeError(
                    f"worker {role} failed ({proc.returncode}): {proc.stderr}"
                )
            result_line = next(
                line for line in proc.stdout.splitlines() if line.startswith("RESULT:")
            )
            results.append(json.loads(result_line.removeprefix("RESULT:")))
        a, b = results
        report = {
            "workers": results,
            "checkpoint_preserved": a["suspension"]["checkpoint_id"]
            == b["restored"]["checkpoint_id"],
            "interrupt_preserved": a["suspension"]["interrupts"]
            == b["restored"]["interrupts"],
            "plan_representation_preserved": a["suspension"]["values"]["current_plan"]
            == b["restored"]["values"]["current_plan"],
            "decision_schema_preserved": a["suspension"]["interrupts"][0][
                "response_schema"
            ]
            == b["restored"]["interrupts"][0]["response_schema"],
        }
    report["database_removed"] = not Path(directory).exists()
    return report


def run_experiment() -> dict[str, Any]:
    memory = InMemorySaver()
    metrics = fresh_metrics()
    graph = build_graph(memory, metrics)
    config = {"configurable": {"thread_id": "approval-numerical"}}
    graph.invoke(initial(), config)
    suspended = graph.get_state(config)
    approved = decide(
        graph, config, {"decision": "approve", "plan_version": 1, "revision_note": None}
    )
    completed = graph.get_state(config)

    reject_metrics = fresh_metrics()
    reject_graph = build_graph(InMemorySaver(), reject_metrics)
    reject_config = {"configurable": {"thread_id": "approval-reject"}}
    reject_graph.invoke(initial(), reject_config)
    decide(
        reject_graph,
        reject_config,
        {"decision": "reject", "plan_version": 1, "revision_note": None},
    )
    rejected_state = reject_graph.get_state(reject_config)
    approved_after_rejection = graph.get_state(config)

    evidence_metrics = fresh_metrics()
    evidence_graph = build_graph(InMemorySaver(), evidence_metrics)
    evidence_config = {"configurable": {"thread_id": "approval-evidence"}}
    evidence_graph.invoke(initial(EVIDENCE_QUESTION, "evidence"), evidence_config)
    evidence_before = evidence_graph.get_state(evidence_config)
    decide(
        evidence_graph,
        evidence_config,
        {
            "decision": "revise",
            "plan_version": 1,
            "revision_note": "Include explicit assessment of methodological comparability between multi-agent and single-agent studies.",
        },
    )
    evidence_v2 = evidence_graph.get_state(evidence_config)
    mismatch = decide(
        evidence_graph,
        evidence_config,
        {"decision": "approve", "plan_version": 1, "revision_note": None},
    )
    mismatch_unchanged = (
        evidence_graph.get_state(evidence_config).config == evidence_v2.config
    )
    approved_v2 = decide(
        evidence_graph,
        evidence_config,
        {"decision": "approve", "plan_version": 2, "revision_note": None},
    )
    evidence_final = evidence_graph.get_state(evidence_config)

    invalid_metrics = fresh_metrics()
    invalid_graph = build_graph(InMemorySaver(), invalid_metrics)
    invalid_config = {"configurable": {"thread_id": "approval-invalid"}}
    invalid_graph.invoke(initial(EVIDENCE_QUESTION, "invalid"), invalid_config)
    invalid = invalid_graph.get_state(invalid_config)

    revision_metrics = fresh_metrics()
    revision_graph = build_graph(InMemorySaver(), revision_metrics)
    revision_config = {"configurable": {"thread_id": "approval-revision-limit"}}
    revision_graph.invoke(initial(), revision_config)
    decide(
        revision_graph,
        revision_config,
        {
            "decision": "revise",
            "plan_version": 1,
            "revision_note": "Clarify operation input provenance.",
        },
    )
    decide(
        revision_graph,
        revision_config,
        {
            "decision": "revise",
            "plan_version": 2,
            "revision_note": "Request another revision.",
        },
    )
    revision_limited = revision_graph.get_state(revision_config)

    mismatch_exec = completed.values["current_plan"]["executable_plan"] | {
        "objective": "changed after approval"
    }
    execution_consistency = not approved_representation_matches(
        completed.values["decision"], mismatch_exec
    )

    return {
        "numerical_suspension": summary(suspended),
        "numerical_resume_result": {"accepted": approved["accepted"]},
        "numerical_final": summary(completed),
        "numerical_metrics": metrics,
        "rejection": {
            "state": summary(rejected_state),
            "operations": reject_metrics["numerical_attempts"],
            "decision": public_decision_fields(rejected_state.values["decision"]),
            "approved_thread_unchanged": approved_after_rejection.config
            == completed.config,
        },
        "evidence_revision": {
            "initial_version": evidence_before.values.get("plan_version"),
            "revised_version": evidence_v2.values.get("plan_version"),
            "plan_version_history": [
                plan["plan_version"]
                for plan in evidence_v2.values.get("plan_versions", [])
            ],
            "original_plan_preserved": len(evidence_v2.values.get("plan_versions", []))
            >= 2,
            "revalidated": evidence_v2.values.get("validation", {}).get("valid"),
            "revision_suspension_next": evidence_v2.next,
            "revision_approval_status": evidence_v2.values["current_plan"][
                "approval_status"
            ],
            "revision_note": evidence_v2.values["current_plan"].get("revision_note"),
            "approved_v2": approved_v2["accepted"],
            "final_status": evidence_final.values.get("execution_status"),
            "decision_history": [
                public_decision_fields(item)
                for item in evidence_final.values.get("decision_history", [])
            ],
            "research_executed": evidence_metrics["numerical_attempts"],
        },
        "plan_version_mismatch": {
            "accepted": mismatch["accepted"],
            "reason": mismatch["reason"],
            "unchanged": mismatch_unchanged,
        },
        "invalid_plan": {
            "valid": invalid.values.get("validation", {}).get("valid"),
            "status": invalid.values.get("execution_status"),
            "operations": invalid_metrics["numerical_attempts"],
            "pending_interrupts": sum(len(task.interrupts) for task in invalid.tasks),
        },
        "approved_plan_consistency": {
            "changed_representation_matches": not execution_consistency,
            "dispatch_guard_detects_change": execution_consistency,
        },
        "revision_limit": {
            "status": revision_limited.values.get("execution_status"),
            "revision_count": revision_limited.values.get("revision_count"),
            "pending_nodes": revision_limited.next,
            "decisions": [
                public_decision_fields(item)
                for item in revision_limited.values.get("decision_history", [])
            ],
            "operations": revision_metrics["numerical_attempts"],
        },
        "durable_approval": run_durable(),
    }


def console_summary(result: dict[str, Any]) -> dict[str, Any]:
    suspended = result["numerical_suspension"]
    final = result["numerical_final"]["values"]
    execution = final.get("execution", {})
    durable = result["durable_approval"]
    durable_a, durable_b = durable["workers"]
    suspended_values = suspended["values"]
    suspended_interrupt = suspended["interrupts"][0]
    return {
        "numerical_plan_suspension": {
            "checkpoint_id": suspended["checkpoint_id"],
            "interrupt_id": suspended_interrupt["id"],
            "response_schema": suspended_interrupt["response_schema"],
            "question": suspended_values["question"],
            "objective": suspended_values["objective"],
            "plan_version": suspended_values["plan_version"],
            "validation": suspended_values["validation"]["valid"],
            "executable_steps": [
                {
                    "step_id": step["step_id"],
                    "action": step["action"],
                    "inputs": step["inputs"],
                    "dependencies": step["dependencies"],
                }
                for step in suspended_values["current_plan"]["executable_plan"]["steps"]
            ],
            "execution_attempts_before_approval": 0,
        },
        "numerical_approval_and_execution": {
            "approved_version": final["decision"]["plan_version"],
            "status": final["execution_status"],
            "output": final["output"],
            "step_results": execution.get("step_results"),
            "resolved_references": execution.get("resolved_reference_uses"),
            "resources": execution.get("resources"),
            "instrumentation": result["numerical_metrics"],
        },
        "rejection": {
            "status": result["rejection"]["state"]["values"]["execution_status"],
            "decision": result["rejection"]["decision"],
            "numerical_attempts": result["rejection"]["operations"],
            "approved_thread_unchanged": result["rejection"][
                "approved_thread_unchanged"
            ],
        },
        "evidence_revision": result["evidence_revision"],
        "invalid_plan": result["invalid_plan"],
        "plan_version_mismatch": result["plan_version_mismatch"],
        "approved_plan_consistency": result["approved_plan_consistency"],
        "revision_limit": result["revision_limit"],
        "durable_approval": {
            "workers": [
                {key: item[key] for key in ("role", "pid", "returncode")}
                for item in durable["workers"]
            ],
            "checkpoint_preserved": durable["checkpoint_preserved"],
            "interrupt_preserved": durable["interrupt_preserved"],
            "plan_representation_preserved": durable["plan_representation_preserved"],
            "decision_schema_preserved": durable["decision_schema_preserved"],
            "saved_checkpoint": durable_a["suspension"]["checkpoint_id"],
            "restored_checkpoint": durable_b["restored"]["checkpoint_id"],
            "restored_interrupt_id": durable_b["pending_id"],
            "decision_accepted": durable_b["decision_accepted"],
            "final_status": durable_b["final"]["values"].get("execution_status"),
            "final_output": durable_b["final"]["values"].get("output"),
            "worker_operation_attempts": [
                worker["operations"] for worker in durable["workers"]
            ],
            "database_removed": durable["database_removed"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("A", "B"))
    parser.add_argument("--database")
    args = parser.parse_args()
    if args.worker:
        print(
            "RESULT:"
            + json.dumps(durable_worker(args.worker, args.database), default=str)
        )
        return
    result = run_experiment()
    print("=== Human-guided AION research-plan approval ===")
    print(json.dumps(console_summary(result), indent=2, default=str))


if __name__ == "__main__":
    main()
