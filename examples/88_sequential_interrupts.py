"""Explore successive interrupt stages and same-node positional resumes."""

from __future__ import annotations

import importlib.util
import operator
import sys
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

EXAMPLES = str(Path(__file__).resolve().parent)
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)
_spec = importlib.util.spec_from_file_location(
    "aion_80b_contracts", Path(EXAMPLES) / "87_structured_resume_input.py"
)
assert _spec and _spec.loader
_contracts = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _contracts
_spec.loader.exec_module(_contracts)
ResearchClarification = _contracts.ResearchClarification
valid_comparative = _contracts.valid_comparative


class PlanDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    decision: Literal["approve", "reject", "revise"]
    revision_note: str | None

    @model_validator(mode="after")
    def revision_requires_note(self) -> PlanDecision:
        if self.decision == "revise" and not (self.revision_note or "").strip():
            raise ValueError("revision_note must be nonempty when decision is revise")
        return self


class SynthesisPreferences(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    format: Literal["brief", "detailed"]
    include_limitations: bool
    include_methodology: bool


class InteractiveState(TypedDict, total=False):
    question: str
    objective: str
    clarification: dict[str, Any]
    input_origin: str
    plan: dict[str, Any]
    plan_version: int
    plan_decision: dict[str, Any]
    decision_history: Annotated[list[dict[str, Any]], operator.add]
    revision_count: int
    synthetic_findings: dict[str, Any]
    synthesis_preferences: dict[str, Any]
    final_report: dict[str, Any]
    status: str
    completed_stages: Annotated[list[str], operator.add]
    execution_count: Annotated[int, operator.add]


QUESTION = (
    "How do multi-agent AI systems compare with single-agent systems in research "
    "accuracy and computational efficiency?"
)
MAX_REVISIONS = 1


def fresh_metrics() -> dict[str, Any]:
    return {
        "node_entries": {},
        "interrupt_calls": {},
        "interrupt_returns": {},
        "synthetic_research_operations": 0,
        "plan_constructions": 0,
        "plan_revisions": 0,
        "events": [],
    }


def record_entry(metrics: dict[str, Any], name: str) -> None:
    metrics["node_entries"][name] = metrics["node_entries"].get(name, 0) + 1
    metrics["events"].append(f"enter:{name}")


def record_interrupt(metrics: dict[str, Any], name: str) -> None:
    metrics["interrupt_calls"][name] = metrics["interrupt_calls"].get(name, 0) + 1


def record_interrupt_return(metrics: dict[str, Any], name: str) -> None:
    metrics["interrupt_returns"][name] = metrics["interrupt_returns"].get(name, 0) + 1
    metrics["events"].append(f"resume:{name}")


def make_plan(
    clarification: ResearchClarification, version: int, note: str | None = None
):
    plan = {
        "plan_version": version,
        "scope": clarification.research_scope,
        "strategy": clarification.strategy,
        "metrics": list(clarification.comparison_metrics),
        "constraints": {
            "publication_year_from": clarification.publication_year_from,
            "peer_reviewed_only": clarification.peer_reviewed_only,
            "maximum_sources": clarification.maximum_sources,
        },
        "steps": ["Review the requested scope", "Prepare a synthetic research outline"],
        "revision_note": note,
        "fixture_only": True,
    }
    if note:
        plan["steps"].append(f"Address revision request: {note}")
    return plan


def build_primary_graph(saver: InMemorySaver, metrics: dict[str, Any]):
    def prepare_research(state: InteractiveState) -> dict[str, Any]:
        record_entry(metrics, "prepare_research")
        return {
            "objective": f"Clarify and compare the requested research topic: {state['question']}",
            "revision_count": 0,
            "status": "awaiting_clarification",
            "completed_stages": ["prepare_research"],
            "execution_count": 1,
        }

    def request_clarification(state: InteractiveState) -> dict[str, Any]:
        record_entry(metrics, "request_clarification")
        record_interrupt(metrics, "clarification")
        value = interrupt(
            {
                "kind": "research_clarification",
                "question": state["question"],
                "objective": state["objective"],
            },
            response_schema=ResearchClarification,
        )
        record_interrupt_return(metrics, "clarification")
        clarification = ResearchClarification.model_validate(value)
        return {
            "clarification": clarification.model_dump(mode="json"),
            "input_origin": "user_supplied",
            "status": "clarification_accepted",
            "completed_stages": ["request_clarification"],
            "execution_count": 1,
        }

    def construct_plan(state: InteractiveState) -> dict[str, Any]:
        record_entry(metrics, "construct_plan")
        metrics["plan_constructions"] += 1
        clarification = ResearchClarification.model_validate(state["clarification"])
        return {
            "plan": make_plan(clarification, 1),
            "plan_version": 1,
            "status": "awaiting_plan_decision",
            "completed_stages": ["construct_plan"],
            "execution_count": 1,
        }

    def request_plan_decision(state: InteractiveState) -> dict[str, Any]:
        record_entry(metrics, "request_plan_decision")
        record_interrupt(metrics, "plan_decision")
        value = interrupt(
            {
                "kind": "plan_decision",
                "plan_version": state["plan_version"],
                "plan": state["plan"],
                "choices": ["approve", "reject", "revise"],
            },
            response_schema=PlanDecision,
        )
        record_interrupt_return(metrics, "plan_decision")
        decision = PlanDecision.model_validate(value)
        record = {
            "plan_version": state["plan_version"],
            **decision.model_dump(mode="json"),
            "origin": "user_supplied",
        }
        return {
            "plan_decision": decision.model_dump(mode="json"),
            "decision_history": [record],
            "status": f"plan_{decision.decision}",
            "completed_stages": [f"plan_decision_v{state['plan_version']}"],
            "execution_count": 1,
        }

    def route_decision(state: InteractiveState) -> str:
        decision = state["plan_decision"]["decision"]
        if decision == "approve":
            return "execute_synthetic_research"
        if decision == "reject":
            return "cancel_research"
        if state.get("revision_count", 0) >= MAX_REVISIONS:
            return "revision_limit"
        return "revise_plan"

    def revise_plan(state: InteractiveState) -> dict[str, Any]:
        record_entry(metrics, "revise_plan")
        metrics["plan_revisions"] += 1
        clarification = ResearchClarification.model_validate(state["clarification"])
        note = state["plan_decision"]["revision_note"]
        version = state["plan_version"] + 1
        return {
            "plan": make_plan(clarification, version, note),
            "plan_version": version,
            "revision_count": state.get("revision_count", 0) + 1,
            "status": "awaiting_plan_decision",
            "completed_stages": ["revise_plan"],
            "execution_count": 1,
        }

    def execute_synthetic_research(state: InteractiveState) -> dict[str, Any]:
        record_entry(metrics, "execute_synthetic_research")
        metrics["synthetic_research_operations"] += 1
        metrics["events"].append("synthetic-research-operation")
        return {
            "synthetic_findings": {
                "label": "synthetic educational fixture; no retrieval performed",
                "plan_version": state["plan_version"],
                "summary": "A multi-agent setup may distribute subtasks; comparison requires measured evidence.",
            },
            "status": "awaiting_synthesis_preferences",
            "completed_stages": ["execute_synthetic_research"],
            "execution_count": 1,
        }

    def request_synthesis_preferences(state: InteractiveState) -> dict[str, Any]:
        record_entry(metrics, "request_synthesis_preferences")
        record_interrupt(metrics, "synthesis_preferences")
        value = interrupt(
            {
                "kind": "synthesis_preferences",
                "synthetic_findings": state["synthetic_findings"],
            },
            response_schema=SynthesisPreferences,
        )
        record_interrupt_return(metrics, "synthesis_preferences")
        preferences = SynthesisPreferences.model_validate(value)
        return {
            "synthesis_preferences": preferences.model_dump(mode="json"),
            "status": "preferences_accepted",
            "completed_stages": ["request_synthesis_preferences"],
            "execution_count": 1,
        }

    def finalise_report(state: InteractiveState) -> dict[str, Any]:
        record_entry(metrics, "finalise_report")
        return {
            "final_report": {
                "label": "synthetic educational report; not research findings",
                "plan_version": state["plan_version"],
                "format": state["synthesis_preferences"]["format"],
                "include_limitations": state["synthesis_preferences"][
                    "include_limitations"
                ],
                "include_methodology": state["synthesis_preferences"][
                    "include_methodology"
                ],
                "summary": state["synthetic_findings"]["summary"],
            },
            "status": "completed",
            "completed_stages": ["finalise_report"],
            "execution_count": 1,
        }

    def cancel_research(state: InteractiveState) -> dict[str, Any]:
        record_entry(metrics, "cancel_research")
        return {
            "status": "cancelled",
            "completed_stages": ["cancel_research"],
            "execution_count": 1,
        }

    def revision_limit(state: InteractiveState) -> dict[str, Any]:
        record_entry(metrics, "revision_limit")
        return {
            "status": "revision_limit",
            "completed_stages": ["revision_limit"],
            "execution_count": 1,
        }

    builder = StateGraph(InteractiveState)
    nodes = {
        "prepare_research": prepare_research,
        "request_clarification": request_clarification,
        "construct_plan": construct_plan,
        "request_plan_decision": request_plan_decision,
        "revise_plan": revise_plan,
        "execute_synthetic_research": execute_synthetic_research,
        "request_synthesis_preferences": request_synthesis_preferences,
        "finalise_report": finalise_report,
        "cancel_research": cancel_research,
        "revision_limit": revision_limit,
    }
    for name, node in nodes.items():
        builder.add_node(name, node)
    builder.add_edge(START, "prepare_research")
    builder.add_edge("prepare_research", "request_clarification")
    builder.add_edge("request_clarification", "construct_plan")
    builder.add_edge("construct_plan", "request_plan_decision")
    builder.add_conditional_edges(
        "request_plan_decision",
        route_decision,
        {
            "execute_synthetic_research": "execute_synthetic_research",
            "cancel_research": "cancel_research",
            "revise_plan": "revise_plan",
            "revision_limit": "revision_limit",
        },
    )
    builder.add_edge("revise_plan", "request_plan_decision")
    builder.add_edge("execute_synthetic_research", "request_synthesis_preferences")
    builder.add_edge("request_synthesis_preferences", "finalise_report")
    builder.add_edge("finalise_report", END)
    builder.add_edge("cancel_research", END)
    builder.add_edge("revision_limit", END)
    return builder.compile(checkpointer=saver)


def current_interrupt(graph, config):
    snapshot = graph.get_state(config)
    return snapshot.tasks[0].interrupts[0]


def resume_current(graph, config, value):
    item = current_interrupt(graph, config)
    return graph.invoke(Command(resume={item.id: value}), config)


def resume_at_expected_identity(
    graph, config, expected_id: str, value: Any
) -> dict[str, Any]:
    actual_id = current_interrupt(graph, config).id
    if actual_id != expected_id:
        return {
            "accepted": False,
            "current_id": actual_id,
            "reason": "stale interrupt id",
        }
    return {
        "accepted": True,
        "result": graph.invoke(Command(resume={expected_id: value}), config),
    }


def history_summary(snapshot):
    values = snapshot.values
    return {
        "checkpoint_id": snapshot.config["configurable"].get("checkpoint_id"),
        "parent_checkpoint_id": (
            snapshot.parent_config["configurable"].get("checkpoint_id")
            if snapshot.parent_config
            else None
        ),
        "metadata": snapshot.metadata,
        "status": values.get("status"),
        "clarification_present": "clarification" in values,
        "plan_version": values.get("plan_version"),
        "decision_history": values.get("decision_history", []),
        "synthetic_findings_present": "synthetic_findings" in values,
        "final_report_present": "final_report" in values,
        "execution_count": values.get("execution_count", 0),
        "next": snapshot.next,
        "pending": [
            {
                "id": item.id,
                "value": item.value,
                "response_schema_required": (
                    item.response_schema.get("required", [])
                    if isinstance(item.response_schema, dict)
                    else None
                ),
            }
            for task in snapshot.tasks
            for item in task.interrupts
        ],
    }


def start_primary(graph, thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"question": QUESTION}, config)
    return config, result


def run_successful_workflow():
    metrics = fresh_metrics()
    graph = build_primary_graph(InMemorySaver(), metrics)
    config, clarification_interrupt = start_primary(graph, "sequential-success")
    clarification_id = clarification_interrupt["__interrupt__"][0].id
    clarification_snapshot = graph.get_state(config)
    plan_request = graph.invoke(
        Command(resume={clarification_id: valid_comparative()}), config
    )
    decision_interrupt = plan_request["__interrupt__"][0]
    decision_snapshot = graph.get_state(config)
    approved = graph.invoke(
        Command(
            resume={
                decision_interrupt.id: {"decision": "approve", "revision_note": None}
            }
        ),
        config,
    )
    preferences_interrupt = approved["__interrupt__"][0]
    preferences_snapshot = graph.get_state(config)
    final = graph.invoke(
        Command(
            resume={
                preferences_interrupt.id: {
                    "format": "detailed",
                    "include_limitations": True,
                    "include_methodology": True,
                }
            }
        ),
        config,
    )
    snapshots = list(graph.get_state_history(config))
    latest = graph.get_state(config)
    parent_configs = [
        snapshot.parent_config for snapshot in snapshots if snapshot.parent_config
    ]
    parent_references_resolve = all(
        graph.get_state(parent).config["configurable"].get("checkpoint_id")
        == parent["configurable"].get("checkpoint_id")
        for parent in parent_configs
    )
    return {
        "graph": graph,
        "config": config,
        "metrics": metrics,
        "interrupt_ids": [
            clarification_id,
            decision_interrupt.id,
            preferences_interrupt.id,
        ],
        "stage_snapshots": [
            history_summary(clarification_snapshot),
            history_summary(decision_snapshot),
            history_summary(preferences_snapshot),
            history_summary(latest),
        ],
        "final": final,
        "history": snapshots,
        "parent_references_resolve": parent_references_resolve,
        "latest": latest,
    }


def run_rejection(saver: InMemorySaver | None = None):
    metrics = fresh_metrics()
    graph = build_primary_graph(saver or InMemorySaver(), metrics)
    config, suspended = start_primary(graph, "sequential-reject")
    graph.invoke(
        Command(resume={suspended["__interrupt__"][0].id: valid_comparative()}), config
    )
    decision = current_interrupt(graph, config)
    final = graph.invoke(
        Command(resume={decision.id: {"decision": "reject", "revision_note": None}}),
        config,
    )
    return final, metrics, graph, config


def run_revision(second_decision: str = "approve"):
    metrics = fresh_metrics()
    graph = build_primary_graph(InMemorySaver(), metrics)
    config, first = start_primary(graph, f"sequential-revision-{second_decision}")
    graph.invoke(
        Command(resume={first["__interrupt__"][0].id: valid_comparative()}), config
    )
    first_decision = current_interrupt(graph, config)
    revising = graph.invoke(
        Command(
            resume={
                first_decision.id: {
                    "decision": "revise",
                    "revision_note": "Include methodological comparability explicitly.",
                }
            }
        ),
        config,
    )
    if second_decision == "revise":
        final = graph.invoke(
            Command(
                resume={
                    revising["__interrupt__"][0].id: {
                        "decision": "revise",
                        "revision_note": "Request another revision.",
                    }
                }
            ),
            config,
        )
    else:
        approved = graph.invoke(
            Command(
                resume={
                    revising["__interrupt__"][0].id: {
                        "decision": second_decision,
                        "revision_note": None,
                    }
                }
            ),
            config,
        )
        if second_decision == "approve":
            final = graph.invoke(
                Command(
                    resume={
                        approved["__interrupt__"][0].id: {
                            "format": "brief",
                            "include_limitations": True,
                            "include_methodology": False,
                        }
                    }
                ),
                config,
            )
        else:
            final = approved
    return graph.get_state(config), final, metrics


class MultiState(TypedDict, total=False):
    first: str
    second: str
    third: str


def build_same_node_graph(saver: InMemorySaver, trace: dict[str, Any]):
    def interactive_node(_: MultiState) -> dict[str, str]:
        trace["entries"] += 1
        trace["events"].append("before:first")
        trace["calls"] += 1
        first = interrupt({"step": "first"})
        trace["returns"] += 1
        trace["events"].append(f"between:first-second:{first}")
        trace["calls"] += 1
        second = interrupt({"step": "second"})
        trace["returns"] += 1
        trace["events"].append(f"between:second-third:{second}")
        trace["calls"] += 1
        third = interrupt({"step": "third"})
        trace["returns"] += 1
        trace["events"].append(f"after:third:{third}")
        return {"first": first, "second": second, "third": third}

    builder = StateGraph(MultiState)
    builder.add_node("interactive_node", interactive_node)
    builder.add_edge(START, "interactive_node")
    builder.add_edge("interactive_node", END)
    return builder.compile(checkpointer=saver)


def build_separate_nodes_graph(saver: InMemorySaver, trace: dict[str, Any]):
    def make_node(name: str):
        def node(_: MultiState) -> dict[str, str]:
            trace["entries"] += 1
            trace["events"].append(f"before:{name}")
            trace["calls"] += 1
            value = interrupt({"step": name})
            trace["returns"] += 1
            trace["events"].append(f"after:{name}:{value}")
            return {name: value}

        return node

    builder = StateGraph(MultiState)
    for name in ("first", "second", "third"):
        builder.add_node(name, make_node(name))
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", "third")
    builder.add_edge("third", END)
    return builder.compile(checkpointer=saver)


def run_multi_interrupt_control(separate: bool):
    trace: dict[str, Any] = {"entries": 0, "calls": 0, "returns": 0, "events": []}
    graph = (
        build_separate_nodes_graph(InMemorySaver(), trace)
        if separate
        else build_same_node_graph(InMemorySaver(), trace)
    )
    config = {
        "configurable": {"thread_id": "multi-separate" if separate else "multi-same"}
    }
    graph.invoke({}, config)
    observations = []
    for value in ("accepted-first", "accepted-second", "accepted-third"):
        pending = current_interrupt(graph, config)
        before = graph.get_state(config)
        result = graph.invoke(Command(resume={pending.id: value}), config)
        after = graph.get_state(config)
        observations.append(
            {
                "interrupt_id": pending.id,
                "pending_step": pending.value,
                "state_before": before.values,
                "state_after": after.values,
                "next": after.next,
                "returned_interrupt": (
                    result.get("__interrupt__", [{}])[0].id
                    if result.get("__interrupt__")
                    else None
                ),
                "trace_at_stage": list(trace["events"]),
            }
        )
        if not after.next:
            break
    return observations, graph.get_state(config).values, trace


def validate_stage_contracts() -> dict[str, str]:
    cases = {
        "clarification_as_plan_decision": (PlanDecision, valid_comparative()),
        "plan_decision_as_synthesis_preferences": (
            SynthesisPreferences,
            {"decision": "approve", "revision_note": None},
        ),
        "revision_without_note": (
            PlanDecision,
            {"decision": "revise", "revision_note": None},
        ),
        "invalid_synthesis_format": (
            SynthesisPreferences,
            {
                "format": "verbose",
                "include_limitations": True,
                "include_methodology": True,
            },
        ),
        "string_boolean": (
            SynthesisPreferences,
            {
                "format": "brief",
                "include_limitations": "true",
                "include_methodology": False,
            },
        ),
    }
    outcomes = {}
    for name, (contract, value) in cases.items():
        try:
            contract.model_validate(value)
        except ValidationError as exc:
            outcomes[name] = f"rejected:{len(exc.errors())}"
        else:
            outcomes[name] = "accepted"
    return outcomes


def main() -> None:
    success = run_successful_workflow()
    print("=== Successful sequential workflow ===")
    print(
        {
            "interrupt_ids": success["interrupt_ids"],
            "stages": success["stage_snapshots"],
            "final": success["final"],
            "metrics": success["metrics"],
        }
    )
    calls_before_history = dict(success["metrics"]["node_entries"])
    latest_before_history = success["latest"].config["configurable"]["checkpoint_id"]
    print(
        "Historical workflow snapshots:",
        [history_summary(s) for s in success["history"]],
    )
    print("Parent references resolve:", success["parent_references_resolve"])
    print(
        "History inspection unchanged:",
        calls_before_history == success["metrics"]["node_entries"]
        and latest_before_history
        == success["graph"]
        .get_state(success["config"])
        .config["configurable"]["checkpoint_id"],
    )

    rejection, reject_metrics, rejection_graph, rejection_config = run_rejection(
        success["graph"].checkpointer
    )
    print("=== Early rejection ===")
    print(
        {
            "final": rejection,
            "metrics": reject_metrics,
            "successful_thread_unchanged": success["graph"]
            .get_state(success["config"])
            .values
            == success["final"],
            "rejection_thread": rejection_graph.get_state(rejection_config).values[
                "status"
            ],
        }
    )

    revised_snapshot, revised_final, revision_metrics = run_revision()
    print("=== One plan revision and approval ===")
    print(
        {
            "final": revised_final,
            "plan_version": revised_snapshot.values.get("plan_version"),
            "decision_history": revised_snapshot.values.get("decision_history"),
            "revision_count": revised_snapshot.values.get("revision_count"),
            "metrics": revision_metrics,
        }
    )

    limit_snapshot, limit_final, limit_metrics = run_revision("revise")
    print("=== Bounded plan revision ===")
    print(
        {
            "final": limit_final,
            "status": limit_snapshot.values.get("status"),
            "decision_history": limit_snapshot.values.get("decision_history"),
            "synthetic_operations": limit_metrics["synthetic_research_operations"],
            "pending": limit_snapshot.next,
        }
    )

    same_observations, same_final, same_trace = run_multi_interrupt_control(False)
    separate_observations, separate_final, separate_trace = run_multi_interrupt_control(
        True
    )
    print("=== Three interrupts in one node ===")
    print({"observations": same_observations, "final": same_final, "trace": same_trace})
    print("=== Three interrupting nodes ===")
    print(
        {
            "observations": separate_observations,
            "final": separate_final,
            "trace": separate_trace,
        }
    )

    stale_metrics: dict[str, Any] = {
        "entries": 0,
        "calls": 0,
        "returns": 0,
        "events": [],
    }
    stale_graph = build_same_node_graph(InMemorySaver(), stale_metrics)
    stale_config = {"configurable": {"thread_id": "stale-id-control"}}
    stale_graph.invoke({}, stale_config)
    first_id = current_interrupt(stale_graph, stale_config).id
    stale_graph.invoke(Command(resume={first_id: "first-ok"}), stale_config)
    current = current_interrupt(stale_graph, stale_config)
    try:
        stale_result = stale_graph.invoke(
            Command(resume={first_id: "stale-value"}), stale_config
        )
        stale_observation = {
            "result_interrupts": [
                item.id for item in stale_result.get("__interrupt__", [])
            ],
            "current_pending": current_interrupt(stale_graph, stale_config).id,
            "pending_value": current_interrupt(stale_graph, stale_config).value,
        }
    except (RuntimeError, ValueError, KeyError) as exc:
        stale_observation = {"exception_type": type(exc).__name__, "message": str(exc)}
    print("=== Stale interrupt identity control ===")
    print(
        {
            "first_id": first_id,
            "current_id": current.id,
            "application_boundary": resume_at_expected_identity(
                stale_graph, stale_config, first_id, "boundary-rejected"
            ),
            "framework_observation": stale_observation,
            "still_pending": bool(stale_graph.get_state(stale_config).next),
        }
    )
    print("=== Stage-specific validation ===")
    print(validate_stage_contracts())


if __name__ == "__main__":
    main()
