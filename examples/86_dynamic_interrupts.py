"""Explore dynamic interrupt, resume, and node restart semantics."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class ResearchState(TypedDict, total=False):
    question: str
    objective: str
    decision: bool | None
    answer: str
    status: str
    completed_stages: Annotated[list[str], operator.add]
    execution_count: Annotated[int, operator.add]


QUESTION = "How do process discovery and conformance checking differ?"


def build_research_graph(saver: InMemorySaver, counters: dict[str, int]):
    def prepare_research(state: ResearchState) -> dict:
        counters["prepare_research"] += 1
        return {
            "objective": f"Compare the purpose of process discovery and conformance checking for: {state['question']}",
            "status": "awaiting_decision",
            "completed_stages": ["prepare_research"],
            "execution_count": 1,
        }

    def request_decision(state: ResearchState) -> dict:
        counters["request_decision"] += 1
        counters["before_interrupt"] += 1
        decision = interrupt(
            {
                "kind": "research_decision",
                "question": "Should the prepared investigation continue?",
                "objective": state["objective"],
                "expected_response": "boolean",
            }
        )
        counters["after_interrupt"] += 1
        return {
            "decision": decision,
            "status": "approved" if decision else "rejected",
            "completed_stages": ["request_decision"],
            "execution_count": 1,
        }

    def finalise_research(state: ResearchState) -> dict:
        counters["finalise_research"] += 1
        if state["decision"]:
            answer = (
                "Synthetic outcome: process discovery derives a process model from "
                "event data; conformance checking compares observed behaviour with a model."
            )
            status = "completed"
        else:
            answer = (
                "Synthetic outcome: the investigation was cancelled by the decision."
            )
            status = "cancelled"
        return {
            "answer": answer,
            "status": status,
            "completed_stages": ["finalise_research"],
            "execution_count": 1,
        }

    builder = StateGraph(ResearchState)
    builder.add_node("prepare_research", prepare_research)
    builder.add_node("request_decision", request_decision)
    builder.add_node("finalise_research", finalise_research)
    builder.add_edge(START, "prepare_research")
    builder.add_edge("prepare_research", "request_decision")
    builder.add_edge("request_decision", "finalise_research")
    builder.add_edge("finalise_research", END)
    return builder.compile(checkpointer=saver)


def state_summary(snapshot) -> dict:
    return {
        "values": snapshot.values,
        "next": snapshot.next,
        "checkpoint_id": snapshot.config["configurable"].get("checkpoint_id"),
        "parent_checkpoint_id": (
            snapshot.parent_config["configurable"].get("checkpoint_id")
            if snapshot.parent_config
            else None
        ),
        "metadata": snapshot.metadata,
        "tasks": [
            {
                "name": task.name,
                "interrupts": [
                    {"id": item.id, "value": item.value} for item in task.interrupts
                ],
                "error": task.error,
            }
            for task in snapshot.tasks
        ],
    }


def history_summary(snapshot) -> dict:
    return {
        "checkpoint_id": snapshot.config["configurable"].get("checkpoint_id"),
        "parent_checkpoint_id": (
            snapshot.parent_config["configurable"].get("checkpoint_id")
            if snapshot.parent_config
            else None
        ),
        "metadata": snapshot.metadata,
        "completed_stages": snapshot.values.get("completed_stages", []),
        "execution_count": snapshot.values.get("execution_count", 0),
        "next": snapshot.next,
        "interrupts": [
            {"id": item.id, "value": item.value}
            for task in snapshot.tasks
            for item in task.interrupts
        ],
    }


def build_side_effect_graph(saver: InMemorySaver, events: list[str]):
    class State(TypedDict, total=False):
        result: str
        decision: bool

    def interrupting_node(_: State) -> dict:
        events.append("operation-before-interrupt")
        decision = interrupt({"kind": "synthetic-side-effect-check"})
        events.append("operation-after-interrupt")
        return {"decision": decision, "result": "synthetic-completed"}

    builder = StateGraph(State)
    builder.add_node("interrupting_node", interrupting_node)
    builder.add_edge(START, "interrupting_node")
    builder.add_edge("interrupting_node", END)
    return builder.compile(checkpointer=saver)


def build_separate_node_graph(saver: InMemorySaver, events: list[str]):
    class State(TypedDict, total=False):
        result: str
        decision: bool

    def operation(_: State) -> dict:
        events.append("operation-node")
        return {"result": "synthetic-operation-result"}

    def decision_node(state: State) -> dict:
        decision = interrupt({"kind": "synthetic-decision", "result": state["result"]})
        return {"decision": decision}

    builder = StateGraph(State)
    builder.add_node("operation", operation)
    builder.add_node("decision", decision_node)
    builder.add_edge(START, "operation")
    builder.add_edge("operation", "decision")
    builder.add_edge("decision", END)
    return builder.compile(checkpointer=saver)


def no_checkpointer_control() -> dict:
    class State(TypedDict, total=False):
        answer: bool

    def node(_: State) -> dict:
        return {"answer": interrupt({"kind": "no-checkpointer-control"})}

    builder = StateGraph(State)
    builder.add_node("node", node)
    builder.add_edge(START, "node")
    builder.add_edge("node", END)
    graph = builder.compile()
    config = {"configurable": {"thread_id": "interrupt-no-checkpointer"}}
    try:
        result = graph.invoke({}, config)
    except (RuntimeError, ValueError, KeyError) as exc:  # record installed behavior
        return {"exception_type": type(exc).__name__, "message": str(exc)}
    try:
        resumed = graph.invoke(Command(resume=True), config)
    except (RuntimeError, ValueError, KeyError) as exc:  # record installed behavior
        resume_result = {"exception_type": type(exc).__name__, "message": str(exc)}
    else:
        resume_result = {"result": resumed}
    try:
        snapshot = graph.get_state(config)
    except (RuntimeError, ValueError, KeyError) as exc:
        snapshot_result = {"exception_type": type(exc).__name__, "message": str(exc)}
    else:
        snapshot_result = state_summary(snapshot)
    return {
        "initial_result": result,
        "resume": resume_result,
        "state_inspection": snapshot_result,
    }


def run_thread(
    thread_id: str, graph, config: dict, counters: dict[str, int], resume: bool
):
    suspended_result = graph.invoke({"question": QUESTION}, config)
    suspended = graph.get_state(config)
    before_resume_history = list(graph.get_state_history(config))
    latest_id = suspended.config["configurable"]["checkpoint_id"]
    final = graph.invoke(Command(resume=resume), config)
    latest = graph.get_state(config)
    return {
        "thread_id": thread_id,
        "suspended_result": suspended_result,
        "suspended": state_summary(suspended),
        "history": [state_summary(item) for item in before_resume_history],
        "latest_id_before_resume": latest_id,
        "final": final,
        "final_snapshot": state_summary(latest),
        "counters": dict(counters),
    }


def main() -> None:
    saver = InMemorySaver()
    approval_counts = {
        "prepare_research": 0,
        "request_decision": 0,
        "finalise_research": 0,
        "before_interrupt": 0,
        "after_interrupt": 0,
    }
    graph = build_research_graph(saver, approval_counts)
    approval_config = {"configurable": {"thread_id": "interrupt-research-001"}}
    initial = graph.invoke({"question": QUESTION}, approval_config)
    suspended = graph.get_state(approval_config)
    historical = list(graph.get_state_history(approval_config))
    print("=== Approval thread: initial suspension ===")
    print({"invoke_result": initial, "snapshot": state_summary(suspended)})
    print(
        "Historical snapshots before resume:", [history_summary(s) for s in historical]
    )
    calls_before_inspection = dict(approval_counts)
    latest_id_before_inspection = suspended.config["configurable"]["checkpoint_id"]
    graph.get_state(approval_config)
    print(
        "Inspection unchanged:",
        calls_before_inspection == approval_counts
        and latest_id_before_inspection
        == graph.get_state(approval_config).config["configurable"]["checkpoint_id"],
    )

    approved = graph.invoke(Command(resume=True), approval_config)
    approval_final = graph.get_state(approval_config)
    final_history = list(graph.get_state_history(approval_config))
    latest_after_history = graph.get_state(approval_config)
    print("=== Approval thread: resumed ===")
    print(
        {"resume": True, "result": approved, "snapshot": state_summary(approval_final)}
    )
    print("Approval history after resume:", [history_summary(s) for s in final_history])
    print(
        "Historical inspection preserved final state:",
        approval_final.values == latest_after_history.values
        and approval_final.config["configurable"]["checkpoint_id"]
        == latest_after_history.config["configurable"]["checkpoint_id"],
    )
    print("Process-local counters:", approval_counts)

    rejection_counts = {
        "prepare_research": 0,
        "request_decision": 0,
        "finalise_research": 0,
        "before_interrupt": 0,
        "after_interrupt": 0,
    }
    reject_graph = build_research_graph(saver, rejection_counts)
    rejection_config = {"configurable": {"thread_id": "interrupt-research-reject"}}
    rejected = run_thread(
        "interrupt-research-reject",
        reject_graph,
        rejection_config,
        rejection_counts,
        False,
    )
    print("=== Rejection thread ===")
    print(
        {
            "thread_id": rejected["thread_id"],
            "suspended": rejected["history"][0],
            "resume": False,
            "final": rejected["final"],
            "counters": rejected["counters"],
        }
    )
    print(
        "Approval thread unchanged after rejection control:",
        graph.get_state(approval_config).values == approval_final.values,
    )

    isolation_counts = {
        "prepare_research": 0,
        "request_decision": 0,
        "finalise_research": 0,
        "before_interrupt": 0,
        "after_interrupt": 0,
    }
    isolation_graph = build_research_graph(saver, isolation_counts)
    isolation_config = {"configurable": {"thread_id": "interrupt-research-isolation"}}
    isolation_graph.invoke({"question": QUESTION}, isolation_config)
    unseen_config = {"configurable": {"thread_id": "interrupt-research-unseen"}}
    try:
        unseen_resume = isolation_graph.invoke(Command(resume=True), unseen_config)
        unseen_control = {"result": unseen_resume}
    except KeyError as exc:
        unseen_control = {"exception_type": type(exc).__name__, "message": str(exc)}
    print("=== Thread identity and unseen resume control ===")
    print(
        {
            "approval_status": graph.get_state(approval_config).values["status"],
            "rejection_status": reject_graph.get_state(rejection_config).values[
                "status"
            ],
            "third_thread_suspended": isolation_graph.get_state(isolation_config).next,
            "unseen_resume": unseen_control,
        }
    )

    side_effect_events: list[str] = []
    side_effect_graph = build_side_effect_graph(InMemorySaver(), side_effect_events)
    side_effect_config = {"configurable": {"thread_id": "interrupt-side-effect"}}
    side_effect_graph.invoke({}, side_effect_config)
    side_effect_before = list(side_effect_events)
    side_effect_graph.invoke(Command(resume=True), side_effect_config)
    print("=== Synthetic operation around interrupt ===")
    print({"before_resume": side_effect_before, "after_resume": side_effect_events})

    operation_events: list[str] = []
    separate_graph = build_separate_node_graph(InMemorySaver(), operation_events)
    separate_config = {"configurable": {"thread_id": "interrupt-separate-node"}}
    separate_graph.invoke({}, separate_config)
    separate_before = list(operation_events)
    separate_graph.invoke(Command(resume=True), separate_config)
    print("=== Operation in preceding checkpointed node ===")
    print({"before_resume": separate_before, "after_resume": operation_events})

    print("=== Checkpointer requirement control ===")
    print(no_checkpointer_control())


if __name__ == "__main__":
    main()
