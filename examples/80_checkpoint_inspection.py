"""Inspect current and historical LangGraph checkpoints in a small workflow."""

import operator
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph


class ResearchState(TypedDict):
    question: str
    objective: str
    evidence: Annotated[list[str], operator.add]
    assessment: str
    answer: str
    completed_stages: Annotated[list[str], operator.add]
    execution_count: Annotated[int, operator.add]


QUESTION = "How do process discovery and conformance checking differ?"
EVIDENCE = (
    "Process discovery constructs process models from event logs.",
    "Conformance checking compares observed behaviour with a reference process model.",
)


def stage_update(stage: str) -> dict[str, Any]:
    return {"completed_stages": [stage], "execution_count": 1}


def define_objective(state: ResearchState) -> dict[str, Any]:
    return {
        **stage_update("define_objective"),
        "objective": f"Compare process discovery with conformance checking for: {state['question']}",
    }


def retrieve_evidence(state: ResearchState) -> dict[str, Any]:
    del state
    return {**stage_update("retrieve_evidence"), "evidence": list(EVIDENCE)}


def assess_evidence(state: ResearchState) -> dict[str, Any]:
    return {
        **stage_update("assess_evidence"),
        "assessment": (
            "The scripted educational fixtures address both requested concepts: "
            f"{len(state['evidence'])} statements are present."
        ),
    }


def synthesise(state: ResearchState) -> dict[str, Any]:
    return {
        **stage_update("synthesise"),
        "answer": (
            "Process discovery derives a model from event logs; conformance "
            "checking evaluates observed behaviour against a reference model. "
            "This comparison uses scripted educational fixtures, not retrieved research."
        ),
    }


def build_graph(checkpointer: InMemorySaver | None = None):
    builder = StateGraph(ResearchState)
    builder.add_node("define_objective", define_objective)
    builder.add_node("retrieve_evidence", retrieve_evidence)
    builder.add_node("assess_evidence", assess_evidence)
    builder.add_node("synthesise", synthesise)
    builder.add_edge(START, "define_objective")
    builder.add_edge("define_objective", "retrieve_evidence")
    builder.add_edge("retrieve_evidence", "assess_evidence")
    builder.add_edge("assess_evidence", "synthesise")
    builder.add_edge("synthesise", END)
    return builder.compile(checkpointer=checkpointer)


def value_summary(snapshot: Any) -> str:
    values = snapshot.values
    return (
        f"stages={values.get('completed_stages', [])!r}; "
        f"count={values.get('execution_count', 0)}; "
        f"evidence={len(values.get('evidence', []))}; "
        f"objective={'objective' in values}; assessment={'assessment' in values}; "
        f"answer={'answer' in values}"
    )


def main() -> None:
    saver = InMemorySaver()
    graph = build_graph(saver)
    config = {"configurable": {"thread_id": "research-checkpoints-001"}}

    print("=== Primary invocation ===")
    final_state = graph.invoke({"question": QUESTION}, config)
    print(f"Final state: {final_state!r}")
    print(
        "Final summary: "
        f"stages={final_state['completed_stages']!r}; "
        f"execution_count={final_state['execution_count']}; "
        f"evidence_count={len(final_state['evidence'])}; answer={final_state['answer']!r}"
    )

    latest = graph.get_state(config)
    print("\n=== Latest checkpoint ===")
    for field in (
        "values",
        "next",
        "config",
        "metadata",
        "created_at",
        "parent_config",
        "tasks",
    ):
        print(f"{field}: {getattr(latest, field)!r}")

    snapshots = list(graph.get_state_history(config))
    print(f"\n=== History: API returned {len(snapshots)} snapshots ===")
    print("API ordering: newest first")
    print(
        "Chronological table (oldest first): checkpoint_id | parent_id | source | "
        "step | created_at | next | stages/count/evidence/objective/assessment/answer | tasks"
    )
    for snapshot in reversed(snapshots):
        checkpoint = snapshot.config.get("configurable", {}).get("checkpoint_id")
        parent = (
            (snapshot.parent_config or {}).get("configurable", {}).get("checkpoint_id")
        )
        metadata = snapshot.metadata or {}
        tasks = [
            {
                "name": task.name,
                "error": task.error,
                "interrupts": task.interrupts,
                "result": task.result,
            }
            for task in snapshot.tasks
        ]
        print(
            f"{checkpoint} | {parent} | {metadata.get('source')} | "
            f"{metadata.get('step')} | {snapshot.created_at} | {snapshot.next!r} | "
            f"{value_summary(snapshot)} | {tasks!r}"
        )

    print("\n=== Historical state evolution ===")
    for snapshot in reversed(snapshots):
        print(f"next={snapshot.next!r}; {value_summary(snapshot)}")

    selected = next(
        snapshot
        for snapshot in snapshots
        if snapshot.values.get("completed_stages")
        == [
            "define_objective",
            "retrieve_evidence",
        ]
        and snapshot.next == ("assess_evidence",)
    )
    latest_id = latest.config["configurable"]["checkpoint_id"]
    selected_state = graph.get_state(selected.config)
    after_inspection = graph.get_state(config)
    print("\n=== Explicit historical retrieval ===")
    print(f"Selected checkpoint config: {selected.config!r}")
    print(f"Retrieved values: {selected_state.values!r}")
    print(f"Retrieved next: {selected_state.next!r}")
    print(
        "Latest unchanged: "
        f"{after_inspection.config['configurable']['checkpoint_id'] == latest_id}; "
        f"latest checkpoint ID={after_inspection.config['configurable']['checkpoint_id']}"
    )

    print("\n=== Parent relationships ===")
    resolved = 0
    for snapshot in snapshots:
        parent_config = snapshot.parent_config
        if parent_config:
            parent_snapshot = graph.get_state(parent_config)
            resolved += parent_snapshot.config.get("configurable", {}).get(
                "checkpoint_id"
            ) == parent_config.get("configurable", {}).get("checkpoint_id")
    print(
        f"checkpoints={len(snapshots)}; snapshots_with_parent="
        f"{sum(snapshot.parent_config is not None for snapshot in snapshots)}; "
        f"parent_references_resolved={resolved}; earliest_has_parent="
        f"{reversed(snapshots).__next__().parent_config is not None}; "
        f"latest_has_parent={snapshots[0].parent_config is not None}"
    )

    print("\n=== Streaming comparison ===")
    stream_results = {}
    for mode in ("updates", "values"):
        stream_config = {"configurable": {"thread_id": f"research-checkpoints-{mode}"}}
        events = list(
            graph.stream({"question": QUESTION}, stream_config, stream_mode=mode)
        )
        stream_results[mode] = graph.get_state(stream_config).values
        print(f"{mode} event count: {len(events)}")
        for index, event in enumerate(events, start=1):
            print(f"{mode} event {index}: {event!r}")
        history = list(graph.get_state_history(stream_config))
        print(
            f"{mode} persisted checkpoint count: {len(history)}; "
            f"final execution_count={stream_results[mode]['execution_count']}"
        )
    print(
        "Final application state equivalent (excluding checkpoint metadata): "
        f"{stream_results['updates'] == stream_results['values'] == final_state}"
    )


if __name__ == "__main__":
    main()
