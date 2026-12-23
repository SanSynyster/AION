"""A small deterministic experiment in LangGraph checkpointing."""

import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph


class ResearchState(TypedDict):
    activity: str
    history: Annotated[list[str], operator.add]
    execution_count: Annotated[int, operator.add]


ACTIVITIES = (
    "Define research question",
    "Retrieve scientific literature",
    "Inspect retrieved evidence",
)
THREAD_CONFIG = {"configurable": {"thread_id": "research-001"}}


def record_activity(state: ResearchState) -> dict[str, object]:
    """Append the current activity and one execution to graph state."""
    return {"history": [state["activity"]], "execution_count": 1}


def build_graph(checkpointer: InMemorySaver | None = None):
    """Build the shared one-node experiment, optionally checkpointed."""
    builder = StateGraph(ResearchState)
    builder.add_node("record_activity", record_activity)
    builder.add_edge(START, "record_activity")
    builder.add_edge("record_activity", END)
    return builder.compile(checkpointer=checkpointer)


def main() -> None:
    print("=== Architecture A: without checkpointing ===")
    graph = build_graph()
    for invocation, activity in enumerate(ACTIVITIES, start=1):
        result = graph.invoke(
            {"activity": activity, "history": [], "execution_count": 0}
        )
        print(
            f"Invocation {invocation}: activity={result['activity']!r}; "
            f"history={result['history']!r}; "
            f"history_length={len(result['history'])}; "
            f"execution_count={result['execution_count']}"
        )

    print("\n=== Architecture B: with InMemorySaver ===")
    saver = InMemorySaver()
    persistent_graph = build_graph(saver)
    for invocation, activity in enumerate(ACTIVITIES, start=1):
        result = persistent_graph.invoke({"activity": activity}, THREAD_CONFIG)
        print(
            f"Invocation {invocation}: activity={result['activity']!r}; "
            f"history={result['history']!r}; "
            f"history_length={len(result['history'])}; "
            f"execution_count={result['execution_count']}"
        )

    snapshot = persistent_graph.get_state(THREAD_CONFIG)
    print("\n=== Latest checkpoint snapshot ===")
    for field in (
        "values",
        "next",
        "config",
        "metadata",
        "created_at",
        "parent_config",
    ):
        print(f"{field}: {getattr(snapshot, field, None)!r}")

    print("\n=== Fresh-checkpointer control ===")
    fresh_graph = build_graph(InMemorySaver())
    fresh_result = fresh_graph.invoke(
        {"activity": "Review checkpoint lifetime"}, THREAD_CONFIG
    )
    print("Reused thread ID: research-001")
    print(f"Fresh checkpointer result: {fresh_result!r}")

    print("\n=== Comparison ===")
    print("Architecture              History lengths    Execution counts")
    print("Without checkpointing     1, 1, 1            1, 1, 1")
    print("With same checkpointer    1, 2, 3            1, 2, 3")
    print("Fresh checkpointer        1                  1")


if __name__ == "__main__":
    main()
