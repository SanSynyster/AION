"""Demonstrate isolated LangGraph state for distinct thread identities."""

import importlib.util
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

EXAMPLE_78 = Path(__file__).with_name("78_checkpointing_fundamentals.py")
SPEC = importlib.util.spec_from_file_location("checkpointing_fundamentals", EXAMPLE_78)
assert SPEC is not None and SPEC.loader is not None
EXPERIMENT_78 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPERIMENT_78)
build_graph = EXPERIMENT_78.build_graph

THREAD_CONFIGS = {
    "A": {"configurable": {"thread_id": "research-001"}},
    "B": {"configurable": {"thread_id": "research-002"}},
    "C": {"configurable": {"thread_id": "research-003"}},
    "D": {"configurable": {"thread_id": "research-004"}},
}
THREAD_ACTIVITIES = {
    "A": (
        "Define process mining research question",
        "Retrieve process discovery literature",
        "Inspect conformance checking evidence",
    ),
    "B": (
        "Define EEG research question",
        "Inspect feedback-related ERP evidence",
    ),
    "C": ("Define multi-agent research question",),
}
SEQUENCE = (
    ("A", THREAD_ACTIVITIES["A"][0]),
    ("B", THREAD_ACTIVITIES["B"][0]),
    ("A", THREAD_ACTIVITIES["A"][1]),
    ("C", THREAD_ACTIVITIES["C"][0]),
    ("B", THREAD_ACTIVITIES["B"][1]),
    ("A", THREAD_ACTIVITIES["A"][2]),
)


def show_snapshot(label: str, graph: Any, config: dict[str, Any]) -> Any:
    snapshot = graph.get_state(config)
    configurable = snapshot.config.get("configurable", {})
    print(
        f"{label}: values={snapshot.values!r}; "
        f"thread_id={configurable.get('thread_id')!r}; "
        f"checkpoint_id={configurable.get('checkpoint_id')!r}; "
        f"checkpoint_ns={configurable.get('checkpoint_ns')!r}; "
        f"next={snapshot.next!r}; metadata={snapshot.metadata!r}"
    )
    return snapshot


def main() -> None:
    saver = InMemorySaver()
    graph = build_graph(saver)
    global_invocation = 0

    print("=== Interleaved execution ===")
    for global_invocation, (thread, activity) in enumerate(SEQUENCE, start=1):
        result = graph.invoke({"activity": activity}, THREAD_CONFIGS[thread])
        thread_id = THREAD_CONFIGS[thread]["configurable"]["thread_id"]
        print(
            f"Invocation {global_invocation}: thread={thread_id}; "
            f"activity={activity!r}; history={result['history']!r}; "
            f"history_length={len(result['history'])}; "
            f"execution_count={result['execution_count']}"
        )

    print("\n=== Final primary thread snapshots ===")
    for thread in "ABC":
        show_snapshot(f"Thread {thread}", graph, THREAD_CONFIGS[thread])

    print("\n=== Unseen thread inspection ===")
    unseen_config = THREAD_CONFIGS["D"]
    before = saver.get_tuple(unseen_config)
    print(f"Checkpoint exists before get_state: {before is not None}")
    unseen = show_snapshot("Thread D before invoke", graph, unseen_config)
    after = saver.get_tuple(unseen_config)
    print(f"Checkpoint exists after get_state: {after is not None}")
    print(
        "Unseen fields: "
        f"empty_values={not unseen.values}; "
        f"has_checkpoint_id={'checkpoint_id' in unseen.config['configurable']}; "
        f"metadata={unseen.metadata!r}; next={unseen.next!r}; "
        f"created_at={unseen.created_at!r}"
    )

    print("\n=== Continue Thread B ===")
    continued = graph.invoke(
        {"activity": "Compare FRN and P300 findings"}, THREAD_CONFIGS["B"]
    )
    print(f"Result: {continued!r}")
    for thread in "AC":
        show_snapshot(f"Thread {thread} unchanged", graph, THREAD_CONFIGS[thread])

    print("\n=== Accidental reuse of Thread A ===")
    football = "Investigate football player recruitment metrics"
    reused = graph.invoke({"activity": football}, THREAD_CONFIGS["A"])
    print(f"Result: {reused!r}")
    show_snapshot("Thread A after unrelated activity", graph, THREAD_CONFIGS["A"])

    print("\n=== Same activity on fresh Thread D ===")
    fresh = graph.invoke({"activity": football}, THREAD_CONFIGS["D"])
    print(f"Result: {fresh!r}")
    show_snapshot("Thread D after invoke", graph, THREAD_CONFIGS["D"])

    print("\n=== Missing thread configuration diagnostic ===")
    try:
        graph.invoke({"activity": "Configuration diagnostic"})
    except ValueError as exc:  # exact wording is version-specific
        print(f"{type(exc).__name__}: {str(exc).splitlines()[0]}")
    else:
        print("No exception")

    print("\n=== Final comparison ===")
    for thread in "ABCD":
        snapshot = graph.get_state(THREAD_CONFIGS[thread])
        thread_id = THREAD_CONFIGS[thread]["configurable"]["thread_id"]
        print(
            f"{thread_id}: history={snapshot.values.get('history', [])!r}; "
            f"execution_count={snapshot.values.get('execution_count', 0)}"
        )
    print(
        f"Successful graph invocations: {global_invocation + 3}; "
        "stored threads: 4; internal step metadata is per checkpoint"
    )


if __name__ == "__main__":
    main()
