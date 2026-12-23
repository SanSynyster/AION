"""Explore reducers and explicit updates over in-memory checkpoints."""

import operator
from collections.abc import Iterable
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Overwrite


class ReducerState(TypedDict):
    activity: str
    status: str
    history: Annotated[list[str], operator.add]
    execution_count: Annotated[int, operator.add]
    latest_evidence: list[str]


class MessageState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


class EvidenceRecord(TypedDict):
    evidence_id: str
    text: str


def merge_records(
    current: list[EvidenceRecord] | None, update: list[EvidenceRecord] | None
) -> list[EvidenceRecord]:
    """Merge by stable ID, preserve first-seen order, replace revised content."""
    merged: dict[str, EvidenceRecord] = {
        item["evidence_id"]: dict(item) for item in (current or [])
    }
    for item in update or []:
        merged[item["evidence_id"]] = dict(item)
    return list(merged.values())


class RecordState(TypedDict):
    records: Annotated[list[EvidenceRecord], merge_records]


def build_reducer_graph(counter: dict[str, int] | None = None):
    call_counter = counter if counter is not None else {"calls": 0}

    def record_activity(state: ReducerState) -> dict[str, Any]:
        call_counter["calls"] += 1
        return {
            "history": [state["activity"]],
            "execution_count": 1,
        }

    builder = StateGraph(ReducerState)
    builder.add_node("record_activity", record_activity)
    builder.add_edge(START, "record_activity")
    builder.add_edge("record_activity", END)
    return builder.compile(checkpointer=InMemorySaver()), call_counter


def build_message_graph():
    builder = StateGraph(MessageState)
    builder.add_node("accept_messages", lambda state: {"messages": []})
    builder.add_edge(START, "accept_messages")
    builder.add_edge("accept_messages", END)
    return builder.compile(checkpointer=InMemorySaver())


def build_record_graph():
    builder = StateGraph(RecordState)
    builder.add_node("accept_records", lambda state: {"records": []})
    builder.add_edge(START, "accept_records")
    builder.add_edge("accept_records", END)
    return builder.compile(checkpointer=InMemorySaver())


def thread(thread_id: str) -> dict[str, dict[str, str]]:
    return {"configurable": {"thread_id": thread_id}}


def checkpoint_id(snapshot: Any) -> str | None:
    return snapshot.config.get("configurable", {}).get("checkpoint_id")


def show_update(graph: Any, config: Any, label: str, update: dict[str, Any]) -> Any:
    previous = graph.get_state(config)
    new_config = graph.update_state(config, update)
    current = graph.get_state(new_config)
    print(
        f"{label}: previous={previous.values!r}; update={update!r}; "
        f"result={current.values!r}; checkpoint={checkpoint_id(previous)!r} -> "
        f"{checkpoint_id(current)!r}; metadata={current.metadata!r}; "
        f"next={current.next!r}"
    )
    return current


def message_view(messages: Iterable[AnyMessage]) -> list[dict[str, str | None]]:
    return [
        {
            "id": message.id,
            "type": message.type,
            "content": str(message.content),
        }
        for message in messages
    ]


def main() -> None:
    graph, calls = build_reducer_graph()
    primary = thread("reducer-primary")
    print("=== A. Persistent replacement and additive reducers ===")
    for activity, status, evidence in (
        ("Frame the question", "planning", ["Evidence A"]),
        ("Collect a fixture", "collecting", ["Evidence B"]),
        ("Review the fixture", "reviewed", ["Evidence C"]),
    ):
        result = graph.invoke(
            {
                "activity": activity,
                "status": status,
                "latest_evidence": evidence,
                "history": [],
                "execution_count": 0,
            },
            primary,
        )
        print(f"Invocation materialized state: {result!r}")

    print("\n=== B. Incremental versus reconstructed additive update ===")
    for label, incoming in (
        ("incremental", ["third"]),
        ("reconstructed", ["first", "second", "third"]),
    ):
        config = thread(f"reducer-{label}")
        graph.update_state(config, {"history": ["first", "second"]})
        start = graph.get_state(config)
        end = graph.update_state(config, {"history": incoming})
        result = graph.get_state(end)
        print(
            f"{label}: starting={start.values!r}; incoming={incoming!r}; "
            f"result={result.values!r}; duplicated entries="
            f"{sum(result.values['history'].count(item) - 1 for item in ('first', 'second'))}"
        )
    print(
        "The update-only fixture isolates channel updates; record_activity did not run."
    )

    print("\n=== C. Explicit checkpointed state modification ===")
    print(f"Node calls after three invocations: {calls['calls']}")
    show_update(
        graph, primary, "replace scalar status", {"status": "manually reviewed"}
    )
    show_update(graph, primary, "append additive history", {"history": ["Manual note"]})
    show_update(graph, primary, "empty additive list", {"history": []})
    show_update(graph, primary, "zero additive counter", {"execution_count": 0})
    print(f"Node calls after explicit updates: {calls['calls']}")

    print("\n=== D. Repeated additive updates are not deduplicated ===")
    duplicate = thread("reducer-duplicates")
    show_update(
        graph,
        duplicate,
        "duplicate operation 1",
        {"history": ["operation-X"], "execution_count": 1},
    )
    before_duplicate = graph.get_state(duplicate)
    show_update(
        graph,
        duplicate,
        "duplicate operation 2",
        {"history": ["operation-X"], "execution_count": 1},
    )

    print("\n=== E. Identity-aware message updates ===")
    message_graph = build_message_graph()
    messages_config = thread("reducer-messages")
    message_steps = (
        HumanMessage("Compare the methods.", id="human-001"),
        AIMessage("Initial comparison.", id="assistant-001"),
        AIMessage("Revised comparison.", id="assistant-001"),
        HumanMessage("Add a clarification.", id="human-002"),
    )
    message_history: list[Any] = []
    for message in message_steps:
        previous = message_graph.get_state(messages_config)
        next_config = message_graph.update_state(
            messages_config, {"messages": [message]}
        )
        current = message_graph.get_state(next_config)
        message_history.append(previous)
        print(
            f"update {message.id}: {message_view(current.values.get('messages', []))!r}; "
            f"count={len(current.values.get('messages', []))}"
        )
    before_revision = message_history[2]
    historical_message_state = message_graph.get_state(before_revision.config)
    print(
        "Historical before revision: "
        f"{message_view(historical_message_state.values.get('messages', []))!r}"
    )

    print("\n=== F. Stable-key educational record reducer ===")
    record_graph = build_record_graph()
    records_config = thread("reducer-records")
    record_updates: tuple[list[EvidenceRecord], ...] = (
        [{"evidence_id": "E1", "text": "Fixture one"}],
        [{"evidence_id": "E2", "text": "Fixture two"}],
        [{"evidence_id": "E1", "text": "Fixture one"}],
        [{"evidence_id": "E2", "text": "Revised fixture two"}],
        [{"evidence_id": "E3", "text": "Fixture three"}],
    )
    record_snapshots = []
    for update in record_updates:
        previous = record_graph.get_state(records_config)
        next_config = record_graph.update_state(records_config, {"records": update})
        current = record_graph.get_state(next_config)
        record_snapshots.append(previous)
        print(
            f"update={update!r}; records={current.values.get('records', [])!r}; "
            f"logical_count={len(current.values.get('records', []))}"
        )
    print(
        "Historical before E2 revision: "
        f"{record_graph.get_state(record_snapshots[3].config).values!r}"
    )

    print("\n=== G. Explicit Overwrite ===")
    overwrite_config = thread("reducer-overwrite")
    initial_overwrite_config = graph.update_state(
        overwrite_config,
        {"history": ["old-1", "old-2"], "execution_count": 2},
    )
    before_overwrite = graph.get_state(initial_overwrite_config)
    print(f"Overwrite supported via langgraph.types.Overwrite: {Overwrite!r}")
    show_update(
        graph,
        overwrite_config,
        "replace additive history",
        {"history": Overwrite(["replacement"])},
    )
    show_update(
        graph,
        overwrite_config,
        "clear additive history",
        {"history": Overwrite([])},
    )
    show_update(
        graph,
        overwrite_config,
        "reset additive counter",
        {"execution_count": Overwrite(0)},
    )
    print(
        f"Historical checkpoints remain available: "
        f"{len(list(graph.get_state_history(overwrite_config)))}"
    )

    print("\n=== H. Historical preservation and summary ===")
    latest_before_reads = graph.get_state(primary)
    old_primary = graph.get_state_history(primary)
    first_primary = list(old_primary)[-1]
    retrieved_old = graph.get_state(first_primary.config)
    latest_after_reads = graph.get_state(primary)
    print(
        f"Primary oldest history={retrieved_old.values.get('history')!r}; "
        f"latest ID unchanged={checkpoint_id(latest_before_reads) == checkpoint_id(latest_after_reads)}; "
        f"node calls unchanged={calls['calls']}"
    )
    print(
        "Before duplicate update preserved: "
        f"{graph.get_state(before_duplicate.config).values!r}"
    )
    print(
        "Before overwrite preserved: "
        f"{graph.get_state(before_overwrite.config).values!r}"
    )
    print(
        "Summary: ordinary scalar/list fields replace; operator.add appends; "
        "add_messages merges by message ID; merge_records merges by evidence_id; "
        "Overwrite bypasses the additive reducer for an explicit replacement."
    )


if __name__ == "__main__":
    main()
