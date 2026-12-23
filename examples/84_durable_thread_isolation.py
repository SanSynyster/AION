"""Demonstrate durable thread isolation across sequential Python processes."""

from __future__ import annotations

import json
import operator
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

RESULT_PREFIX = "AION79C_RESULT="
TIMEOUT_SECONDS = 30
THREADS = {
    "A": "durable-research-001",
    "B": "durable-research-002",
    "C": "durable-research-003",
    "D": "durable-research-004",
}
ACTIVITIES = {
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
INTERLEAVED = (
    ("A", ACTIVITIES["A"][0]),
    ("B", ACTIVITIES["B"][0]),
    ("A", ACTIVITIES["A"][1]),
    ("C", ACTIVITIES["C"][0]),
    ("B", ACTIVITIES["B"][1]),
    ("A", ACTIVITIES["A"][2]),
)


class ResearchState(TypedDict):
    activity: str
    history: Annotated[list[str], operator.add]
    execution_count: Annotated[int, operator.add]


def build_graph(saver: Any, counter: dict[str, int]):
    def record_activity(state: ResearchState) -> dict[str, Any]:
        counter["calls"] += 1
        return {"history": [state["activity"]], "execution_count": 1}

    builder = StateGraph(ResearchState)
    builder.add_node("record_activity", record_activity)
    builder.add_edge(START, "record_activity")
    builder.add_edge("record_activity", END)
    return builder.compile(checkpointer=saver)


def thread_config(thread_id: str) -> dict[str, dict[str, str]]:
    return {"configurable": {"thread_id": thread_id}}


def checkpoint_id(snapshot: Any) -> str | None:
    return snapshot.config.get("configurable", {}).get("checkpoint_id")


def state_data(graph: Any, thread_id: str) -> dict[str, Any]:
    snapshot = graph.get_state(thread_config(thread_id))
    history = list(graph.get_state_history(thread_config(thread_id)))
    return {
        "thread_id": thread_id,
        "values": snapshot.values,
        "checkpoint_id": checkpoint_id(snapshot),
        "next": snapshot.next,
        "parent_config": snapshot.parent_config,
        "parent_checkpoint_id": (
            snapshot.parent_config.get("configurable", {}).get("checkpoint_id")
            if snapshot.parent_config
            else None
        ),
        "history_count": len(history),
        "history_ids": [checkpoint_id(item) for item in history],
    }


def history_records(graph: Any, thread_id: str) -> list[dict[str, Any]]:
    records = []
    for item in graph.get_state_history(thread_config(thread_id)):
        records.append(
            {
                "thread_id": item.config["configurable"]["thread_id"],
                "values": item.values,
                "checkpoint_id": checkpoint_id(item),
                "config": item.config,
                "parent_config": item.parent_config,
                "next": item.next,
            }
        )
    return records


def worker_a(database: str) -> dict[str, Any]:
    counter = {"calls": 0}
    invocations = []
    with SqliteSaver.from_conn_string(database) as saver:
        graph = build_graph(saver, counter)
        for number, (thread, activity) in enumerate(INTERLEAVED, start=1):
            thread_id = THREADS[thread]
            result = graph.invoke({"activity": activity}, thread_config(thread_id))
            invocations.append(
                {
                    "global_invocation": number,
                    "thread_id": thread_id,
                    "activity": activity,
                    "history": result["history"],
                    "execution_count": result["execution_count"],
                }
            )
        states = {thread: state_data(graph, THREADS[thread]) for thread in "ABC"}
        unseen = state_data(graph, THREADS["D"])
    return {
        "role": "A",
        "pid": os.getpid(),
        "python_version": sys.version.split()[0],
        "executable": sys.executable,
        "returncode": 0,
        "invocations": invocations,
        "states": states,
        "thread_d_before": unseen,
        "node_calls": counter["calls"],
    }


def worker_b(database: str) -> dict[str, Any]:
    counter = {"calls": 0}
    with SqliteSaver.from_conn_string(database) as saver:
        graph = build_graph(saver, counter)
        restored = {thread: state_data(graph, THREADS[thread]) for thread in "ABC"}
        unseen_d = state_data(graph, THREADS["D"])
        pre_continuation_calls = counter["calls"]
        before_a = restored["A"]
        before_c = restored["C"]

        first = graph.invoke(
            {"activity": "Compare FRN and P300 findings"},
            thread_config(THREADS["B"]),
        )
        after_first = {thread: state_data(graph, THREADS[thread]) for thread in "ABC"}
        untouched_after_first = (
            after_first["A"] == before_a and after_first["C"] == before_c
        )

        second = graph.invoke(
            {"activity": "Prepare EEG research synthesis"},
            thread_config(THREADS["B"]),
        )
        after_second = {thread: state_data(graph, THREADS[thread]) for thread in "ABC"}
        untouched_after_second = (
            after_second["A"] == before_a and after_second["C"] == before_c
        )

        new_d = graph.invoke(
            {"activity": "Investigate football player recruitment metrics"},
            thread_config(THREADS["D"]),
        )
        final_states = {thread: state_data(graph, THREADS[thread]) for thread in "ABCD"}
    return {
        "role": "B",
        "pid": os.getpid(),
        "python_version": sys.version.split()[0],
        "executable": sys.executable,
        "returncode": 0,
        "restored": restored,
        "thread_d_before": unseen_d,
        "node_calls_before_continuation": pre_continuation_calls,
        "first_b_result": first,
        "after_first": after_first,
        "untouched_after_first": untouched_after_first,
        "second_b_result": second,
        "after_second": after_second,
        "untouched_after_second": untouched_after_second,
        "new_d_result": new_d,
        "final_states": final_states,
        "node_calls": counter["calls"],
    }


def worker_c(database: str, secondary_database: str) -> dict[str, Any]:
    counter = {"calls": 0}
    with SqliteSaver.from_conn_string(database) as saver:
        graph = build_graph(saver, counter)
        states = {thread: state_data(graph, THREADS[thread]) for thread in "ABCD"}
        histories = {
            thread: history_records(graph, THREADS[thread]) for thread in "ABCD"
        }
        selected = next(
            item
            for item in histories["B"]
            if item["values"].get("execution_count") == 2
            and item["values"].get("activity") == ACTIVITIES["B"][-1]
            and item["next"] == ()
        )
        b_historical = graph.get_state(selected["config"])
        b_latest_before = graph.get_state(thread_config(THREADS["B"]))
        b_history_count_before = len(histories["B"])

        enumerated = list(saver.list(None))
        discovered_ids = [
            item.config["configurable"]["thread_id"] for item in enumerated
        ]
        enum_counts = {
            thread_id: discovered_ids.count(thread_id)
            for thread_id in sorted(set(discovered_ids))
        }
        ordering_is_descending = all(
            enumerated[index].config["configurable"]["checkpoint_id"]
            >= enumerated[index + 1].config["configurable"]["checkpoint_id"]
            for index in range(len(enumerated) - 1)
        )

        with SqliteSaver.from_conn_string(secondary_database) as other_saver:
            other_graph = build_graph(other_saver, {"calls": 0})
            secondary_before = state_data(other_graph, THREADS["A"])
            secondary_result = other_graph.invoke(
                {"activity": "Review independent database storage"},
                thread_config(THREADS["A"]),
            )
            secondary_final = state_data(other_graph, THREADS["A"])

        latest_after_inspection = graph.get_state(thread_config(THREADS["B"]))
        history_after_inspection = list(
            graph.get_state_history(thread_config(THREADS["B"]))
        )
        states_after_control = {
            thread: state_data(graph, THREADS[thread]) for thread in "ABCD"
        }
        parent_checks = []
        for items in histories.values():
            for item in items:
                parent_config = item["parent_config"]
                if parent_config is None:
                    continue
                parent = graph.get_state(parent_config)
                parent_checks.append(
                    checkpoint_id(parent)
                    == parent_config["configurable"].get("checkpoint_id")
                    and parent_config["configurable"].get("thread_id")
                    == item["thread_id"]
                )
    return {
        "role": "C",
        "pid": os.getpid(),
        "python_version": sys.version.split()[0],
        "executable": sys.executable,
        "returncode": 0,
        "states": states,
        "histories": {
            thread: {
                "thread_ids": sorted({item["thread_id"] for item in records}),
                "checkpoint_ids": [item["checkpoint_id"] for item in records],
                "count": len(records),
            }
            for thread, records in histories.items()
        },
        "historical_b": {
            "values": b_historical.values,
            "checkpoint_id": checkpoint_id(b_historical),
            "next": b_historical.next,
        },
        "latest_b_id_before_inspection": checkpoint_id(b_latest_before),
        "latest_b_id_after_inspection": checkpoint_id(latest_after_inspection),
        "b_history_count_before_inspection": b_history_count_before,
        "b_history_count_after_inspection": len(history_after_inspection),
        "b_history_ids_unchanged": [
            checkpoint_id(item) for item in history_after_inspection
        ]
        == [item["checkpoint_id"] for item in histories["B"]],
        "node_calls": counter["calls"],
        "enumeration": {
            "record_count": len(enumerated),
            "unique_thread_ids": sorted(set(discovered_ids)),
            "per_thread_counts": enum_counts,
            "ordering_descending_by_checkpoint_id": ordering_is_descending,
        },
        "parent_references": {
            "total": len(parent_checks),
            "all_resolved": all(parent_checks),
        },
        "secondary_database": {
            "before": secondary_before,
            "result": secondary_result,
            "final": secondary_final,
            "original_states_unchanged": states_after_control == states,
        },
    }


def launch(role: str, database: str, secondary: str | None = None) -> dict[str, Any]:
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", role]
    command.extend(["--database", database])
    if secondary is not None:
        command.extend(["--secondary-database", secondary])
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Process {role} timed out after {TIMEOUT_SECONDS}s: {exc}"
        ) from exc
    if completed.returncode != 0:
        raise RuntimeError(
            f"Process {role} failed with exit code {completed.returncode}.\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    result_lines = [
        line for line in completed.stdout.splitlines() if line.startswith(RESULT_PREFIX)
    ]
    if len(result_lines) != 1:
        raise RuntimeError(
            f"Process {role} returned malformed output ({len(result_lines)} result lines).\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    try:
        result = json.loads(result_lines[0][len(RESULT_PREFIX) :])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Process {role} emitted invalid JSON: {exc}") from exc
    return result


def main(temporary_parent: str | None = None) -> None:
    parent_pid = os.getpid()
    print(f"Parent PID={parent_pid}; executable={sys.executable}")
    with tempfile.TemporaryDirectory(prefix="aion-79c-", dir=temporary_parent) as root:
        database = str(Path(root) / "research.sqlite")
        secondary = str(Path(root) / "independent.sqlite")
        process_a = launch("A", database)
        print(
            f"Process A exited: pid={process_a['pid']}; code={process_a['returncode']}"
        )
        process_b = launch("B", database)
        print(
            f"Process B exited: pid={process_b['pid']}; code={process_b['returncode']}"
        )
        process_c = launch("C", database, secondary)
        print(
            f"Process C exited: pid={process_c['pid']}; code={process_c['returncode']}"
        )
        existed_before_cleanup = Path(database).exists() and Path(secondary).exists()

    comparisons = {
        "A_ids_restored_by_B": all(
            process_a["states"][thread]["checkpoint_id"]
            == process_b["restored"][thread]["checkpoint_id"]
            for thread in "ABC"
        ),
        "A_histories_restored_by_B": all(
            set(process_a["states"][thread]["history_ids"])
            <= set(process_b["restored"][thread]["history_ids"])
            for thread in "ABC"
        ),
        "B_final_ids_restored_by_C": all(
            process_b["final_states"][thread]["checkpoint_id"]
            == process_c["states"][thread]["checkpoint_id"]
            for thread in "ABCD"
        ),
        "untouched_A_C_preserved": process_b["untouched_after_first"]
        and process_b["untouched_after_second"],
        "enumeration_finds_expected_threads": process_c["enumeration"][
            "unique_thread_ids"
        ]
        == sorted(THREADS.values()),
        "historical_B_is_A_state": process_c["historical_b"]["values"]
        == process_a["states"]["B"]["values"],
    }
    summary = {
        "parent_pid": parent_pid,
        "processes": {"A": process_a, "B": process_b, "C": process_c},
        "comparisons": comparisons,
        "database_files_existed_before_cleanup": existed_before_cleanup,
        "temporary_directory_removed": not Path(root).exists(),
    }
    print("\n=== Interleaved Process A invocations ===")
    for invocation in process_a["invocations"]:
        print(invocation)
    print("\n=== Final thread counts ===")
    print("Thread | A | B restored | B final | C restored")
    for thread in "ABCD":
        a_state = process_a["states"].get(thread)
        b_state = process_b["final_states"][thread]
        c_state = process_c["states"][thread]
        initial = a_state["values"].get("execution_count") if a_state else "Absent"
        restored_b = (
            process_b["restored"]
            .get(thread, {})
            .get("values", {})
            .get("execution_count", "Absent")
        )
        print(
            f"{thread} | {initial} | {restored_b} | "
            f"{b_state['values'].get('execution_count')} | "
            f"{c_state['values'].get('execution_count')}"
        )
    print(
        f"Node calls A/B/C={process_a['node_calls']}/"
        f"{process_b['node_calls']}/{process_c['node_calls']}; "
        f"durable threads={len(process_c['enumeration']['unique_thread_ids'])}; "
        f"enumerated checkpoint records={process_c['enumeration']['record_count']}"
    )
    print(
        f"Per-thread checkpoint counts: {process_c['enumeration']['per_thread_counts']!r}"
    )
    print(f"Comparisons: {comparisons!r}")
    print(RESULT_PREFIX + json.dumps(summary, sort_keys=True))


def worker_main(arguments: list[str]) -> None:
    role = arguments[arguments.index("--worker") + 1]
    database = arguments[arguments.index("--database") + 1]
    if role == "A":
        result = worker_a(database)
    elif role == "B":
        result = worker_b(database)
    elif role == "C":
        secondary = arguments[arguments.index("--secondary-database") + 1]
        result = worker_c(database, secondary)
    else:
        raise ValueError(f"Unknown worker role: {role}")
    print(RESULT_PREFIX + json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker_main(sys.argv)
    else:
        temporary_parent = (
            sys.argv[sys.argv.index("--temp-parent") + 1]
            if "--temp-parent" in sys.argv
            else None
        )
        main(temporary_parent)
