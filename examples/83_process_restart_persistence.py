"""Test SQLite checkpoint restoration across independent Python processes."""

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

THREAD_ID = "restart-research-001"
INITIAL_ACTIVITIES = (
    "Define research question",
    "Retrieve scientific literature",
    "Inspect retrieved evidence",
)
CONTINUATION_ACTIVITIES = ("Assess evidence coverage", "Prepare research synthesis")
TIMEOUT_SECONDS = 30
RESULT_PREFIX = "AION79B_RESULT="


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


def snapshot_data(snapshot: Any) -> dict[str, Any]:
    return {
        "values": snapshot.values,
        "checkpoint_id": checkpoint_id(snapshot),
        "config": snapshot.config,
        "parent_config": snapshot.parent_config,
        "next": snapshot.next,
        "metadata": snapshot.metadata,
    }


def history_data(graph: Any, config: Any) -> list[dict[str, Any]]:
    return [snapshot_data(snapshot) for snapshot in graph.get_state_history(config)]


def worker(role: str, database: str | None, thread_id: str) -> dict[str, Any]:
    counter = {"calls": 0}
    config = thread_config(thread_id)
    base = {
        "role": role,
        "pid": os.getpid(),
        "executable": sys.executable,
        "python_version": sys.version.split()[0],
    }

    if role in {"A", "B", "C"}:
        if database is None:
            raise ValueError("SQLite worker requires a database path")
        with SqliteSaver.from_conn_string(database) as saver:
            graph = build_graph(saver, counter)
            if role == "A":
                results = [
                    graph.invoke({"activity": activity}, config)
                    for activity in INITIAL_ACTIVITIES
                ]
                latest = graph.get_state(config)
                payload = {
                    **base,
                    "final_state": results[-1],
                    "latest": snapshot_data(latest),
                    "history": history_data(graph, config),
                    "node_calls": counter["calls"],
                }
            elif role == "B":
                restored = graph.get_state(config)
                history_before = history_data(graph, config)
                calls_before = counter["calls"]
                prior_id = checkpoint_id(restored)
                results = [
                    graph.invoke({"activity": activity}, config)
                    for activity in CONTINUATION_ACTIVITIES
                ]
                latest = graph.get_state(config)
                payload = {
                    **base,
                    "restored": snapshot_data(restored),
                    "history_before": history_before,
                    "node_calls_before": calls_before,
                    "prior_checkpoint_id": prior_id,
                    "final_state": results[-1],
                    "latest": snapshot_data(latest),
                    "history": history_data(graph, config),
                    "node_calls": counter["calls"],
                }
            else:
                latest_before = graph.get_state(config)
                latest_id_before = checkpoint_id(latest_before)
                history_before = history_data(graph, config)
                selected = next(
                    snapshot
                    for snapshot in history_before
                    if snapshot["values"].get("execution_count") == 3
                    and snapshot["values"].get("activity") == INITIAL_ACTIVITIES[-1]
                    and snapshot["next"] == ()
                )
                historical = graph.get_state(selected["config"])
                latest_after = graph.get_state(config)
                history_after = history_data(graph, config)
                payload = {
                    **base,
                    "latest_before": snapshot_data(latest_before),
                    "history_before": history_before,
                    "historical": snapshot_data(historical),
                    "latest_after": snapshot_data(latest_after),
                    "history_after": history_after,
                    "node_calls": counter["calls"],
                    "inspection_unchanged_id": checkpoint_id(latest_after)
                    == latest_id_before,
                    "inspection_unchanged_state": latest_after.values
                    == latest_before.values,
                    "inspection_unchanged_history": len(history_after)
                    == len(history_before),
                    "parent_references_resolved": sum(
                        graph.get_state(item["parent_config"]).config["configurable"][
                            "checkpoint_id"
                        ]
                        == item["parent_config"]["configurable"]["checkpoint_id"]
                        for item in history_after
                        if item["parent_config"] is not None
                    ),
                    "snapshots_with_parent": sum(
                        item["parent_config"] is not None for item in history_after
                    ),
                }
        return payload

    if role in {"M1", "M2"}:
        from langgraph.checkpoint.memory import InMemorySaver

        graph = build_graph(InMemorySaver(), counter)
        if role == "M1":
            results = [
                graph.invoke({"activity": activity}, config)
                for activity in INITIAL_ACTIVITIES
            ]
            payload = {
                **base,
                "final_state": results[-1],
                "latest": snapshot_data(graph.get_state(config)),
                "node_calls": counter["calls"],
            }
        else:
            unseen = graph.get_state(config)
            payload = {
                **base,
                "state_before_invoke": snapshot_data(unseen),
                "node_calls": counter["calls"],
            }
        return payload

    raise ValueError(f"Unknown worker role: {role}")


def launch_worker(role: str, database: str | None, thread_id: str) -> dict[str, Any]:
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", role]
    if database is not None:
        command.extend(["--database", database])
    command.extend(["--thread-id", thread_id])
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Worker {role} exceeded {TIMEOUT_SECONDS}s: {exc}") from exc
    if completed.returncode != 0:
        raise RuntimeError(
            f"Worker {role} failed with exit code {completed.returncode}.\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    try:
        lines = [
            line
            for line in completed.stdout.splitlines()
            if line.startswith(RESULT_PREFIX)
        ]
        if len(lines) != 1:
            raise ValueError(f"expected one result line, found {len(lines)}")
        payload = json.loads(lines[0][len(RESULT_PREFIX) :])
    except (ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Worker {role} returned malformed structured output.\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        ) from exc
    payload["returncode"] = completed.returncode
    return payload


def checkpoint_ids(history: list[dict[str, Any]]) -> list[str | None]:
    return [item["checkpoint_id"] for item in history]


def compact_process(role: str, result: dict[str, Any]) -> dict[str, Any]:
    common = {
        "role": role,
        "pid": result["pid"],
        "python_version": result["python_version"],
        "executable": result["executable"],
        "returncode": result["returncode"],
        "node_calls": result["node_calls"],
    }
    if role == "A":
        return {
            **common,
            "final_state": result["final_state"],
            "latest_checkpoint_id": result["latest"]["checkpoint_id"],
            "parent_config": result["latest"]["parent_config"],
            "pending_nodes": result["latest"]["next"],
            "history_count": len(result["history"]),
            "history_ids": checkpoint_ids(result["history"]),
        }
    if role == "B":
        return {
            **common,
            "restored_state": result["restored"]["values"],
            "restored_checkpoint_id": result["restored"]["checkpoint_id"],
            "restored_history_count": len(result["history_before"]),
            "restored_history_ids": checkpoint_ids(result["history_before"]),
            "node_calls_before": result["node_calls_before"],
            "final_state": result["final_state"],
            "latest_checkpoint_id": result["latest"]["checkpoint_id"],
            "history_count": len(result["history"]),
            "history_ids": checkpoint_ids(result["history"]),
        }
    if role == "C":
        return {
            **common,
            "latest_state": result["latest_before"]["values"],
            "latest_checkpoint_id": result["latest_before"]["checkpoint_id"],
            "history_count": len(result["history_before"]),
            "history_ids": checkpoint_ids(result["history_before"]),
            "historical_state": result["historical"]["values"],
            "historical_checkpoint_id": result["historical"]["checkpoint_id"],
            "inspection_unchanged_id": result["inspection_unchanged_id"],
            "inspection_unchanged_state": result["inspection_unchanged_state"],
            "inspection_unchanged_history": result["inspection_unchanged_history"],
            "parent_references_resolved": result["parent_references_resolved"],
            "snapshots_with_parent": result["snapshots_with_parent"],
        }
    if role == "M1":
        return {**common, "final_state": result["final_state"]}
    return {
        **common,
        "state_before_invoke": result["state_before_invoke"],
    }


def main(temporary_parent: str | None = None) -> None:
    parent_pid = os.getpid()
    print(f"Parent orchestrator PID: {parent_pid}; executable: {sys.executable}")
    with tempfile.TemporaryDirectory(
        prefix="aion-79b-", dir=temporary_parent
    ) as temporary_directory:
        database = str(Path(temporary_directory) / "restart-checkpoints.sqlite")
        results: dict[str, dict[str, Any]] = {}
        for role in ("A", "B", "C"):
            results[role] = launch_worker(role, database, THREAD_ID)
            process = results[role]
            print(
                f"Process {role} terminated successfully before next launch: "
                f"pid={process['pid']}; exit={process['returncode']}; "
                f"python={process['python_version']}; executable={process['executable']}"
            )

        for role in ("M1", "M2"):
            results[role] = launch_worker(role, None, THREAD_ID)
            process = results[role]
            print(
                f"Process {role} terminated successfully before next launch: "
                f"pid={process['pid']}; exit={process['returncode']}; "
                f"python={process['python_version']}"
            )
        database_exists = Path(database).exists()

    a, b, c, m2 = (results[role] for role in ("A", "B", "C", "M2"))
    compact = {
        role: compact_process(role, results[role])
        for role in ("A", "B", "C", "M1", "M2")
    }
    a, b, c, m2 = (compact[role] for role in ("A", "B", "C", "M2"))
    summary = {
        "parent_pid": parent_pid,
        "database_removed_after_temporary_directory": not Path(database).exists(),
        "database_existed_before_cleanup": database_exists,
        "processes": compact,
        "observations": {
            "a_id_restored_by_b": a["latest_checkpoint_id"]
            == b["restored_checkpoint_id"],
            "a_history_preserved_in_b": set(a["history_ids"])
            <= set(b["restored_history_ids"]),
            "b_id_restored_by_c": b["latest_checkpoint_id"]
            == c["latest_checkpoint_id"],
            "c_historical_id_matches_a": c["historical_checkpoint_id"]
            == a["latest_checkpoint_id"],
            "c_inspection_did_not_write": c["inspection_unchanged_id"]
            and c["inspection_unchanged_state"]
            and c["inspection_unchanged_history"],
            "memory_m2_empty": m2["state_before_invoke"]["values"] == {},
        },
    }
    print("\n=== Process lifecycle summary ===")
    print(
        f"SQLite process node calls: A={a['node_calls']}, "
        f"B before={b['node_calls_before']}, B after={b['node_calls']}, "
        f"C={c['node_calls']}"
    )
    print(
        f"Checkpoint histories: A={a['history_count']}, "
        f"B before={b['restored_history_count']}, B after={b['history_count']}, "
        f"C={c['history_count']}"
    )
    print(f"Process C historical state: {c['historical_state']!r}")
    print(f"Process B restored state: {b['restored_state']!r}")
    print(f"Process B continued state: {b['final_state']!r}")
    print(f"In-memory M2 before invocation: {m2['state_before_invoke']!r}")
    print(f"Parent-link references resolved: {c['parent_references_resolved']}")
    print(
        f"Database removed after temporary directory exit: {summary['database_removed_after_temporary_directory']}"
    )
    print(RESULT_PREFIX + json.dumps(summary, sort_keys=True))


def worker_main(arguments: list[str]) -> None:
    role = arguments[arguments.index("--worker") + 1]
    database = (
        arguments[arguments.index("--database") + 1]
        if "--database" in arguments
        else None
    )
    thread_id = arguments[arguments.index("--thread-id") + 1]
    print(RESULT_PREFIX + json.dumps(worker(role, database, thread_id), sort_keys=True))


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker_main(sys.argv)
    else:
        temp_parent = (
            sys.argv[sys.argv.index("--temp-parent") + 1]
            if "--temp-parent" in sys.argv
            else None
        )
        main(temp_parent)
