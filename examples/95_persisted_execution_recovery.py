"""Observe SQLite-backed recovery after controlled AION graph-node failures."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver

EXAMPLES = Path(__file__).resolve().parent
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))
failure_example = importlib.import_module("94_controlled_node_failure")

RESULT_PREFIX = "RESULT:"
QUESTION = failure_example.QUESTION


def worker(role: str, scenario: str, database: str, thread_id: str) -> dict[str, Any]:
    """Create fresh runtime dependencies and operate only through public APIs."""
    observed = failure_example.metrics()
    with SqliteSaver.from_conn_string(database) as saver:
        fault = failure_example.Fault(*scenario.split(":", 1)) if role == "A" else None
        graph = failure_example.build_graph(saver, observed, fault)
        config = {"configurable": {"thread_id": thread_id}}
        error = None
        if role == "A":
            error = failure_example.invoke_catching(
                graph, config, failure_example.initial_state()
            )

        restored = failure_example.snapshot_view(graph.get_state(config))
        restored_history = [
            failure_example.snapshot_view(snapshot)
            for snapshot in graph.get_state_history(config)
        ]
        before_inspection_metrics = json.dumps(observed, sort_keys=True)
        repeated_inspection = failure_example.snapshot_view(graph.get_state(config))
        after_inspection_metrics = json.dumps(observed, sort_keys=True)
        restored_records = [
            failure_example.StepExecutionResult.model_validate_json(json.dumps(item))
            for item in restored["values"].get("execution_records", [])
        ]

        continuation_error = None
        if role == "B":
            continuation_error = failure_example.invoke_catching(graph, config)

        final_snapshot = failure_example.snapshot_view(graph.get_state(config))
        final_history = [
            failure_example.snapshot_view(snapshot)
            for snapshot in graph.get_state_history(config)
        ]
        return {
            "role": role,
            "scenario": scenario,
            "pid": os.getpid(),
            "returncode": 0,
            "thread_id": thread_id,
            "question_supplied": role == "A",
            "initial_input_resubmitted": False,
            "failure": error,
            "restored": restored,
            "restored_record_types": [type(item).__name__ for item in restored_records],
            "restored_record_values": [
                item.model_dump(mode="json") for item in restored_records
            ],
            "restored_history": restored_history,
            "repeated_inspection": repeated_inspection,
            "inspection_did_not_execute": before_inspection_metrics
            == after_inspection_metrics,
            "inspection_state_unchanged": restored == repeated_inspection,
            "continuation_failure": continuation_error,
            "final": final_snapshot,
            "final_history": final_history,
            "metrics": observed,
            "runtime_reconstructed": True,
        }


def run_worker(
    role: str, scenario: str, database: str, thread_id: str
) -> dict[str, Any]:
    completed = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            role,
            "--scenario",
            scenario,
            "--database",
            database,
            "--thread-id",
            thread_id,
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"worker {role}/{scenario} exited {completed.returncode}: {completed.stderr}"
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
        raise RuntimeError(f"worker returned malformed output: {completed.stdout!r}")
    result = json.loads(line[len(RESULT_PREFIX) :])
    result["returncode"] = completed.returncode
    return result


def compact_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    values = snapshot["values"]
    return {
        "checkpoint_id": snapshot["checkpoint_id"],
        "parent_checkpoint_id": snapshot["parent_checkpoint_id"],
        "values": {
            "question": values.get("question"),
            "numerical_inputs": values.get("numerical_inputs"),
            "plan": values.get("plan"),
            "mean_result": values.get("mean_result"),
            "percentage_change_result": values.get("percentage_change_result"),
            "execution_records": values.get("execution_records", []),
            "completed_stages": values.get("completed_stages", []),
            "execution_count": values.get("execution_count"),
            "status": values.get("status"),
        },
        "next": snapshot["next"],
        "metadata": snapshot["metadata"],
        "tasks": snapshot["tasks"],
    }


def scenario_workers(scenario: str, roles: str) -> tuple[list[dict[str, Any]], bool]:
    with tempfile.TemporaryDirectory(prefix="aion-82b-") as directory:
        database = str(Path(directory) / "execution.sqlite")
        thread_id = f"82b-{scenario.replace(':', '-')}"
        workers = [run_worker(role, scenario, database, thread_id) for role in roles]
    return workers, not Path(directory).exists()


def summarize(
    scenario: str, workers: list[dict[str, Any]], cleaned: bool
) -> dict[str, Any]:
    by_role = {item["role"]: item for item in workers}
    first = by_role["A"]
    final_worker = by_role["B"]
    after = final_worker["final"]
    return {
        "scenario": scenario,
        "workers": [
            {
                "role": item["role"],
                "pid": item["pid"],
                "returncode": item["returncode"],
                "runtime_reconstructed": item["runtime_reconstructed"],
                "node_entries": item["metrics"]["node_entries"],
                "operation_attempts": item["metrics"]["operation_attempts"],
                "operation_completions": item["metrics"]["operation_completions"],
                "injected_exceptions": item["metrics"]["injected_exceptions"],
            }
            for item in workers
        ],
        "failure": first["failure"],
        "saved_checkpoint_id": first["final"]["checkpoint_id"],
        "restored_checkpoint_id": final_worker["restored"]["checkpoint_id"],
        "checkpoint_preserved_on_restore": first["final"]["checkpoint_id"]
        == final_worker["restored"]["checkpoint_id"],
        "pending_work_preserved": first["final"]["next"]
        == final_worker["restored"]["next"],
        "task_error_preserved": first["final"]["tasks"]
        == final_worker["restored"]["tasks"],
        "committed_values_preserved": first["final"]["values"]
        == final_worker["restored"]["values"],
        "restored_before_continuation": compact_snapshot(final_worker["restored"]),
        "checkpoint_history_on_restore": [
            compact_snapshot(item) for item in final_worker["restored_history"]
        ],
        "history_preserved_on_restore": [
            item["checkpoint_id"] for item in first["final_history"]
        ]
        == [item["checkpoint_id"] for item in final_worker["restored_history"]],
        "restored_record_types": final_worker["restored_record_types"],
        "restored_record_values": final_worker["restored_record_values"],
        "inspection_did_not_execute": final_worker["inspection_did_not_execute"],
        "inspection_state_unchanged": final_worker["inspection_state_unchanged"],
        "continuation_failure": final_worker["continuation_failure"],
        "final": compact_snapshot(after),
        "checkpoint_history_before_restore": [
            compact_snapshot(item) for item in first["final_history"]
        ],
        "checkpoint_history_after_continuation": [
            compact_snapshot(item) for item in final_worker["final_history"]
        ],
        "cleanup": cleaned,
    }


def run_experiment() -> dict[str, Any]:
    before_workers, before_cleaned = scenario_workers(
        "percentage_change:before_operation", "ABC"
    )
    after_workers, after_cleaned = scenario_workers(
        "percentage_change:after_operation", "AB"
    )
    finalise_workers, finalise_cleaned = scenario_workers(
        "finalise:before_return", "AB"
    )
    before = summarize(
        "failure before percentage operation", before_workers[:2], before_cleaned
    )
    completed_restore = before_workers[2]
    before["completed_state_inspection"] = {
        "role": completed_restore["role"],
        "pid": completed_restore["pid"],
        "returncode": completed_restore["returncode"],
        "checkpoint_id": completed_restore["restored"]["checkpoint_id"],
        "matches_worker_b_final": completed_restore["restored"]["checkpoint_id"]
        == before_workers[1]["final"]["checkpoint_id"],
        "state": compact_snapshot(completed_restore["restored"]),
        "restored_record_types": completed_restore["restored_record_types"],
        "restored_record_values": completed_restore["restored_record_values"],
        "operation_attempts": completed_restore["metrics"]["operation_attempts"],
        "inspection_did_not_execute": completed_restore["inspection_did_not_execute"],
        "inspection_state_unchanged": completed_restore["inspection_state_unchanged"],
        "history_matches_worker_b": [
            item["checkpoint_id"] for item in before_workers[1]["final_history"]
        ]
        == [item["checkpoint_id"] for item in completed_restore["restored_history"]],
    }
    after = summarize(
        "failure after percentage operation return", after_workers, after_cleaned
    )
    finalise = summarize("failure in finalisation", finalise_workers, finalise_cleaned)
    rows = []
    for item in (before, after, finalise):
        worker_a, worker_b = item["workers"]
        rows.append(
            {
                "scenario": item["scenario"],
                "persisted_results_before_restart": {
                    "mean": item["restored_before_continuation"]["values"][
                        "mean_result"
                    ],
                    "percentage_change": item["restored_before_continuation"]["values"][
                        "percentage_change_result"
                    ],
                },
                "pending_before_restart": item["restored_before_continuation"]["next"],
                "mean_attempts_across_workers": worker_a["operation_attempts"]["mean"]
                + worker_b["operation_attempts"]["mean"],
                "percentage_attempts_across_workers": worker_a["operation_attempts"][
                    "percentage_change"
                ]
                + worker_b["operation_attempts"]["percentage_change"],
                "committed_records": len(item["final"]["values"]["execution_records"]),
                "repeated_percentage_operation": max(
                    0,
                    worker_a["operation_attempts"]["percentage_change"]
                    + worker_b["operation_attempts"]["percentage_change"]
                    - 1,
                ),
                "final_status": item["final"]["values"]["status"],
                "final_results": {
                    "mean": item["final"]["values"]["mean_result"],
                    "percentage_change": item["final"]["values"][
                        "percentage_change_result"
                    ],
                },
            }
        )
    return {
        "framework": {
            "langgraph": version("langgraph"),
            "langgraph_checkpoint": version("langgraph-checkpoint"),
            "langgraph_checkpoint_sqlite": version("langgraph-checkpoint-sqlite"),
        },
        "continuation_mechanism": "graph.invoke(None, same_thread_config)",
        "before_operation": before,
        "after_operation_return": after,
        "finalisation_failure": finalise,
        "comparison": rows,
        "all_temporary_databases_removed": all(
            (before_cleaned, after_cleaned, finalise_cleaned)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("A", "B", "C"))
    parser.add_argument("--scenario", default="percentage_change:before_operation")
    parser.add_argument("--database")
    parser.add_argument("--thread-id", default="82b-worker")
    args = parser.parse_args()
    if args.worker:
        print(
            RESULT_PREFIX
            + json.dumps(
                worker(args.worker, args.scenario, args.database, args.thread_id),
                default=str,
            )
        )
        return
    print(json.dumps(run_experiment(), indent=2, default=str))


if __name__ == "__main__":
    main()
