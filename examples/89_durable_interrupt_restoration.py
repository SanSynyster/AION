"""Explore SQLite restoration of suspended sequential graph execution."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import ValidationError

EXAMPLES = Path(__file__).resolve().parent
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))
_spec = importlib.util.spec_from_file_location(
    "aion_80c_workflow", EXAMPLES / "88_sequential_interrupts.py"
)
assert _spec is not None and _spec.loader is not None
workflow = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = workflow
_spec.loader.exec_module(workflow)

RESULT_PREFIX = "AION80D_RESULT="
TIMEOUT_SECONDS = 30
PRIMARY_THREAD = "durable-interrupt-research-001"
SECONDARY_THREAD = "durable-interrupt-research-002"
INVALID_THREAD = "durable-interrupt-invalid-control"


def snapshot_summary(snapshot) -> dict[str, Any]:
    values = snapshot.values
    interrupts = [
        {
            "id": item.id,
            "value": item.value,
            "response_schema": item.response_schema,
        }
        for task in snapshot.tasks
        for item in task.interrupts
    ]
    return {
        "checkpoint_id": snapshot.config["configurable"].get("checkpoint_id"),
        "parent_checkpoint_id": (
            snapshot.parent_config["configurable"].get("checkpoint_id")
            if snapshot.parent_config
            else None
        ),
        "values": values,
        "next": snapshot.next,
        "interrupts": interrupts,
        "tasks": [
            {"name": task.name, "interrupts": len(task.interrupts), "error": task.error}
            for task in snapshot.tasks
        ],
        "metadata": snapshot.metadata,
    }


def pending_interrupt(snapshot):
    pending = [item for task in snapshot.tasks for item in task.interrupts]
    if len(pending) != 1:
        raise RuntimeError(
            f"Expected exactly one pending interrupt, found {len(pending)}"
        )
    return pending[0]


def resume_if_current(
    graph, config, requested_id: str, response: Any
) -> dict[str, Any]:
    before = graph.get_state(config)
    actual = pending_interrupt(before)
    if actual.id != requested_id:
        return {
            "accepted": False,
            "current_interrupt_id": actual.id,
            "reason": "requested interrupt is not currently pending",
        }
    return {
        "accepted": True,
        "result": graph.invoke(Command(resume={requested_id: response}), config),
    }


class InvalidControlState(TypedDict, total=False):
    accepted: dict[str, Any]


def build_invalid_control(saver: SqliteSaver, calls: dict[str, int]):
    def wait_for_clarification(_: InvalidControlState) -> dict[str, Any]:
        calls["entries"] += 1
        response = interrupt(
            {"kind": "durable-validation-control"},
            response_schema=workflow.ResearchClarification,
        )
        calls["returned"] += 1
        typed = workflow.ResearchClarification.model_validate(response)
        return {"accepted": typed.model_dump(mode="json")}

    builder = StateGraph(InvalidControlState)
    builder.add_node("wait_for_clarification", wait_for_clarification)
    builder.add_edge(START, "wait_for_clarification")
    builder.add_edge("wait_for_clarification", END)
    return builder.compile(checkpointer=saver)


def invalid_control_valid_response() -> dict[str, Any]:
    return {
        "research_scope": "Restart validation control",
        "strategy": "focused",
        "comparison_metrics": [],
        "publication_year_from": None,
        "peer_reviewed_only": False,
        "maximum_sources": 2,
    }


def worker_a(database: str) -> dict[str, Any]:
    pid = __import__("os").getpid()
    with SqliteSaver.from_conn_string(database) as saver:
        primary_metrics = workflow.fresh_metrics()
        graph = workflow.build_primary_graph(saver, primary_metrics)
        primary_config = {"configurable": {"thread_id": PRIMARY_THREAD}}
        initial = graph.invoke({"question": workflow.QUESTION}, primary_config)
        primary_snapshot = graph.get_state(primary_config)
        primary_history = list(graph.get_state_history(primary_config))

        secondary_metrics = workflow.fresh_metrics()
        secondary_graph = workflow.build_primary_graph(saver, secondary_metrics)
        secondary_config = {"configurable": {"thread_id": SECONDARY_THREAD}}
        secondary_initial = secondary_graph.invoke(
            {
                "question": "How do reproducibility practices differ across research fields?"
            },
            secondary_config,
        )
        secondary_snapshot = secondary_graph.get_state(secondary_config)
    return {
        "role": "A",
        "pid": pid,
        "python": sys.version.split()[0],
        "primary_initial_result": {
            "status": initial.get("status"),
            "interrupt_id": initial["__interrupt__"][0].id,
        },
        "primary_snapshot": snapshot_summary(primary_snapshot),
        "primary_history_ids": [
            item.config["configurable"].get("checkpoint_id") for item in primary_history
        ],
        "primary_metrics": primary_metrics,
        "secondary_snapshot": snapshot_summary(secondary_snapshot),
        "secondary_interrupt_id": secondary_initial["__interrupt__"][0].id,
        "secondary_metrics": secondary_metrics,
        "exit": "normal",
    }


def worker_b(database: str) -> dict[str, Any]:
    pid = __import__("os").getpid()
    with SqliteSaver.from_conn_string(database) as saver:
        metrics = workflow.fresh_metrics()
        graph = workflow.build_primary_graph(saver, metrics)
        config = {"configurable": {"thread_id": PRIMARY_THREAD}}
        restored = graph.get_state(config)
        restored_history = list(graph.get_state_history(config))
        pending = pending_interrupt(restored)
        inspection_node_entries = dict(metrics["node_entries"])
        guarded = resume_if_current(
            graph, config, pending.id, workflow.valid_comparative()
        )
        suspended_plan = graph.get_state(config)
        plan_history = list(graph.get_state_history(config))

        secondary_config = {"configurable": {"thread_id": SECONDARY_THREAD}}
        secondary = graph.get_state(secondary_config)

        invalid_metrics = {"entries": 0, "returned": 0}
        invalid_graph = build_invalid_control(saver, invalid_metrics)
        invalid_config = {"configurable": {"thread_id": INVALID_THREAD}}
        invalid_graph.invoke({}, invalid_config)
        invalid_pending = pending_interrupt(invalid_graph.get_state(invalid_config))
        invalid_snapshot = invalid_graph.get_state(invalid_config)
    return {
        "role": "B",
        "pid": pid,
        "python": sys.version.split()[0],
        "restored": snapshot_summary(restored),
        "restored_history_ids": [
            item.config["configurable"].get("checkpoint_id")
            for item in restored_history
        ],
        "pending_id": pending.id,
        "pending_payload": pending.value,
        "pending_schema": pending.response_schema,
        "inspection_metrics": metrics,
        "node_entries_before_resume": inspection_node_entries,
        "guarded_resume_accepted": guarded["accepted"],
        "plan_suspension": snapshot_summary(suspended_plan),
        "plan_history_ids": [
            item.config["configurable"].get("checkpoint_id") for item in plan_history
        ],
        "plan_pending_id": pending_interrupt(suspended_plan).id,
        "primary_metrics": metrics,
        "secondary_snapshot": snapshot_summary(secondary),
        "secondary_metrics": workflow.fresh_metrics(),
        "invalid_control": {
            "snapshot": snapshot_summary(invalid_snapshot),
            "pending_id": invalid_pending.id,
            "metrics": invalid_metrics,
        },
        "exit": "normal",
    }


def worker_c(database: str) -> dict[str, Any]:
    pid = __import__("os").getpid()
    with SqliteSaver.from_conn_string(database) as saver:
        metrics = workflow.fresh_metrics()
        graph = workflow.build_primary_graph(saver, metrics)
        config = {"configurable": {"thread_id": PRIMARY_THREAD}}
        restored = graph.get_state(config)
        pending = pending_interrupt(restored)
        inspection_node_entries = dict(metrics["node_entries"])
        history = list(graph.get_state_history(config))
        stale_id = next(
            item.id
            for snapshot in history
            if snapshot.next == ("request_clarification",)
            for task in snapshot.tasks
            for item in task.interrupts
        )
        stale_before = snapshot_summary(graph.get_state(config))
        node_entries_before = dict(metrics["node_entries"])
        stale_guard = resume_if_current(
            graph,
            config,
            stale_id,
            {"decision": "approve", "revision_note": None},
        )
        stale_after = graph.get_state(config)
        stale_guard_unchanged = (
            stale_guard["accepted"] is False
            and stale_after.config["configurable"]["checkpoint_id"]
            == stale_before["checkpoint_id"]
            and node_entries_before == metrics["node_entries"]
        )
        plan_response = {"decision": "approve", "revision_note": None}
        resumed = resume_if_current(graph, config, pending.id, plan_response)
        preferences_snapshot = graph.get_state(config)
        preferences_history = list(graph.get_state_history(config))

        secondary_config = {"configurable": {"thread_id": SECONDARY_THREAD}}
        secondary = graph.get_state(secondary_config)

        invalid_metrics = {"entries": 0, "returned": 0}
        invalid_graph = build_invalid_control(saver, invalid_metrics)
        invalid_config = {"configurable": {"thread_id": INVALID_THREAD}}
        invalid_before = invalid_graph.get_state(invalid_config)
        invalid_pending = pending_interrupt(invalid_before)
        try:
            invalid_graph.invoke(
                Command(resume={invalid_pending.id: {"research_scope": "bad"}}),
                invalid_config,
            )
        except ValidationError as exc:
            invalid_failure = {
                "type": type(exc).__name__,
                "error_count": len(exc.errors()),
            }
        else:
            invalid_failure = {"type": None}
        after_invalid = invalid_graph.get_state(invalid_config)
        invalid_corrected = invalid_graph.invoke(
            Command(resume={invalid_pending.id: invalid_control_valid_response()}),
            invalid_config,
        )
        invalid_after = invalid_graph.get_state(invalid_config)
    return {
        "role": "C",
        "pid": pid,
        "python": sys.version.split()[0],
        "restored_plan_state": snapshot_summary(restored),
        "restored_history_ids": [
            item.config["configurable"].get("checkpoint_id") for item in history
        ],
        "restored_plan_pending_id": pending.id,
        "node_entries_before_resume": inspection_node_entries,
        "stale_clarification_id": stale_id,
        "stale_guard": stale_guard,
        "stale_guard_unchanged": stale_guard_unchanged,
        "current_resume_accepted": resumed["accepted"],
        "preferences_suspension": snapshot_summary(preferences_snapshot),
        "preferences_history_ids": [
            item.config["configurable"].get("checkpoint_id")
            for item in preferences_history
        ],
        "preferences_pending_id": pending_interrupt(preferences_snapshot).id,
        "primary_metrics": metrics,
        "secondary_snapshot": snapshot_summary(secondary),
        "invalid_control": {
            "before": snapshot_summary(invalid_before),
            "failure": invalid_failure,
            "after_invalid": snapshot_summary(after_invalid),
            "corrected": invalid_corrected,
            "final": snapshot_summary(invalid_after),
            "metrics": invalid_metrics,
        },
        "exit": "normal",
    }


def worker_d(database: str) -> dict[str, Any]:
    pid = __import__("os").getpid()
    with SqliteSaver.from_conn_string(database) as saver:
        metrics = workflow.fresh_metrics()
        graph = workflow.build_primary_graph(saver, metrics)
        config = {"configurable": {"thread_id": PRIMARY_THREAD}}
        restored = graph.get_state(config)
        pending = pending_interrupt(restored)
        restored_history = list(graph.get_state_history(config))
        inspection_node_entries = dict(metrics["node_entries"])
        response = {
            "format": "detailed",
            "include_limitations": True,
            "include_methodology": True,
        }
        resumed = resume_if_current(graph, config, pending.id, response)
        final = graph.get_state(config)
        final_history = list(graph.get_state_history(config))
    return {
        "role": "D",
        "pid": pid,
        "python": sys.version.split()[0],
        "restored": snapshot_summary(restored),
        "restored_history_ids": [
            item.config["configurable"].get("checkpoint_id")
            for item in restored_history
        ],
        "pending_id": pending.id,
        "node_entries_before_resume": inspection_node_entries,
        "resume_accepted": resumed["accepted"],
        "final": snapshot_summary(final),
        "final_history_ids": [
            item.config["configurable"].get("checkpoint_id") for item in final_history
        ],
        "primary_metrics": metrics,
        "exit": "normal",
    }


def worker_e(database: str) -> dict[str, Any]:
    pid = __import__("os").getpid()
    with SqliteSaver.from_conn_string(database) as saver:
        metrics = workflow.fresh_metrics()
        graph = workflow.build_primary_graph(saver, metrics)
        primary_config = {"configurable": {"thread_id": PRIMARY_THREAD}}
        latest = graph.get_state(primary_config)
        history = list(graph.get_state_history(primary_config))
        parent_configs = [item.parent_config for item in history if item.parent_config]
        parents_resolve = all(
            graph.get_state(parent).config["configurable"].get("checkpoint_id")
            == parent["configurable"].get("checkpoint_id")
            for parent in parent_configs
        )
        stage_states = []
        for snapshot in history:
            values = snapshot.values
            if (
                snapshot.next == ("request_clarification",)
                or snapshot.next == ("request_plan_decision",)
                or snapshot.next == ("request_synthesis_preferences",)
                or values.get("status") == "completed"
            ):
                stage_states.append(snapshot_summary(snapshot))
        secondary_config = {"configurable": {"thread_id": SECONDARY_THREAD}}
        secondary = graph.get_state(secondary_config)
        secondary_history = list(graph.get_state_history(secondary_config))
    return {
        "role": "E",
        "pid": pid,
        "python": sys.version.split()[0],
        "primary_final": snapshot_summary(latest),
        "primary_history_ids": [
            item.config["configurable"].get("checkpoint_id") for item in history
        ],
        "historical_stage_states": stage_states,
        "parents_resolve": parents_resolve,
        "secondary_final": snapshot_summary(secondary),
        "secondary_history_ids": [
            item.config["configurable"].get("checkpoint_id")
            for item in secondary_history
        ],
        "inspection_metrics": metrics,
        "exit": "normal",
    }


WORKERS = {"A": worker_a, "B": worker_b, "C": worker_c, "D": worker_d, "E": worker_e}


def run_worker(role: str, database: str) -> tuple[dict[str, Any], str, int]:
    completed = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            role,
            "--database",
            database,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Worker {role} exited {completed.returncode}.\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    lines = [
        line for line in completed.stdout.splitlines() if line.startswith(RESULT_PREFIX)
    ]
    if len(lines) != 1:
        raise RuntimeError(
            f"Worker {role} produced {len(lines)} structured result lines.\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    return (
        json.loads(lines[0][len(RESULT_PREFIX) :]),
        completed.stderr,
        completed.returncode,
    )


def run_experiment() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="aion-80d-") as directory:
        database = str(Path(directory) / "interrupts.sqlite")
        workers = {}
        diagnostics = {}
        for role in "ABCDE":
            workers[role], diagnostics[role], returncode = run_worker(role, database)
            workers[role]["returncode"] = returncode
        db_existed_across_workers = Path(database).exists()
        primary_counts: dict[str, int] = {}
        per_worker_entries: dict[str, dict[str, int]] = {}
        synthetic_operations = 0
        for role in "ABCD":
            result = workers[role]["primary_metrics"]
            per_worker_entries[role] = dict(result["node_entries"])
            for node, count in result["node_entries"].items():
                primary_counts[node] = primary_counts.get(node, 0) + count
            synthetic_operations += result["synthetic_research_operations"]
        a, b, c, d, e = (workers[role] for role in "ABCDE")
        a_interrupt = a["primary_snapshot"]["interrupts"][0]
        b_interrupt = b["restored"]["interrupts"][0]
        b_plan_interrupt = b["plan_suspension"]["interrupts"][0]
        c_plan_interrupt = c["restored_plan_state"]["interrupts"][0]
        c_preferences_interrupt = c["preferences_suspension"]["interrupts"][0]
        d_preferences_interrupt = d["restored"]["interrupts"][0]
        comparisons = {
            "clarification_checkpoint_preserved": a["primary_snapshot"]["checkpoint_id"]
            == b["restored"]["checkpoint_id"],
            "clarification_interrupt_id_preserved": a_interrupt["id"]
            == b_interrupt["id"],
            "clarification_payload_preserved": a_interrupt["value"]
            == b_interrupt["value"],
            "clarification_schema_preserved": a_interrupt["response_schema"]
            == b_interrupt["response_schema"],
            "clarification_state_preserved": a["primary_snapshot"]["values"]
            == b["restored"]["values"],
            "clarification_history_preserved": a["primary_history_ids"]
            == b["restored_history_ids"],
            "plan_checkpoint_preserved": b["plan_suspension"]["checkpoint_id"]
            == c["restored_plan_state"]["checkpoint_id"],
            "plan_interrupt_id_preserved": b_plan_interrupt["id"]
            == c_plan_interrupt["id"],
            "plan_payload_and_schema_preserved": b_plan_interrupt["value"]
            == c_plan_interrupt["value"]
            and b_plan_interrupt["response_schema"]
            == c_plan_interrupt["response_schema"],
            "plan_state_preserved": b["plan_suspension"]["values"]
            == c["restored_plan_state"]["values"],
            "plan_history_preserved": b["plan_history_ids"]
            == c["restored_history_ids"],
            "preferences_checkpoint_preserved": c["preferences_suspension"][
                "checkpoint_id"
            ]
            == d["restored"]["checkpoint_id"],
            "preferences_interrupt_id_preserved": c_preferences_interrupt["id"]
            == d_preferences_interrupt["id"],
            "preferences_payload_and_schema_preserved": c_preferences_interrupt["value"]
            == d_preferences_interrupt["value"]
            and c_preferences_interrupt["response_schema"]
            == d_preferences_interrupt["response_schema"],
            "preferences_state_preserved": c["preferences_suspension"]["values"]
            == d["restored"]["values"],
            "preferences_history_preserved": c["preferences_history_ids"]
            == d["restored_history_ids"],
            "completed_checkpoint_preserved": d["final"]["checkpoint_id"]
            == e["primary_final"]["checkpoint_id"],
            "completed_state_preserved": d["final"]["values"]
            == e["primary_final"]["values"],
            "completed_history_preserved": d["final_history_ids"]
            == e["primary_history_ids"],
            "secondary_thread_preserved": a["secondary_snapshot"]["checkpoint_id"]
            == e["secondary_final"]["checkpoint_id"]
            and a["secondary_snapshot"]["values"] == e["secondary_final"]["values"]
            and a["secondary_snapshot"]["interrupts"]
            == e["secondary_final"]["interrupts"],
            "secondary_unchanged_during_primary_continuation": all(
                item["secondary_snapshot"]["checkpoint_id"]
                == a["secondary_snapshot"]["checkpoint_id"]
                and item["secondary_snapshot"]["values"]
                == a["secondary_snapshot"]["values"]
                for item in (b, c)
            ),
            "stale_guard_rejected_without_node_execution": c["stale_guard_unchanged"],
            "history_parent_references_resolve": e["parents_resolve"],
        }
        report = {
            "workers": workers,
            "diagnostics": diagnostics,
            "primary_node_entries": primary_counts,
            "per_worker_node_entries": per_worker_entries | {"E": {}},
            "primary_total_node_entries": sum(primary_counts.values()),
            "primary_synthetic_operations": synthetic_operations,
            "comparisons": comparisons,
            "database_existed_before_cleanup": db_existed_across_workers,
        }
    report["temporary_directory_removed"] = not Path(directory).exists()
    return report


def worker_main(arguments: list[str]) -> None:
    role = arguments[arguments.index("--worker") + 1]
    database = arguments[arguments.index("--database") + 1]
    result = WORKERS[role](database)
    print(RESULT_PREFIX + json.dumps(result, default=str, sort_keys=True))


def main() -> None:
    report = run_experiment()
    print("=== Durable interrupt restoration across processes ===")
    print(
        {
            "processes": {
                role: {
                    "pid": item["pid"],
                    "python": item["python"],
                    "exit": item["exit"],
                    "returncode": item["returncode"],
                }
                for role, item in report["workers"].items()
            },
            "diagnostics": {
                role: value.strip()
                for role, value in report["diagnostics"].items()
                if value.strip()
            },
            "suspended_checkpoint_ids": [
                report["workers"]["A"]["primary_snapshot"]["checkpoint_id"],
                report["workers"]["B"]["plan_suspension"]["checkpoint_id"],
                report["workers"]["C"]["preferences_suspension"]["checkpoint_id"],
            ],
            "restored_checkpoint_ids": [
                report["workers"]["B"]["restored"]["checkpoint_id"],
                report["workers"]["C"]["restored_plan_state"]["checkpoint_id"],
                report["workers"]["D"]["restored"]["checkpoint_id"],
                report["workers"]["E"]["primary_final"]["checkpoint_id"],
            ],
            "restoration_comparisons": report["comparisons"],
            "suspensions": {
                role: {
                    "checkpoint_id": snapshot["checkpoint_id"],
                    "interrupts": snapshot["interrupts"],
                    "next": snapshot["next"],
                    "execution_count": snapshot["values"].get("execution_count"),
                }
                for role, snapshot in {
                    "A": report["workers"]["A"]["primary_snapshot"],
                    "B": report["workers"]["B"]["plan_suspension"],
                    "C": report["workers"]["C"]["preferences_suspension"],
                }.items()
            },
            "primary_node_entries": report["primary_node_entries"],
            "per_worker_node_entries": report["per_worker_node_entries"],
            "restoration_inspection_node_entries": {
                "B": report["workers"]["B"]["node_entries_before_resume"],
                "C": report["workers"]["C"]["node_entries_before_resume"],
                "D": report["workers"]["D"]["node_entries_before_resume"],
                "E": report["workers"]["E"]["inspection_metrics"]["node_entries"],
            },
            "primary_total_node_entries": report["primary_total_node_entries"],
            "primary_synthetic_operations": report["primary_synthetic_operations"],
            "final_application_state": report["workers"]["E"]["primary_final"][
                "values"
            ],
            "secondary_state": {
                "checkpoint_id": report["workers"]["E"]["secondary_final"][
                    "checkpoint_id"
                ],
                "values": report["workers"]["E"]["secondary_final"]["values"],
                "next": report["workers"]["E"]["secondary_final"]["next"],
                "interrupt_ids": [
                    item["id"]
                    for item in report["workers"]["E"]["secondary_final"]["interrupts"]
                ],
            },
            "stale_identity_guard": report["workers"]["C"]["stale_guard_unchanged"],
            "invalid_response_control": report["workers"]["C"]["invalid_control"][
                "failure"
            ],
            "invalid_response_node_counts": report["workers"]["C"]["invalid_control"][
                "metrics"
            ],
            "historical_stages": [
                {
                    "checkpoint_id": item["checkpoint_id"],
                    "status": item["values"].get("status"),
                    "next": item["next"],
                    "pending_interrupt_count": len(item["interrupts"]),
                    "synthetic_findings_present": "synthetic_findings"
                    in item["values"],
                    "final_report_present": "final_report" in item["values"],
                }
                for item in report["workers"]["E"]["historical_stage_states"]
            ],
            "history_parent_refs_resolve": report["workers"]["E"]["parents_resolve"],
            "db_removed": report["temporary_directory_removed"],
        }
    )


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker_main(sys.argv)
    else:
        main()
