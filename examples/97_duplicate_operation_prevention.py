"""Recovery-aware reuse of durably completed AION numerical operations."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

EXAMPLE_DIR = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "completed_action_tracking", EXAMPLE_DIR / "96_completed_action_tracking.py"
)
tracking = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(tracking)
base = tracking.base
OperationStore = tracking.OperationStore
StepExecutionResult = tracking.StepExecutionResult
from aion.plan_executor import NumericalResultOutput


class RecoveryStore(OperationStore):
    """82C's store plus a narrow completed-result applicability check."""

    def __init__(self, path: str | Path, counters: dict[str, int] | None = None):
        super().__init__(path, counters)
        self.observations: list[dict[str, Any]] = []

    @staticmethod
    def _same_record(row: dict[str, Any], expected: dict[str, Any]) -> bool:
        return all(
            row[key] == expected[key]
            for key in (
                "investigation_id",
                "logical_operation_id",
                "step_id",
                "operation_type",
                "representation_version",
                "planned_inputs",
                "resolved_inputs",
                "dependency_references",
            )
        )

    def recovery_decision(
        self,
        investigation_id: str,
        step_id: str,
        operation_type: str,
        planned_inputs: dict[str, Any],
        resolved_inputs: dict[str, Any],
        dependency_references: list[dict[str, Any]],
        representation_version: str,
    ) -> dict[str, Any]:
        expected = {
            "investigation_id": investigation_id,
            "logical_operation_id": self.logical_id(investigation_id, step_id),
            "step_id": step_id,
            "operation_type": operation_type,
            "representation_version": representation_version,
            "planned_inputs": planned_inputs,
            "resolved_inputs": resolved_inputs,
            "dependency_references": dependency_references,
        }
        rows = self.list_logical_operation(expected["logical_operation_id"])
        if not rows:
            decision = {"decision": "dispatch_new_operation"}
        elif any(not self._same_record(row, expected) for row in rows):
            decision = {"decision": "blocked_representation_mismatch"}
        elif any(row["terminal_kind"] is None for row in rows):
            decision = {"decision": "blocked_unresolved_attempt"}
        else:
            completed = [row for row in rows if row["terminal_kind"] == "completed"]
            failed = [
                row for row in rows if row["terminal_kind"] == "confirmed_failure"
            ]
            if not completed and failed:
                decision = {"decision": "blocked_confirmed_failure"}
            elif not completed:
                decision = {"decision": "blocked_inconsistent_completed_results"}
            else:
                values = []
                valid = True
                for row in completed:
                    record = row["execution_record"]
                    try:
                        number = row["result"]["value"]
                        typed_output = NumericalResultOutput(
                            output_type="numerical_result", value=number
                        )
                        valid = valid and (
                            record is not None
                            and record.status == "completed"
                            and record.step_id == step_id
                            and record.action == operation_type
                            and record.output_type == "numerical_result"
                            and typed_output.value == number
                        )
                        values.append(typed_output.value)
                    except (KeyError, TypeError, ValueError):
                        valid = False
                if not valid or any(value != values[0] for value in values[1:]):
                    decision = {"decision": "blocked_inconsistent_completed_results"}
                else:
                    selected = completed[0]
                    decision = {
                        "decision": "reuse_completed_result",
                        "attempt_id": selected["attempt_id"],
                        "record": selected,
                    }
        self.observations.append(
            {
                "logical_operation_id": expected["logical_operation_id"],
                "decision": decision["decision"],
            }
        )
        return decision


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _run(
    checkpointer: Any, store: Any, investigation_id: str, fault=None, resume=False
):
    metrics = base.metrics()
    graph = base.build_graph(checkpointer, metrics, fault, store, investigation_id)
    config = _config(investigation_id)
    error = base.invoke_catching(
        graph, config, None if resume else base.initial_state()
    )
    return graph, config, error, metrics


def _tracking_only_control() -> dict[str, Any]:
    """Matched 82C behavior: no recovery_decision method is supplied."""
    with tempfile.TemporaryDirectory(prefix="aion-82d-tracking-") as directory:
        store = OperationStore(Path(directory) / "operations.sqlite")
        graph, config, error, metrics = _run(
            InMemorySaver(),
            store,
            "82d-tracking",
            base.Fault("percentage_change", "after_operation"),
        )
        boundary = graph.get_state(config)
        first_attempts = len(
            store.list_operation_attempts("82d-tracking", "percentage_change")
        )
        continuation_error = base.invoke_catching(graph, config, None)
        records = store.list_operation_attempts("82d-tracking", "percentage_change")
        operation_path = Path(directory) / "operations.sqlite"
        matching_recovery = RecoveryStore(operation_path)
        expected = records[0]
        multiple_decision = matching_recovery.recovery_decision(
            "82d-tracking",
            "percentage_change",
            "calculate_percentage_change",
            expected["planned_inputs"],
            expected["resolved_inputs"],
            expected["dependency_references"],
            expected["representation_version"],
        )
        result = {
            "initial_error": error,
            "boundary_pending": boundary.next,
            "continuation_error": continuation_error,
            "dispatches": metrics["operation_attempts"]["percentage_change"],
            "attempt_count": len(records),
            "initial_attempt_count": first_attempts,
            "repeated_operations": max(0, len(records) - 1),
            "final_result": graph.get_state(config).values.get(
                "percentage_change_result"
            ),
            "final_status": graph.get_state(config).values.get("status"),
            "multiple_completed_recovery_decision": multiple_decision["decision"],
            "selected_original_attempt_id": multiple_decision.get("attempt_id"),
            "attempt_ids": [row["attempt_id"] for row in records],
            "all_tracking_attempts_preserved": len(
                matching_recovery.list_operation_attempts(
                    "82d-tracking", "percentage_change"
                )
            ),
        }
        matching_recovery.close()
        store.close()
        return result


def _successful_baseline() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="aion-82d-baseline-") as directory:
        store = RecoveryStore(Path(directory) / "operations.sqlite")
        graph, config, error, metrics = _run(InMemorySaver(), store, "82d-baseline")
        state = graph.get_state(config).values
        rows = store.list_investigation("82d-baseline")
        result = {
            "error": error,
            "status": state.get("status"),
            "results": {
                "mean": state.get("mean_result"),
                "percentage_change": state.get("percentage_change_result"),
            },
            "dispatches": metrics["operation_attempts"],
            "reuses": metrics["reused_results"],
            "attempt_count": len(rows),
        }
        store.close()
        return result


def _recovery_case() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="aion-82d-memory-") as directory:
        store = RecoveryStore(Path(directory) / "operations.sqlite")
        metrics = base.metrics()
        fault = base.Fault("percentage_change", "after_operation")
        graph = base.build_graph(InMemorySaver(), metrics, fault, store, "82d-reuse")
        config = _config("82d-reuse")
        initial_error = base.invoke_catching(graph, config, base.initial_state())
        failed = graph.get_state(config)
        before_records = store.list_operation_attempts("82d-reuse", "percentage_change")
        original_attempt_id = before_records[0]["attempt_id"]
        continuation_error = base.invoke_catching(graph, config, None)
        final = graph.get_state(config)
        records = store.list_operation_attempts("82d-reuse", "percentage_change")
        answer = {
            "initial_error": initial_error,
            "failed_checkpoint_id": failed.config["configurable"]["checkpoint_id"],
            "pending_before_resume": failed.next,
            "checkpoint_values_before_resume": failed.values,
            "stored_inputs": before_records[0]["resolved_inputs"],
            "original_attempt_id": original_attempt_id,
            "continuation_error": continuation_error,
            "metrics": metrics,
            "final_state": final.values,
            "final_pending": final.next,
            "dispatches": metrics["operation_attempts"],
            "node_entries": metrics["node_entries"],
            "reused_results": metrics["reused_results"],
            "recovery_decisions": metrics["recovery_decisions"],
            "attempt_ids_after_resume": [row["attempt_id"] for row in records],
            "attempt_count_after_resume": len(records),
            "original_record_after_resume": store.get_attempt(original_attempt_id),
        }
        store.close()
        return answer


def _durable_worker(
    role: str, checkpoint_path: str, operation_path: str, investigation_id: str
):
    counters = {"attempt_records_created": 0, "terminal_outcomes_recorded": 0}
    store = RecoveryStore(operation_path, counters)
    try:
        with SqliteSaver.from_conn_string(checkpoint_path) as saver:
            metrics = base.metrics()
            graph = base.build_graph(
                saver,
                metrics,
                base.Fault("percentage_change", "after_operation")
                if role == "worker_a"
                else None,
                store,
                investigation_id,
            )
            config = _config(investigation_id)
            error = None
            pre_resume = None
            if role == "worker_a":
                error = base.invoke_catching(graph, config, base.initial_state())
            elif role == "worker_b":
                before = graph.get_state(config)
                pre_resume = {
                    "snapshot": base.snapshot_view(before),
                    "state": before.values,
                    "operation_records": store.list_investigation(investigation_id),
                }
                error = base.invoke_catching(graph, config, None)
            snapshot = graph.get_state(config)
            return {
                "role": role,
                "pid": os.getpid(),
                "error": error,
                "pre_resume": pre_resume,
                "state": snapshot.values,
                "snapshot": base.snapshot_view(snapshot),
                "metrics": metrics,
                "operation_records": store.list_investigation(investigation_id),
                "attempt_count": len(
                    store.list_operation_attempts(investigation_id, "percentage_change")
                ),
            }
    finally:
        store.close()


def _launch_worker(
    role: str, checkpoint_path: str, operation_path: str, investigation_id: str
):
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        role,
        checkpoint_path,
        operation_path,
        investigation_id,
    ]
    completed = subprocess.run(
        command, capture_output=True, text=True, timeout=30, check=False
    )
    if completed.returncode:
        raise RuntimeError(
            f"{role} failed ({completed.returncode}): {completed.stderr}"
        )
    line = next(
        (
            item[7:]
            for item in completed.stdout.splitlines()
            if item.startswith("RESULT:")
        ),
        None,
    )
    if line is None:
        raise RuntimeError(f"{role} emitted no summary: {completed.stdout}")
    return json.loads(line)


def durable_reuse_control() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="aion-82d-durable-") as directory:
        checkpoint = str(Path(directory) / "graph.sqlite")
        operations = str(Path(directory) / "operations.sqlite")
        a = _launch_worker("worker_a", checkpoint, operations, "82d-durable")
        b = _launch_worker("worker_b", checkpoint, operations, "82d-durable")
        c = _launch_worker("worker_c", checkpoint, operations, "82d-durable")
        result = {"worker_a": a, "worker_b": b, "worker_c": c}
    result["cleanup"] = not Path(checkpoint).exists() and not Path(operations).exists()
    return result


def _applicability_controls() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="aion-82d-applicability-") as directory:
        store = RecoveryStore(Path(directory) / "operations.sqlite")
        record = StepExecutionResult(
            step_id="percentage_change",
            action="calculate_percentage_change",
            status="completed",
            output_type="numerical_result",
            output_count=1,
            run_id="applicability",
        )
        attempt = store.create_attempt(
            "same",
            "percentage_change",
            "calculate_percentage_change",
            {
                "old_value": {
                    "step_id": "mean",
                    "output_type": "numerical_result",
                    "selection": "first_result",
                },
                "new_value": 92.0,
            },
            {"old_value": 80.0, "new_value": 92.0},
            [
                {
                    "step_id": "mean",
                    "output_type": "numerical_result",
                    "selection": "first_result",
                    "source_operation_id": "same:mean:v1",
                }
            ],
        )
        store.record_success(attempt, 15.0, record)
        unchanged = store.recovery_decision(
            "same",
            "percentage_change",
            "calculate_percentage_change",
            {
                "old_value": {
                    "step_id": "mean",
                    "output_type": "numerical_result",
                    "selection": "first_result",
                },
                "new_value": 92.0,
            },
            {"old_value": 80.0, "new_value": 92.0},
            [
                {
                    "step_id": "mean",
                    "output_type": "numerical_result",
                    "selection": "first_result",
                    "source_operation_id": "same:mean:v1",
                }
            ],
            "v1",
        )
        unchanged_repeat = store.recovery_decision(
            "same",
            "percentage_change",
            "calculate_percentage_change",
            {
                "old_value": {
                    "step_id": "mean",
                    "output_type": "numerical_result",
                    "selection": "first_result",
                },
                "new_value": 92.0,
            },
            {"old_value": 80.0, "new_value": 92.0},
            [
                {
                    "step_id": "mean",
                    "output_type": "numerical_result",
                    "selection": "first_result",
                    "source_operation_id": "same:mean:v1",
                }
            ],
            "v1",
        )
        repeated_inspection_count = len(
            store.list_operation_attempts("same", "percentage_change")
        )
        changed_input = store.recovery_decision(
            "same",
            "percentage_change",
            "calculate_percentage_change",
            {},
            {"old_value": 80.0, "new_value": 96.0},
            [],
            "v1",
        )
        changed_action = store.recovery_decision(
            "same",
            "percentage_change",
            "calculate_mean",
            {},
            {"old_value": 80.0, "new_value": 92.0},
            [],
            "v1",
        )
        changed_dependency = store.recovery_decision(
            "same",
            "percentage_change",
            "calculate_percentage_change",
            {
                "old_value": {
                    "step_id": "mean",
                    "output_type": "numerical_result",
                    "selection": "first_result",
                },
                "new_value": 92.0,
            },
            {"old_value": 80.0, "new_value": 92.0},
            [
                {
                    "step_id": "mean",
                    "output_type": "numerical_result",
                    "selection": "first_result",
                    "source_operation_id": "other:mean:v1",
                }
            ],
            "v1",
        )
        isolated = store.recovery_decision(
            "different-investigation",
            "percentage_change",
            "calculate_percentage_change",
            {},
            {"old_value": 80.0, "new_value": 92.0},
            [],
            "v1",
        )
        # Incomplete attempt: both pre-dispatch and post-return/no-outcome records are unresolved.
        pending_store = RecoveryStore(Path(directory) / "pending.sqlite")
        pending_store.create_attempt(
            "pending",
            "percentage_change",
            "calculate_percentage_change",
            {},
            {"old_value": 80.0, "new_value": 92.0},
            [],
        )
        pending = pending_store.recovery_decision(
            "pending",
            "percentage_change",
            "calculate_percentage_change",
            {},
            {"old_value": 80.0, "new_value": 92.0},
            [],
            "v1",
        )
        # Confirmed failure remains distinguishable from an incomplete attempt.
        failed_store = RecoveryStore(Path(directory) / "failed.sqlite")
        failed_id = failed_store.create_attempt(
            "failed",
            "percentage_change",
            "calculate_percentage_change",
            {},
            {"old_value": 0.0, "new_value": 92.0},
            [],
        )
        failed_record = StepExecutionResult(
            step_id="percentage_change",
            action="calculate_percentage_change",
            status="failed",
            failure_category="invalid_operation_input",
        )
        failed_store.record_confirmed_failure(failed_id, failed_record)
        confirmed = failed_store.recovery_decision(
            "failed",
            "percentage_change",
            "calculate_percentage_change",
            {},
            {"old_value": 0.0, "new_value": 92.0},
            [],
            "v1",
        )
        # Equivalent completed attempts select the earliest; inconsistent fixture outputs block.
        repeat_id = store.create_attempt(
            "same",
            "percentage_change",
            "calculate_percentage_change",
            {
                "old_value": {
                    "step_id": "mean",
                    "output_type": "numerical_result",
                    "selection": "first_result",
                },
                "new_value": 92.0,
            },
            {"old_value": 80.0, "new_value": 92.0},
            [
                {
                    "step_id": "mean",
                    "output_type": "numerical_result",
                    "selection": "first_result",
                    "source_operation_id": "same:mean:v1",
                }
            ],
        )
        store.record_success(repeat_id, 15.0, record)
        equivalent = store.recovery_decision(
            "same",
            "percentage_change",
            "calculate_percentage_change",
            {
                "old_value": {
                    "step_id": "mean",
                    "output_type": "numerical_result",
                    "selection": "first_result",
                },
                "new_value": 92.0,
            },
            {"old_value": 80.0, "new_value": 92.0},
            [
                {
                    "step_id": "mean",
                    "output_type": "numerical_result",
                    "selection": "first_result",
                    "source_operation_id": "same:mean:v1",
                }
            ],
            "v1",
        )
        inconsistent_id = store.create_attempt(
            "conflict",
            "percentage_change",
            "calculate_percentage_change",
            {},
            {"old_value": 80.0, "new_value": 92.0},
            [],
        )
        store.record_success(inconsistent_id, 15.0, record)
        inconsistent_id_2 = store.create_attempt(
            "conflict",
            "percentage_change",
            "calculate_percentage_change",
            {},
            {"old_value": 80.0, "new_value": 92.0},
            [],
        )
        store.record_success(
            inconsistent_id_2, 14.0, record
        )  # explicitly synthetic store fixture
        inconsistent = store.recovery_decision(
            "conflict",
            "percentage_change",
            "calculate_percentage_change",
            {},
            {"old_value": 80.0, "new_value": 92.0},
            [],
            "v1",
        )
        answer = {
            "matching": unchanged["decision"],
            "repeated_matching": unchanged_repeat["decision"],
            "repeated_inspection_attempt_count": repeated_inspection_count,
            "changed_inputs": changed_input["decision"],
            "changed_operation_type": changed_action["decision"],
            "changed_dependency": changed_dependency["decision"],
            "different_investigation": isolated["decision"],
            "unresolved_attempt": pending["decision"],
            "confirmed_failure": confirmed["decision"],
            "multiple_equivalent": equivalent["decision"],
            "selected_attempt_is_earliest": equivalent.get("attempt_id") == attempt,
            "inconsistent_completed": inconsistent["decision"],
        }
        store.close()
        pending_store.close()
        failed_store.close()
        return answer


def _incomplete_attempt_controls() -> dict[str, Any]:
    outcomes = {}
    with tempfile.TemporaryDirectory(prefix="aion-82d-incomplete-") as directory:
        for point in ("before_operation", "after_tool_return_before_outcome"):
            investigation = f"incomplete-{point}"
            store = RecoveryStore(Path(directory) / f"{point}.sqlite")
            metrics = base.metrics()
            graph = base.build_graph(
                InMemorySaver(),
                metrics,
                base.Fault("percentage_change", point),
                store,
                investigation,
            )
            config = _config(investigation)
            first_error = base.invoke_catching(graph, config, base.initial_state())
            before = store.list_operation_attempts(investigation, "percentage_change")
            resume_error = base.invoke_catching(graph, config, None)
            after = store.list_operation_attempts(investigation, "percentage_change")
            state = graph.get_state(config).values
            outcomes[point] = {
                "initial_error": first_error,
                "resume_error": resume_error,
                "decision": metrics["recovery_decisions"][-1]["decision"],
                "status": state.get("status"),
                "percentage_change_dispatches": metrics["operation_attempts"][
                    "percentage_change"
                ],
                "attempt_count_before_resume": len(before),
                "attempt_count_after_resume": len(after),
                "terminal_kind": after[0]["terminal_kind"],
                "mean_result": state.get("mean_result"),
                "percentage_change_result": state.get("percentage_change_result"),
            }
            store.close()
    return outcomes


def run_experiment() -> dict[str, Any]:
    successful = _successful_baseline()
    recovery = _recovery_case()
    tracking = _tracking_only_control()
    durable = durable_reuse_control()
    return {
        "successful_baseline": successful,
        "recovery_aware": recovery,
        "tracking_only": tracking,
        "applicability": _applicability_controls(),
        "incomplete_controls": _incomplete_attempt_controls(),
        "durable": durable,
        "dispatch_reduction": tracking["dispatches"]
        - recovery["dispatches"]["percentage_change"],
    }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        print("RESULT:" + json.dumps(_durable_worker(*sys.argv[2:]), default=str))
    else:
        print(json.dumps(run_experiment(), indent=2, default=str))
