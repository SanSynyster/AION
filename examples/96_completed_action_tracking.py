"""Durable educational tracking of numerical operation attempts and outcomes."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from aion.plan_executor import StepExecutionResult
from aion.tools import calculate_percentage_change

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(ROOT / "examples"))
base = import_module("94_controlled_node_failure")


class OperationStore:
    """Small SQLite store; independent from LangGraph's checkpoint schema."""

    def __init__(self, path: str | Path, counters: dict[str, int] | None = None):
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.counters = (
            counters
            if counters is not None
            else {"attempt_records_created": 0, "terminal_outcomes_recorded": 0}
        )
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS operation_attempts (
                attempt_id TEXT PRIMARY KEY,
                investigation_id TEXT NOT NULL,
                logical_operation_id TEXT NOT NULL,
                step_id TEXT NOT NULL,
                operation_type TEXT NOT NULL,
                representation_version TEXT NOT NULL,
                planned_inputs_json TEXT NOT NULL,
                resolved_inputs_json TEXT NOT NULL,
                dependency_references_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                terminal_kind TEXT,
                result_json TEXT,
                execution_record_json TEXT,
                outcome_recorded_at TEXT,
                invocation_observation_json TEXT,
                external_execution_id TEXT,
                external_status TEXT,
                external_result_available INTEGER,
                external_resources_json TEXT,
                reconciliation_observations_json TEXT NOT NULL DEFAULT '[]',
                UNIQUE(investigation_id, attempt_id)
            )"""
        )
        self.connection.commit()

    @staticmethod
    def logical_id(investigation_id: str, step_id: str) -> str:
        return f"{investigation_id}:{step_id}:v1"

    def create_attempt(
        self,
        investigation_id: str,
        step_id: str,
        operation_type: str,
        planned_inputs: dict[str, Any],
        resolved_inputs: dict[str, Any],
        dependency_references: list[dict[str, Any]],
        representation_version: str = "v1",
    ) -> str:
        attempt_id = uuid4().hex
        with self.connection:
            self.connection.execute(
                """INSERT INTO operation_attempts (
                    attempt_id, investigation_id, logical_operation_id, step_id,
                    operation_type, representation_version, planned_inputs_json, resolved_inputs_json,
                    dependency_references_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    attempt_id,
                    investigation_id,
                    self.logical_id(investigation_id, step_id),
                    step_id,
                    operation_type,
                    representation_version,
                    json.dumps(planned_inputs, sort_keys=True),
                    json.dumps(resolved_inputs, sort_keys=True),
                    json.dumps(dependency_references, sort_keys=True),
                    datetime.now(UTC).isoformat(),
                ),
            )
        self.counters["attempt_records_created"] += 1
        return attempt_id

    def _record_terminal(
        self,
        attempt_id: str,
        kind: str,
        result: Any | None,
        record: StepExecutionResult,
    ) -> None:
        with self.connection:
            cursor = self.connection.execute(
                """UPDATE operation_attempts SET terminal_kind=?, result_json=?,
                   execution_record_json=?, outcome_recorded_at=? WHERE attempt_id=?""",
                (
                    kind,
                    None if result is None else json.dumps({"value": result}),
                    record.model_dump_json(),
                    datetime.now(UTC).isoformat(),
                    attempt_id,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"unknown attempt: {attempt_id}")
        self.counters["terminal_outcomes_recorded"] += 1

    def record_success(
        self, attempt_id: str, result: Any, record: StepExecutionResult
    ) -> None:
        self._record_terminal(attempt_id, "completed", result, record)

    def record_confirmed_failure(
        self, attempt_id: str, record: StepExecutionResult
    ) -> None:
        if record.status != "failed":
            raise ValueError(
                "confirmed failure requires a failed AION execution record"
            )
        self._record_terminal(attempt_id, "confirmed_failure", None, record)

    def record_invocation_observation(
        self,
        attempt_id: str,
        observation: dict[str, Any],
        *,
        external_status: str = "unknown",
        external_execution_id: str | None = None,
        resources: dict[str, Any] | None = None,
    ) -> None:
        """Persist what the caller observed without asserting server outcome."""
        with self.connection:
            row = self.connection.execute(
                "SELECT invocation_observation_json FROM operation_attempts WHERE attempt_id=?",
                (attempt_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown attempt: {attempt_id}")
            if row["invocation_observation_json"] is not None:
                raise ValueError("original invocation observation is immutable")
            self.connection.execute(
                """UPDATE operation_attempts SET invocation_observation_json=?,
                   external_execution_id=?, external_status=?,
                   external_result_available=NULL, external_resources_json=?
                   WHERE attempt_id=?""",
                (
                    json.dumps(observation, sort_keys=True),
                    external_execution_id,
                    external_status,
                    json.dumps(resources, sort_keys=True)
                    if resources is not None
                    else None,
                    attempt_id,
                ),
            )

    def record_reconciliation_observation(
        self,
        attempt_id: str,
        observation: dict[str, Any],
        *,
        established_external_status: str | None = None,
        external_execution_id: str | None = None,
        result_available: bool | None = None,
        resources: dict[str, Any] | None = None,
    ) -> None:
        """Append a service observation while preserving the caller observation."""
        with self.connection:
            row = self.connection.execute(
                "SELECT reconciliation_observations_json FROM operation_attempts WHERE attempt_id=?",
                (attempt_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown attempt: {attempt_id}")
            observations = json.loads(row["reconciliation_observations_json"])
            observations.append(observation)
            self.connection.execute(
                """UPDATE operation_attempts SET reconciliation_observations_json=?,
                   external_status=COALESCE(?, external_status),
                   external_execution_id=COALESCE(?, external_execution_id),
                   external_result_available=COALESCE(?, external_result_available),
                   external_resources_json=COALESCE(?, external_resources_json)
                   WHERE attempt_id=?""",
                (
                    json.dumps(observations, sort_keys=True),
                    established_external_status,
                    external_execution_id,
                    None if result_available is None else int(result_available),
                    json.dumps(resources, sort_keys=True)
                    if resources is not None
                    else None,
                    attempt_id,
                ),
            )

    def record_reconciled_success(
        self,
        attempt_id: str,
        result: Any,
        record: StepExecutionResult,
        *,
        external_execution_id: str | None,
        resources: dict[str, Any] | None,
    ) -> None:
        with self.connection:
            cursor = self.connection.execute(
                """UPDATE operation_attempts SET terminal_kind='completed',
                   result_json=?, execution_record_json=?, outcome_recorded_at=?,
                   external_status='completed',
                   external_execution_id=COALESCE(?, external_execution_id),
                   external_result_available=1, external_resources_json=?
                   WHERE attempt_id=?""",
                (
                    json.dumps({"value": result}, sort_keys=True),
                    record.model_dump_json(),
                    datetime.now(UTC).isoformat(),
                    external_execution_id,
                    json.dumps(resources, sort_keys=True)
                    if resources is not None
                    else None,
                    attempt_id,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"unknown attempt: {attempt_id}")
        self.counters["terminal_outcomes_recorded"] += 1

    def record_external_failure(
        self,
        attempt_id: str,
        record: StepExecutionResult,
        *,
        external_execution_id: str | None,
        resources: dict[str, Any] | None,
    ) -> None:
        self.record_confirmed_failure(attempt_id, record)
        with self.connection:
            self.connection.execute(
                """UPDATE operation_attempts SET external_status='failed',
                   external_execution_id=COALESCE(?, external_execution_id),
                   external_result_available=0, external_resources_json=?
                   WHERE attempt_id=?""",
                (
                    external_execution_id,
                    json.dumps(resources, sort_keys=True)
                    if resources is not None
                    else None,
                    attempt_id,
                ),
            )

    @staticmethod
    def _decode(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        item = dict(row)
        for key in ("planned_inputs", "resolved_inputs", "dependency_references"):
            item[key] = json.loads(item.pop(f"{key}_json"))
        item["invocation_observation"] = (
            json.loads(item.pop("invocation_observation_json"))
            if item["invocation_observation_json"]
            else None
        )
        item["reconciliation_observations"] = json.loads(
            item.pop("reconciliation_observations_json")
        )
        item["external_resources"] = (
            json.loads(item.pop("external_resources_json"))
            if item["external_resources_json"]
            else None
        )
        item["external_result_available"] = (
            None
            if item["external_result_available"] is None
            else bool(item["external_result_available"])
        )
        item["result"] = (
            json.loads(item.pop("result_json")) if item["result_json"] else None
        )
        raw_record = item.pop("execution_record_json")
        item["execution_record"] = (
            StepExecutionResult.model_validate_json(raw_record) if raw_record else None
        )
        return item

    def get_attempt(self, attempt_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT * FROM operation_attempts WHERE attempt_id=?", (attempt_id,)
        ).fetchone()
        return self._decode(row)

    def list_operation_attempts(
        self, investigation_id: str, step_id: str
    ) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM operation_attempts WHERE investigation_id=? AND step_id=? ORDER BY created_at, attempt_id",
            (investigation_id, step_id),
        ).fetchall()
        return [self._decode(row) for row in rows]  # type: ignore[misc]

    def list_investigation(self, investigation_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM operation_attempts WHERE investigation_id=? ORDER BY created_at, attempt_id",
            (investigation_id,),
        ).fetchall()
        return [self._decode(row) for row in rows]  # type: ignore[misc]

    def list_logical_operation(self, logical_operation_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM operation_attempts WHERE logical_operation_id=? ORDER BY created_at, attempt_id",
            (logical_operation_id,),
        ).fetchall()
        return [self._decode(row) for row in rows]  # type: ignore[misc]

    def close(self) -> None:
        self.connection.close()


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _run_tracked(
    checkpoint_path: str,
    operation_path: str,
    investigation_id: str,
    fault: Any = None,
    resume: bool = False,
    inspect_only: bool = False,
) -> dict[str, Any]:
    local = base.metrics()
    store_counts = {"attempt_records_created": 0, "terminal_outcomes_recorded": 0}
    store = OperationStore(operation_path, store_counts)
    try:
        with SqliteSaver.from_conn_string(checkpoint_path) as saver:
            graph = base.build_graph(saver, local, fault, store, investigation_id)
            config = _config(investigation_id)
            error = None
            if not inspect_only:
                error = base.invoke_catching(
                    graph, config, None if resume else base.initial_state()
                )
            snapshot = graph.get_state(config)
            metrics_before_inspection = json.dumps(local, sort_keys=True)
            history = [
                base.snapshot_view(item) for item in graph.get_state_history(config)
            ]
            after_inspection = graph.get_state(config)
            return {
                "error": error,
                "state": snapshot.values,
                "snapshot": base.snapshot_view(snapshot),
                "history": history,
                "inspection_unchanged": (
                    metrics_before_inspection == json.dumps(local, sort_keys=True)
                    and base.snapshot_view(after_inspection)["checkpoint_id"]
                    == base.snapshot_view(snapshot)["checkpoint_id"]
                ),
                "metrics": local,
                "store_counters": store_counts,
                "operation_records": store.list_investigation(investigation_id),
                "operation_record_types": [
                    type(item["execution_record"]).__name__
                    for item in store.list_investigation(investigation_id)
                ],
            }
    finally:
        store.close()


def _worker(
    role: str, checkpoint: str, operations: str, investigation_id: str
) -> dict[str, Any]:
    if role == "persisted_failure":
        fault = base.Fault("percentage_change", "after_operation")
        summary = _run_tracked(checkpoint, operations, investigation_id, fault)
        summary["pid"] = os.getpid()
        return summary
    if role == "restore_inspect":
        summary = _run_tracked(
            checkpoint, operations, investigation_id, inspect_only=True
        )
        summary["pid"] = os.getpid()
        return summary
    raise ValueError(f"unknown worker role: {role}")


def durable_restoration_control() -> dict[str, Any]:
    """Two fresh interpreters: persist completed action, then inspect only."""
    with tempfile.TemporaryDirectory(prefix="aion-82c-") as directory:
        checkpoint = str(Path(directory) / "graph.sqlite")
        operations = str(Path(directory) / "operations.sqlite")
        summaries = []
        for role in ("persisted_failure", "restore_inspect"):
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                role,
                checkpoint,
                operations,
                "82c-durable",
            ]
            completed = subprocess.run(
                command, capture_output=True, text=True, timeout=30, check=False
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"{role} exited {completed.returncode}: {completed.stderr}"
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
                raise RuntimeError(f"{role} produced no result: {completed.stdout}")
            summaries.append(json.loads(line))
        result = {"worker_a": summaries[0], "worker_b": summaries[1]}
    result["cleanup"] = not Path(checkpoint).exists() and not Path(operations).exists()
    return result


def confirmed_failure_control(path: str | Path) -> dict[str, Any]:
    counters = {"attempt_records_created": 0, "terminal_outcomes_recorded": 0}
    store = OperationStore(path, counters)
    try:
        attempt = store.create_attempt(
            "82c-domain-failure",
            "percentage_change",
            "calculate_percentage_change",
            {"old_value": 0, "new_value": 92},
            {"old_value": 0, "new_value": 92},
            [],
        )
        try:
            calculate_percentage_change.invoke({"old_value": 0.0, "new_value": 92.0})
        except ValueError as exc:
            failure = StepExecutionResult(
                step_id="percentage_change",
                action="calculate_percentage_change",
                status="failed",
                failure_category="invalid_operation_input",
                run_id="82c-domain-failure",
            )
            store.record_confirmed_failure(attempt, failure)
            return {
                "error": str(exc),
                "record": store.get_attempt(attempt),
                "counters": counters,
            }
        raise AssertionError("expected the AION tool to reject a zero baseline")
    finally:
        store.close()


def run_experiments() -> dict[str, Any]:
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="aion-82c-local-") as directory:
        root = Path(directory)
        for name, fault_spec in (
            ("success", None),
            ("before_dispatch", ("percentage_change", "before_operation")),
            (
                "before_outcome",
                ("percentage_change", "after_tool_return_before_outcome"),
            ),
            ("after_outcome", ("percentage_change", "after_operation")),
        ):
            checkpoint = InMemorySaver()
            operation_path = root / f"{name}.sqlite"
            observed = base.metrics()
            counters = {"attempt_records_created": 0, "terminal_outcomes_recorded": 0}
            store = OperationStore(operation_path, counters)
            fault = base.Fault(*fault_spec) if fault_spec else None
            graph = base.build_graph(checkpoint, observed, fault, store, f"82c-{name}")
            config = _config(f"82c-{name}")
            error = base.invoke_catching(graph, config, base.initial_state())
            boundary = graph.get_state(config)
            boundary_view = base.snapshot_view(boundary)
            metrics_before_inspection = json.dumps(observed, sort_keys=True)
            history = [
                base.snapshot_view(item) for item in graph.get_state_history(config)
            ]
            inspected_state = graph.get_state(config)
            inspection_unchanged = (
                metrics_before_inspection == json.dumps(observed, sort_keys=True)
                and base.snapshot_view(inspected_state)["checkpoint_id"]
                == boundary_view["checkpoint_id"]
            )
            boundary_records = store.list_investigation(f"82c-{name}")
            continuation = None
            if name == "after_outcome":
                fault = None
                continuation_error = base.invoke_catching(graph, config, None)
                continuation = {
                    "error": continuation_error,
                    "state": graph.get_state(config).values,
                    "metrics": observed,
                    "records": store.list_investigation(f"82c-{name}"),
                }
            results[name] = {
                "error": error,
                "state": boundary.values,
                "snapshot": boundary_view,
                "metrics": observed,
                "store_counters": counters,
                "records_at_boundary": boundary_records,
                "continuation": continuation,
                "history": history,
                "inspection_unchanged": inspection_unchanged,
            }
            store.close()
        results["confirmed_failure"] = confirmed_failure_control(
            root / "confirmed.sqlite"
        )
        # Same-named operations in distinct investigations remain isolated.
        isolation = OperationStore(root / "isolation.sqlite")
        first = isolation.create_attempt(
            "i-one", "mean", "calculate_mean", {}, {"values": [1]}, []
        )
        second = isolation.create_attempt(
            "i-two", "mean", "calculate_mean", {}, {"values": [2]}, []
        )
        results["isolation"] = {
            "first_count": len(isolation.list_investigation("i-one")),
            "second_count": len(isolation.list_investigation("i-two")),
            "attempt_ids_distinct": first != second,
        }
        isolation.close()
    results["durable_restoration"] = durable_restoration_control()
    return results


def _concise(results: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for name in ("success", "before_dispatch", "before_outcome", "after_outcome"):
        item = results[name]
        rows.append(
            {
                "scenario": name,
                "mean_attempts": item["metrics"]["operation_attempts"]["mean"],
                "percentage_attempts": item["metrics"]["operation_attempts"][
                    "percentage_change"
                ],
                "percentage_returns": item["metrics"]["operation_completions"][
                    "percentage_change"
                ],
                "attempt_rows_created": item["store_counters"][
                    "attempt_records_created"
                ],
                "terminal_outcomes_recorded": item["store_counters"][
                    "terminal_outcomes_recorded"
                ],
                "records": [
                    (r["step_id"], r["terminal_kind"], r["result"])
                    for r in (
                        (item["continuation"] or {}).get("records")
                        or item["records_at_boundary"]
                    )
                ],
                "pending": item["snapshot"]["next"],
                "final_status": (
                    (item["continuation"] or {}).get("state") or item["state"]
                ).get("status"),
                "final_results": {
                    key: ((item["continuation"] or {}).get("state") or item["state"])[
                        key
                    ]
                    for key in ("mean_result", "percentage_change_result")
                    if key
                    in ((item["continuation"] or {}).get("state") or item["state"])
                },
                "checkpoint_history_count": len(item["history"]),
                "inspection_unchanged": item["inspection_unchanged"],
            }
        )
    durable = results["durable_restoration"]
    saved, restored = durable["worker_a"], durable["worker_b"]
    return {
        "comparison": rows,
        "confirmed_failure": {
            "tool_error": results["confirmed_failure"]["error"],
            "terminal_kind": results["confirmed_failure"]["record"]["terminal_kind"],
            "execution_status": results["confirmed_failure"]["record"][
                "execution_record"
            ].status,
            "failure_category": results["confirmed_failure"]["record"][
                "execution_record"
            ].failure_category,
        },
        "investigation_isolation": results["isolation"],
        "durable_restoration": {
            "worker_pids": [saved["pid"], restored["pid"]],
            "checkpoint_id_equal": saved["snapshot"]["checkpoint_id"]
            == restored["snapshot"]["checkpoint_id"],
            "checkpoint_id": restored["snapshot"]["checkpoint_id"],
            "pending_nodes": restored["snapshot"]["next"],
            "saved_state_results": {
                key: saved["state"].get(key)
                for key in ("mean_result", "percentage_change_result")
            },
            "restored_state_results": {
                key: restored["state"].get(key)
                for key in ("mean_result", "percentage_change_result")
            },
            "restored_store_results": [
                (r["step_id"], r["terminal_kind"], r["result"])
                for r in restored["operation_records"]
            ],
            "restored_execution_record_types": restored["operation_record_types"],
            "restoring_worker_node_entries": restored["metrics"]["node_entries"],
            "restoring_worker_operation_dispatches": restored["metrics"][
                "operation_attempts"
            ],
            "temporary_database_cleanup": durable["cleanup"],
        },
    }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        summary = _worker(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
        print("RESULT:" + json.dumps(summary, default=str))
    else:
        report = run_experiments()
        print(json.dumps(_concise(report), indent=2, default=str))
