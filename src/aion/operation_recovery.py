"""Durable operation attempts and conservative result recovery for AION."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, ValidationError

from aion.plan_executor import (
    ActionOutcome,
    ExpectedActionFailure,
    NumericalResultOutput,
    StepExecutionResult,
)


class OperationRecoveryBlocked(RuntimeError):
    """Stored records do not permit safe reuse or redispatch."""


class OperationOutcomePersisted(RuntimeError):
    """Controlled fault after outcome commit and before executor state update."""

    def __init__(self, logical_operation_id: str, attempt_id: str):
        super().__init__("completed operation outcome persisted before graph update")
        self.logical_operation_id = logical_operation_id
        self.attempt_id = attempt_id


class StoredOperationOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action_outcome: ActionOutcome
    execution_record: StepExecutionResult
    pre_workspace: dict[str, Any]
    pre_ledger: dict[str, Any]
    post_workspace: dict[str, Any]
    post_ledger: dict[str, Any]


class SQLiteOperationStore:
    """Small application-owned SQLite journal, separate from LangGraph tables."""

    def __init__(self, path: str | Path):
        self.connection = sqlite3.connect(path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS aion_operation_attempts (
                attempt_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                logical_operation_id TEXT NOT NULL,
                step_id TEXT NOT NULL,
                plan_id TEXT NOT NULL,
                operation_type TEXT NOT NULL,
                representation_version TEXT NOT NULL,
                planned_inputs_json TEXT NOT NULL,
                resolved_inputs_json TEXT NOT NULL,
                dependency_references_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                dispatched_at TEXT,
                terminal_kind TEXT,
                outcome_json TEXT,
                outcome_recorded_at TEXT
            )"""
        )
        self.connection.commit()

    def mark_dispatched(self, attempt_id: str) -> None:
        with self.connection:
            cursor = self.connection.execute(
                "UPDATE aion_operation_attempts SET dispatched_at=? WHERE attempt_id=? AND dispatched_at IS NULL",
                (datetime.now(UTC).isoformat(), attempt_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("attempt is missing or already marked dispatched")

    @staticmethod
    def logical_id(session_id: str, plan_id: str, step_id: str) -> str:
        return f"{session_id}:{plan_id}:{step_id}:v1"

    def create_attempt(
        self,
        *,
        session_id: str,
        plan_id: str,
        step_id: str,
        operation_type: str,
        planned_inputs: dict[str, Any],
        resolved_inputs: dict[str, Any],
        dependency_references: list[dict[str, Any]],
        representation_version: str = "aion-operation-v1",
    ) -> tuple[str, str]:
        attempt_id = uuid4().hex
        logical_id = self.logical_id(session_id, plan_id, step_id)
        with self.connection:
            self.connection.execute(
                """INSERT INTO aion_operation_attempts (
                    attempt_id, session_id, logical_operation_id, step_id, plan_id,
                    operation_type, representation_version, planned_inputs_json,
                    resolved_inputs_json, dependency_references_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    attempt_id,
                    session_id,
                    logical_id,
                    step_id,
                    plan_id,
                    operation_type,
                    representation_version,
                    json.dumps(planned_inputs, sort_keys=True),
                    json.dumps(resolved_inputs, sort_keys=True),
                    json.dumps(dependency_references, sort_keys=True),
                    datetime.now(UTC).isoformat(),
                ),
            )
        return logical_id, attempt_id

    def record_outcome(self, attempt_id: str, kind: str, outcome: Any) -> None:
        with self.connection:
            cursor = self.connection.execute(
                """UPDATE aion_operation_attempts SET terminal_kind=?, outcome_json=?,
                   outcome_recorded_at=? WHERE attempt_id=? AND terminal_kind IS NULL""",
                (
                    kind,
                    outcome.model_dump_json()
                    if isinstance(outcome, BaseModel)
                    else json.dumps(outcome, sort_keys=True),
                    datetime.now(UTC).isoformat(),
                    attempt_id,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError("attempt is missing or already has a terminal outcome")

    @staticmethod
    def _decode(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        for field in (
            "planned_inputs",
            "resolved_inputs",
            "dependency_references",
        ):
            item[field] = json.loads(item.pop(f"{field}_json"))
        raw_outcome = item.pop("outcome_json")
        item["outcome"] = None
        if raw_outcome:
            item["outcome"] = (
                StoredOperationOutcome.model_validate_json(raw_outcome)
                if item["terminal_kind"] == "completed"
                else json.loads(raw_outcome)
            )
        return item

    def attempts(self, logical_operation_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM aion_operation_attempts WHERE logical_operation_id=? ORDER BY created_at, attempt_id",
            (logical_operation_id,),
        ).fetchall()
        return [self._decode(row) for row in rows]

    def investigation(self, session_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM aion_operation_attempts WHERE session_id=? ORDER BY created_at, attempt_id",
            (session_id,),
        ).fetchall()
        return [self._decode(row) for row in rows]

    def recovery_decision(
        self,
        *,
        session_id: str,
        plan_id: str,
        step_id: str,
        operation_type: str,
        planned_inputs: dict[str, Any],
        resolved_inputs: dict[str, Any],
        dependency_references: list[dict[str, Any]],
        representation_version: str = "aion-operation-v1",
    ) -> dict[str, Any]:
        logical_id = self.logical_id(session_id, plan_id, step_id)
        rows = self.attempts(logical_id)
        if not rows:
            return {"decision": "dispatch_new_operation", "logical_id": logical_id}
        expected = (
            session_id,
            plan_id,
            step_id,
            operation_type,
            representation_version,
            planned_inputs,
            resolved_inputs,
            dependency_references,
        )
        actual = lambda row: (
            row["session_id"],
            row["plan_id"],
            row["step_id"],
            row["operation_type"],
            row["representation_version"],
            row["planned_inputs"],
            row["resolved_inputs"],
            row["dependency_references"],
        )
        if any(actual(row) != expected for row in rows):
            return {
                "decision": "blocked_representation_mismatch",
                "logical_id": logical_id,
            }
        if any(row["terminal_kind"] is None for row in rows):
            return {"decision": "blocked_unresolved_attempt", "logical_id": logical_id}
        completed = [row for row in rows if row["terminal_kind"] == "completed"]
        if not completed:
            return {"decision": "blocked_confirmed_failure", "logical_id": logical_id}
        try:
            values = [
                row["outcome"].action_outcome.output.model_dump(mode="json")
                for row in completed
            ]
            if any(value != values[0] for value in values[1:]):
                return {
                    "decision": "blocked_inconsistent_completed_results",
                    "logical_id": logical_id,
                }
            selected = completed[0]
            return {
                "decision": "reuse_completed_result",
                "logical_id": logical_id,
                "attempt_id": selected["attempt_id"],
                "record": selected,
            }
        except (AttributeError, ValidationError, TypeError):
            return {
                "decision": "blocked_inconsistent_completed_results",
                "logical_id": logical_id,
            }

    def close(self) -> None:
        self.connection.close()


class TrackedActionHandler:
    """Durable wrapper around an existing ProductionResearchRuntime handler."""

    def __init__(
        self,
        handler: Callable,
        *,
        production,
        store: SQLiteOperationStore,
        session_id: str,
        fail_after_outcome: Callable[[str, str], bool] | None = None,
    ):
        self.handler = handler
        self.production = production
        self.store = store
        self.session_id = session_id
        self.fail_after_outcome = fail_after_outcome

    def __call__(self, step, inputs, context) -> ActionOutcome:
        planned = step.inputs.model_dump(mode="json")
        resolved = inputs.model_dump(mode="json")
        references = [
            item.model_dump(mode="json") for item in context.resolved_references
        ]
        decision = self.store.recovery_decision(
            session_id=self.session_id,
            plan_id=context.plan_id,
            step_id=step.step_id,
            operation_type=step.action,
            planned_inputs=planned,
            resolved_inputs=resolved,
            dependency_references=references,
        )
        if decision["decision"] == "reuse_completed_result":
            stored: StoredOperationOutcome = decision["record"]["outcome"]
            current_workspace = self.production.workspace.snapshot().model_dump(
                mode="json"
            )
            current_ledger = self.production.ledger.snapshot().model_dump(mode="json")

            def comparable(snapshot: dict[str, Any]) -> dict[str, Any]:
                return {
                    key: value
                    for key, value in snapshot.items()
                    if key != "captured_at"
                }

            if comparable(current_workspace) != comparable(
                stored.pre_workspace
            ) or comparable(current_ledger) != comparable(stored.pre_ledger):
                workspace_differences = [
                    key
                    for key in set(current_workspace) | set(stored.pre_workspace)
                    if current_workspace.get(key) != stored.pre_workspace.get(key)
                ]
                ledger_differences = [
                    key
                    for key in set(current_ledger) | set(stored.pre_ledger)
                    if current_ledger.get(key) != stored.pre_ledger.get(key)
                ]
                raise OperationRecoveryBlocked(
                    "stored operation application-state precondition does not match: "
                    f"workspace={workspace_differences}, ledger={ledger_differences}"
                )
            from aion.evidence_ledger import EvidenceLedgerSnapshot
            from aion.retrieval.workspace import SourceWorkspaceSnapshot

            self.production.restore_workspace_and_ledger(
                SourceWorkspaceSnapshot.model_validate(stored.post_workspace),
                EvidenceLedgerSnapshot.model_validate(stored.post_ledger),
            )
            return stored.action_outcome.model_copy(
                update={
                    "reused_attempt_id": decision["attempt_id"],
                    "reused_execution_record": stored.execution_record,
                }
            )
        if decision["decision"] != "dispatch_new_operation":
            raise OperationRecoveryBlocked(decision["decision"])

        before_workspace = self.production.workspace.snapshot().model_dump(mode="json")
        before_ledger = self.production.ledger.snapshot().model_dump(mode="json")
        logical_id, attempt_id = self.store.create_attempt(
            session_id=self.session_id,
            plan_id=context.plan_id,
            step_id=step.step_id,
            operation_type=step.action,
            planned_inputs=planned,
            resolved_inputs=resolved,
            dependency_references=references,
        )
        self.store.mark_dispatched(attempt_id)
        started = perf_counter()
        try:
            outcome = self.handler(step, inputs, context)
        except Exception as error:
            if isinstance(error, ExpectedActionFailure) and error.category in {
                "numerical_domain_error",
                "no_registered_evidence",
                "no_eligible_evidence",
            }:
                self.store.record_outcome(
                    attempt_id,
                    "confirmed_failure",
                    {"error_type": type(error).__name__, "message": str(error)[:500]},
                )
            raise
        if outcome.resources.elapsed_ms is None:
            outcome = outcome.model_copy(
                update={
                    "resources": outcome.resources.model_copy(
                        update={"elapsed_ms": (perf_counter() - started) * 1000}
                    )
                }
            )
        step_record = _step_execution_record(step, outcome, context.run_id)
        stored = StoredOperationOutcome(
            action_outcome=outcome,
            execution_record=step_record,
            pre_workspace=before_workspace,
            pre_ledger=before_ledger,
            post_workspace=self.production.workspace.snapshot().model_dump(mode="json"),
            post_ledger=self.production.ledger.snapshot().model_dump(mode="json"),
        )
        self.store.record_outcome(attempt_id, "completed", stored)
        if self.fail_after_outcome and self.fail_after_outcome(logical_id, attempt_id):
            raise OperationOutcomePersisted(logical_id, attempt_id)
        return outcome


def _step_execution_record(
    step, outcome: ActionOutcome, run_id: str
) -> StepExecutionResult:
    output = outcome.output
    if isinstance(output, NumericalResultOutput):
        refs, count = (), 1
    elif hasattr(output, "candidates"):
        refs, count = (
            tuple(item.source_id for item in output.candidates),
            len(output.candidates),
        )
    elif hasattr(output, "registered_evidence_ids"):
        refs, count = output.registered_evidence_ids, len(output.passages)
    elif hasattr(output, "source_id"):
        refs, count = (output.source_id,), 1
    else:
        refs, count = (), 0
    return StepExecutionResult(
        step_id=step.step_id,
        action=step.action,
        status="completed",
        output_type=output.output_type,
        output_references=refs,
        output_count=count,
        limitations=outcome.limitations,
        resources=outcome.resources,
        run_id=run_id,
    )
