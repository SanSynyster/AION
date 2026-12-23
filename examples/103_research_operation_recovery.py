"""Durable recovery of real AION plan-handler operations."""

from __future__ import annotations

import importlib
import json
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from aion.operation_recovery import SQLiteOperationStore
from aion.research_run import ResearchDependencies
from aion.research_session_graph import (
    build_persistent_research_graph,
    resume_persisted_operation_recovery,
)
from aion.sessions import ResearchSession

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
fixture100 = importlib.import_module("100_persistent_research_graph")


def dependencies(store: SQLiteOperationStore, *, fault=None, defer=False):
    base = fixture100.make_dependencies("numerical")
    return ResearchDependencies(
        model=base.model,
        investigation_factory=base.investigation_factory,
        classify_route=base.classify_route,
        direct_answer=base.direct_answer,
        model_execution_kind=base.model_execution_kind,
        synthesis_execution_kind=base.synthesis_execution_kind,
        verification_execution_kind=base.verification_execution_kind,
        operation_store=store,
        fail_after_operation_outcome=fault,
        defer_operation_recovery=defer,
    )


def _session(session_id: str) -> ResearchSession:
    return fixture100._session(fixture100.NUMERICAL_QUESTION, session_id, "research")


def _typed_summary(session: ResearchSession) -> dict:
    execution = session.plan_execution
    return {
        "session_id": session.session_id,
        "status": session.status,
        "termination_reason": session.termination_reason,
        "failure": session.progress.get("investigation_failure"),
        "results": {
            key: value.value for key, value in session.numerical_results.items()
        },
        "step_records": [
            {
                "step_id": row.step_id,
                "action": row.action,
                "status": row.status,
                "resources": row.resources.model_dump(mode="json"),
            }
            for row in session.step_execution_records
        ],
        "plan_handler_dispatches": (
            execution.resources.handler_dispatches if execution else 0
        ),
        "reuse_events": (
            sum(item.event == "completed_result_reused" for item in execution.history)
            if execution
            else 0
        ),
        "source_count": len(session.source_workspace.entries)
        if session.source_workspace
        else 0,
        "evidence_count": len(session.evidence_ledger.evidence)
        if session.evidence_ledger
        else 0,
    }


def _worker(role: str, checkpoint_path: str, operations_path: str, thread_id: str):
    checkpoint_connection = sqlite3.connect(checkpoint_path, check_same_thread=False)
    store = SQLiteOperationStore(operations_path)
    try:
        saver = SqliteSaver(checkpoint_connection)
        graph = build_persistent_research_graph(
            dependencies(store, defer=(role == "write")), checkpointer=saver
        )
        config = {"configurable": {"thread_id": thread_id}}
        if role == "write":
            fired = False

            def fail_after_mean(logical_id: str, _attempt_id: str) -> bool:
                nonlocal fired
                if not fired and logical_id.endswith(":mean:v1"):
                    fired = True
                    return True
                return False

            graph = build_persistent_research_graph(
                dependencies(store, fault=fail_after_mean, defer=True),
                checkpointer=saver,
            )
            graph.invoke({"session_json": _session(thread_id).to_json()}, config)
            snapshot = graph.get_state(config)
            session = ResearchSession.from_json(snapshot.values["session_json"])
            rows = store.investigation(thread_id)
            return {
                "checkpoint_id": snapshot.config["configurable"]["checkpoint_id"],
                "session_id": session.session_id,
                "status": session.status,
                "pending": bool(snapshot.next),
                "operation_recovery_pending": session.progress.get(
                    "operation_recovery_pending"
                ),
                "graph_results": _typed_summary(session)["results"],
                "operation_attempts": [
                    {
                        "logical_operation_id": row["logical_operation_id"],
                        "attempt_id": row["attempt_id"],
                        "step_id": row["step_id"],
                        "dispatched": row["dispatched_at"] is not None,
                        "terminal_kind": row["terminal_kind"],
                    }
                    for row in rows
                ],
            }

        snapshot = graph.get_state(config)
        before = ResearchSession.from_json(snapshot.values["session_json"])
        checkpoint_before = snapshot.config["configurable"]["checkpoint_id"]
        if role == "continue":
            identity = before.progress["operation_recovery_identity"]
            session = resume_persisted_operation_recovery(
                graph, config=config, attempt_id=identity["attempt_id"]
            )
            return {
                **_typed_summary(session),
                "checkpoint_before": checkpoint_before,
                "checkpoint_id": graph.get_state(config).config["configurable"][
                    "checkpoint_id"
                ],
                "operation_attempts": [
                    {
                        "logical_operation_id": row["logical_operation_id"],
                        "attempt_id": row["attempt_id"],
                        "step_id": row["step_id"],
                        "dispatched": row["dispatched_at"] is not None,
                        "terminal_kind": row["terminal_kind"],
                        "recorded_value": row["outcome"].action_outcome.output.value
                        if row["outcome"]
                        and hasattr(row["outcome"].action_outcome.output, "value")
                        else None,
                    }
                    for row in store.investigation(thread_id)
                ],
            }

        return {
            **_typed_summary(before),
            "failure": before.progress.get("investigation_failure"),
            "checkpoint_id": checkpoint_before,
            "pending": bool(snapshot.next),
            "local_dispatches": 0,
            "operation_attempts": len(store.investigation(thread_id)),
        }
    finally:
        store.close()
        checkpoint_connection.close()


def durable_recovery() -> dict:
    with tempfile.TemporaryDirectory(prefix="aion-83e-") as directory:
        root = Path(directory)
        checkpoint_path = str(root / "checkpoints.sqlite")
        operations_path = str(root / "operations.sqlite")
        thread_id = "83e-numerical-recovery"
        command = [sys.executable, str(Path(__file__).resolve()), "--worker"]
        outputs = []
        for role, timeout in (("write", 60), ("continue", 60), ("inspect", 30)):
            process = subprocess.run(
                [
                    *command,
                    role,
                    checkpoint_path,
                    operations_path,
                    thread_id,
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=True,
            )
            outputs.append(json.loads(process.stdout))
        worker_a, worker_b, worker_c = outputs
        directory_path = root
    return {
        "worker_a": worker_a,
        "worker_b": worker_b,
        "worker_c": worker_c,
        "temporary_artifacts_removed": not directory_path.exists(),
    }


def normal_tracked_execution() -> dict:
    with tempfile.TemporaryDirectory(prefix="aion-83e-normal-") as directory:
        store = SQLiteOperationStore(Path(directory) / "operations.sqlite")
        try:
            session, _ = fixture100.invoke_persistent_research(
                _session("83e-normal"), dependencies(store)
            )
            return {
                **_typed_summary(session),
                "attempts": len(store.investigation(session.session_id)),
                "dispatches": sum(
                    row["dispatched_at"] is not None
                    for row in store.investigation(session.session_id)
                ),
                "outcomes": [
                    row["terminal_kind"]
                    for row in store.investigation(session.session_id)
                ],
            }
        finally:
            store.close()


def conservative_controls() -> dict:
    with tempfile.TemporaryDirectory(prefix="aion-83e-controls-") as directory:
        store = SQLiteOperationStore(Path(directory) / "operations.sqlite")
        try:
            logical_id, attempt_id = store.create_attempt(
                session_id="unresolved-control",
                plan_id="p1",
                step_id="s1",
                operation_type="calculate_mean",
                planned_inputs={"values": [1, 2]},
                resolved_inputs={"values": [1, 2]},
                dependency_references=[],
            )
            unresolved = store.recovery_decision(
                session_id="unresolved-control",
                plan_id="p1",
                step_id="s1",
                operation_type="calculate_mean",
                planned_inputs={"values": [1, 2]},
                resolved_inputs={"values": [1, 2]},
                dependency_references=[],
            )
            mismatch = store.recovery_decision(
                session_id="unresolved-control",
                plan_id="p1",
                step_id="s1",
                operation_type="calculate_mean",
                planned_inputs={"values": [1, 2]},
                resolved_inputs={"values": [1, 3]},
                dependency_references=[],
            )
            return {
                "logical_id": logical_id,
                "attempt_id": attempt_id,
                "unresolved_decision": unresolved["decision"],
                "changed_input_decision": mismatch["decision"],
            }
        finally:
            store.close()


def run_example() -> dict:
    normal = normal_tracked_execution()
    durable = durable_recovery()
    return {
        "normal": normal,
        "durable_recovery": durable,
        "conservative_controls": conservative_controls(),
        "matched": {
            "baseline_physical_dispatches": normal["dispatches"],
            "recovery_physical_dispatches": sum(
                row["dispatched"] for row in durable["worker_b"]["operation_attempts"]
            ),
            "mean_attempts": sum(
                row["step_id"] == "mean"
                for row in durable["worker_b"]["operation_attempts"]
            ),
            "mean_reuse_events": durable["worker_b"]["reuse_events"],
            "same_numerical_results": normal["results"]
            == durable["worker_b"]["results"],
        },
        "supported_categories": [
            "validated executable-plan handlers: numerical and source/evidence operations",
            "iterative follow-up handler dispatches sharing the same ProductionResearchRuntime",
        ],
        "unsupported_recovery": [
            "model invocations without a reconstructable typed handler outcome",
            "attempts lacking a terminal operation outcome",
            "external provider reconciliation unless an explicit adapter is configured",
        ],
        "fixture_boundary": "Planning and synthesis responses are deterministic fixtures. Numerical actions use actual AION tools. No live model call, retrieval, external request or financial expenditure occurred.",
    }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        print(json.dumps(_worker(*sys.argv[2:]), sort_keys=True))
    else:
        print(json.dumps(run_example(), indent=2, sort_keys=True))
