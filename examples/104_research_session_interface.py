"""Use AION's persistent research capabilities through a session manager."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from aion.research_run import ResearchDependencies, ResearchRunConfig
from aion.session_manager import ResearchSessionManager
from aion.sessions import InteractionPolicy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
fixture100 = importlib.import_module("100_persistent_research_graph")
fixture102 = importlib.import_module("102_human_in_the_loop_research")
QUESTION = fixture100.NUMERICAL_QUESTION


def _dependencies() -> ResearchDependencies:
    base = fixture100.make_dependencies("numerical")
    return ResearchDependencies(
        model=base.model,
        investigation_factory=base.investigation_factory,
        classify_route=base.classify_route,
        direct_answer=base.direct_answer,
        model_execution_kind=base.model_execution_kind,
        synthesis_execution_kind=base.synthesis_execution_kind,
        verification_execution_kind=base.verification_execution_kind,
    )


def _accuracy_dependencies() -> ResearchDependencies:
    return fixture102.accuracy_dependencies()


def _worker(role: str, checkpoint_path: str, operations_path: str) -> dict:
    with ResearchSessionManager(
        checkpoint_path=checkpoint_path,
        operation_path=operations_path,
        dependencies_factory=_accuracy_dependencies,
    ) as manager:
        if role == "write":
            session_id = "83f-durable-session"
            session = manager.create_session(
                fixture102.QUESTION,
                session_id=session_id,
                configuration=ResearchRunConfig(
                    run_id=session_id,
                    response_path="research",
                    model_call_budget=8,
                    reserved_synthesis_calls=1,
                    overall_timeout_seconds=60,
                    synthesis_timeout_seconds=5,
                ),
                interaction_policy=InteractionPolicy(profile="autonomous"),
                initial_progress={
                    "required_inputs": {
                        "total_predictions": {"type": "integer", "minimum": 80}
                    },
                    "known_inputs": {"correct_predictions": 80},
                },
            )
            created = manager.inspect(session.session_id)
            interrupted = manager.execute(session.session_id)
            pending = manager.get_pending_intervention(session.session_id)
            return {
                "session_id": session.session_id,
                "created_lifecycle": created.lifecycle,
                "interrupted_status": interrupted.status,
                "pending_intervention_id": pending.request_id if pending else None,
                "pending_intervention_type": (
                    pending.intervention_type if pending else None
                ),
                "checkpoint_id": manager.inspect(session.session_id).checkpoint_id,
                "operation_attempts": len(manager.get_operation_history(session_id)),
            }
        if role == "continue":
            checkpoint_before = manager.inspect("83f-durable-session").checkpoint_id
            pending = manager.get_pending_intervention("83f-durable-session")
            if pending is None:
                raise AssertionError(
                    "fresh process did not restore pending clarification"
                )
            completed = manager.respond(
                "83f-durable-session",
                pending.request_id,
                {
                    "decision": "provide",
                    "request_id": pending.request_id,
                    "values": {"total_predictions": 100},
                },
            )
            summary = manager.inspect(completed.session_id)
            return {
                "session_id": completed.session_id,
                "status": summary.lifecycle,
                "results": summary.numerical_results,
                "checkpoint_id": summary.checkpoint_id,
                "checkpoint_before": checkpoint_before,
                "clarifications": completed.clarifications,
                "intervention_history_count": len(completed.intervention_history),
                "operation_attempts": len(
                    manager.get_operation_history(completed.session_id)
                ),
            }
        summaries = manager.list_sessions()
        summary = manager.inspect("83f-durable-session")
        return {
            "discovered": [item.session_id for item in summaries],
            "session_id": summary.session_id,
            "status": summary.lifecycle,
            "results": summary.numerical_results,
            "checkpoint_id": summary.checkpoint_id,
            "operation_attempts": len(
                manager.get_operation_history(summary.session_id)
            ),
            "history_count": len(manager.get_history(summary.session_id)),
            "inspection_dispatches": 0,
        }


def run_example() -> dict:
    with tempfile.TemporaryDirectory(prefix="aion-83f-") as directory:
        root = Path(directory)
        checkpoint_path = str(root / "checkpoints.sqlite")
        operations_path = str(root / "operations.sqlite")
        with ResearchSessionManager(
            checkpoint_path=checkpoint_path,
            operation_path=operations_path,
            dependencies_factory=_dependencies,
        ) as manager:
            first = manager.create_session(QUESTION, session_id="83f-session-one")
            second = manager.create_session(
                "Calculate the same dependent numerical investigation for a separate session.",
                session_id="83f-session-two",
                interaction_policy=InteractionPolicy(profile="guided"),
            )
            created_without_execution = not manager.get_operation_history(
                first.session_id
            ) and not manager.get_operation_history(second.session_id)
            first_result = manager.execute(first.session_id)
            second_result = manager.execute(second.session_id)
            first_summary = manager.inspect(first.session_id)
            before_inspection_attempts = len(
                manager.get_operation_history(first.session_id)
            )
            inspected_again = manager.inspect(first.session_id)
            after_inspection_attempts = len(
                manager.get_operation_history(first.session_id)
            )
            duplicate_rejected = False
            try:
                manager.create_session(
                    "Unrelated question", session_id=first.session_id
                )
            except ValueError:
                duplicate_rejected = True
            discovery = manager.list_sessions()
            local = {
                "created_without_execution": created_without_execution,
                "session_ids": [item.session_id for item in discovery],
                "profiles": {
                    item.session_id: item.interaction_profile for item in discovery
                },
                "first_results": first_summary.numerical_results,
                "second_results": manager.inspect(second.session_id).numerical_results,
                "same_session_ids_are_independent": (
                    first_result.session_id != second_result.session_id
                    and first_result.original_question
                    != second_result.original_question
                ),
                "identity_reuse_rejected": duplicate_rejected,
                "inspection_added_attempts": after_inspection_attempts
                - before_inspection_attempts,
                "inspection_checkpoint_unchanged": inspected_again.checkpoint_id
                == first_summary.checkpoint_id,
                "first_attempts": len(manager.get_operation_history(first.session_id)),
                "second_attempts": len(
                    manager.get_operation_history(second.session_id)
                ),
            }

        command = [sys.executable, str(Path(__file__).resolve()), "--worker"]
        worker_a = subprocess.run(
            [*command, "write", checkpoint_path, operations_path],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        worker_b = subprocess.run(
            [*command, "continue", checkpoint_path, operations_path],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        worker_c = subprocess.run(
            [*command, "inspect", checkpoint_path, operations_path],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        durable_a = json.loads(worker_a.stdout)
        durable_b = json.loads(worker_b.stdout)
        durable_c = json.loads(worker_c.stdout)
    artifacts_removed = not root.exists()

    return {
        "local_sessions": local,
        "cross_process": {
            "worker_a": durable_a,
            "worker_b": durable_b,
            "worker_c": durable_c,
            "pending_checkpoint_matches_worker_b": durable_a["checkpoint_id"]
            == durable_b["checkpoint_before"],
            "completed_checkpoint_matches_worker_c": durable_b["checkpoint_id"]
            == durable_c["checkpoint_id"],
            "inspection_dispatches": durable_c["inspection_dispatches"],
            "temporary_artifacts_removed": artifacts_removed,
        },
        "fixture_note": "Deterministic planning/synthesis fixtures; existing AION numerical tools; no live inference or retrieval.",
    }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        print(json.dumps(_worker(*sys.argv[2:]), sort_keys=True))
    else:
        print(json.dumps(run_example(), indent=2, sort_keys=True))
