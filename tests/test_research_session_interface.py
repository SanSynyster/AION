"""Application-facing persistent research-session integration tests."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import pytest

from aion.research_run import ResearchRunConfig
from aion.session_manager import ResearchSessionManager
from aion.sessions import InteractionPolicy

ROOT = Path(__file__).resolve().parents[1]


def _module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_session_interface_create_execute_discover_and_restore():
    example = _module("session_interface_example", "104_research_session_interface.py")
    report = example.run_example()
    local = report["local_sessions"]
    durable = report["cross_process"]

    assert local["created_without_execution"] is True
    assert local["identity_reuse_rejected"] is True
    assert local["inspection_added_attempts"] == 0
    assert local["inspection_checkpoint_unchanged"] is True
    assert set(local["session_ids"]) == {"83f-session-one", "83f-session-two"}
    assert local["profiles"] == {
        "83f-session-one": "autonomous",
        "83f-session-two": "guided",
    }
    assert local["first_results"] == {"mean": 80.0, "percentage_change": 15.0}
    assert local["second_results"] == local["first_results"]
    assert durable["pending_checkpoint_matches_worker_b"] is True
    assert durable["completed_checkpoint_matches_worker_c"] is True
    assert durable["worker_b"]["results"] == {"accuracy": 80.0}
    assert durable["worker_c"]["inspection_dispatches"] == 0
    assert durable["temporary_artifacts_removed"] is True


def test_manager_uses_existing_clarification_validation_and_resumes_session(tmp_path):
    interaction = _module(
        "human_intervention_example", "102_human_in_the_loop_research.py"
    )
    question = interaction.QUESTION
    with ResearchSessionManager(
        checkpoint_path=tmp_path / "checkpoints.sqlite",
        operation_path=tmp_path / "operations.sqlite",
        dependencies_factory=interaction.accuracy_dependencies,
    ) as manager:
        created = manager.create_session(
            question,
            session_id="83f-clarification",
            configuration=ResearchRunConfig(
                run_id="83f-clarification",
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
        pending_state = manager.execute(created.session_id)
        pending = manager.get_pending_intervention(created.session_id)
        assert pending_state.original_question == question
        assert pending is not None and pending.intervention_type == "clarification"

        with pytest.raises(
            ValueError, match="below its allowed minimum|cannot be below"
        ):
            manager.respond(
                created.session_id,
                pending.request_id,
                {
                    "decision": "provide",
                    "request_id": pending.request_id,
                    "values": {"total_predictions": 70},
                },
            )
        assert (
            manager.get_pending_intervention(created.session_id).request_id
            == pending.request_id
        )

        completed = manager.respond(
            created.session_id,
            pending.request_id,
            {
                "decision": "provide",
                "request_id": pending.request_id,
                "values": {"total_predictions": 100},
            },
        )
        assert completed.original_question == question
        assert completed.clarifications["total_predictions"] == 100
        assert completed.progress["clarification_provenance"]["total_predictions"] == (
            "user_clarification"
        )
        assert completed.numerical_results["accuracy"].value == 80.0
        with pytest.raises(ValueError, match="stale"):
            manager.respond(
                created.session_id,
                pending.request_id,
                {
                    "decision": "provide",
                    "request_id": pending.request_id,
                    "values": {"total_predictions": 100},
                },
            )


def test_ordinary_resume_and_recovery_do_not_bypass_missing_boundaries(tmp_path):
    example = _module(
        "session_interface_example_guards", "104_research_session_interface.py"
    )
    with ResearchSessionManager(
        checkpoint_path=tmp_path / "checkpoints.sqlite",
        operation_path=tmp_path / "operations.sqlite",
        dependencies_factory=example._dependencies,
    ) as manager:
        session = manager.create_session(
            example.QUESTION,
            session_id="83f-no-recovery",
            interaction_policy=InteractionPolicy(profile="autonomous"),
        )
        with pytest.raises(
            ValueError, match="supported committed investigation boundary"
        ):
            manager.resume(session.session_id)
        with pytest.raises(ValueError, match="no supported completed-operation"):
            manager.recover(session.session_id)


def test_manager_recovers_persisted_completed_operation_without_redispatch(tmp_path):
    recovery = _module(
        "operation_recovery_example", "103_research_operation_recovery.py"
    )

    def faulted_dependencies():
        fired = False

        def fail_after_mean(logical_id: str, _attempt_id: str) -> bool:
            nonlocal fired
            if not fired and logical_id.endswith(":mean:v1"):
                fired = True
                return True
            return False

        return recovery.dependencies(None, fault=fail_after_mean, defer=True)

    with ResearchSessionManager(
        checkpoint_path=tmp_path / "checkpoints.sqlite",
        operation_path=tmp_path / "operations.sqlite",
        dependencies_factory=faulted_dependencies,
    ) as manager:
        created = manager.create_session(
            recovery.fixture100.NUMERICAL_QUESTION,
            session_id="83f-operation",
            interaction_policy=InteractionPolicy(profile="autonomous"),
        )
        interrupted = manager.execute(created.session_id)
        assert manager.inspect(created.session_id).lifecycle == "recoverable_operation"
        mean_attempt = next(
            item
            for item in manager.get_operation_history(created.session_id)
            if item["step_id"] == "mean"
        )
        # Disable the process-local fault for the recovery graph construction.
        manager.dependencies_factory = lambda: recovery.dependencies(None, defer=True)
        completed = manager.recover(created.session_id)
        history = manager.get_operation_history(created.session_id)
        means = [item for item in history if item["step_id"] == "mean"]
        summary = manager.inspect(created.session_id)

        assert interrupted.status == "awaiting_continuation"
        assert completed.numerical_results["mean"].value == 80.0
        assert completed.numerical_results["percentage_change"].value == 15.0
        assert len(means) == 1
        assert means[0]["attempt_id"] == mean_attempt["attempt_id"]
        assert means[0]["outcome"].execution_record.resources.elapsed_ms is not None
        assert len(history) == 2
        assert summary.lifecycle == "completed"
        assert summary.reused_result_count == 1


def test_manager_continues_committed_investigation_unit(tmp_path):
    investigation = _module(
        "resumable_investigation_example", "101_resumable_research_investigation.py"
    )
    from aion.iterative_investigation import InvestigationBudgets
    from aion.research_run import ResearchRunConfig

    session_id = "83f-continuation"
    config = ResearchRunConfig(
        run_id=session_id,
        response_path="research",
        verification_mode="deterministic",
        model_call_budget=12,
        reserved_synthesis_calls=1,
        investigation_budgets=InvestigationBudgets(
            followup_rounds=3,
            model_invocations=8,
            production_actions=5,
            document_attempts=2,
            claim_invocations=0,
            invocation_timeout_seconds=3,
            overall_timeout_seconds=30,
            no_progress_rounds=2,
        ),
        overall_timeout_seconds=30,
        synthesis_timeout_seconds=3,
    )
    with ResearchSessionManager(
        checkpoint_path=tmp_path / "checkpoints.sqlite",
        dependencies_factory=investigation.make_dependencies,
    ) as manager:
        manager.create_session(
            investigation.QUESTION,
            session_id=session_id,
            configuration=config,
            interaction_policy=InteractionPolicy(profile="autonomous"),
        )
        first_unit = manager.execute(session_id)
        before = manager.inspect(session_id)
        assert before.lifecycle == "awaiting_continuation"
        assert before.completed_investigation_units >= 0

        # Continue through the existing committed-unit interrupts until the
        # graph reaches its normal terminal state.
        current = first_unit
        for _ in range(5):
            summary = manager.inspect(session_id)
            if summary.lifecycle != "awaiting_continuation":
                break
            current = manager.resume(session_id)
        final = manager.inspect(session_id)
        assert final.lifecycle in {"completed", "partial"}
        assert current.original_question == investigation.QUESTION
        assert final.source_count >= before.source_count
        assert final.evidence_count >= before.evidence_count
        assert len(
            {item.evidence_id for item in current.evidence_ledger.evidence}
        ) == len(current.evidence_ledger.evidence)
