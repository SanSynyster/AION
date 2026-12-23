"""Persistent research-session state and SQLite restoration controls."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from aion.evidence_ledger import EvidenceLedger
from aion.retrieval.workspace import SourceWorkspace
from aion.sessions import ResearchSession

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
example = importlib.import_module("99_persistent_research_state")


@pytest.fixture(scope="module")
def durable_report() -> dict:
    return example.run_example()


def test_new_session_and_versioned_typed_round_trip() -> None:
    created = ResearchSession(
        session_id="session-a", original_question="A bounded question"
    )
    assert created.status == "created"
    assert created.research_plan is None
    assert created.evidence_ledger is None
    restored = ResearchSession.from_json(created.to_json())
    assert restored == created
    assert restored.schema_version == 1
    with pytest.raises(ValidationError):
        ResearchSession.from_json(
            created.model_copy(update={"schema_version": 2}).to_json()
        )
    payload = json.loads(created.to_json())
    payload.pop("session_id")
    with pytest.raises(ValidationError):
        ResearchSession.from_json(json.dumps(payload))


def test_partial_state_restores_sources_evidence_execution_and_uncertainty() -> None:
    session = example.build_session()
    restored = ResearchSession.from_json(session.to_json())
    workspace = SourceWorkspace.from_snapshot(restored.source_workspace)
    ledger = EvidenceLedger.from_snapshot(restored.evidence_ledger, workspace)
    assert set(workspace.entries) == {"fixture:fixture-1", "fixture:fixture-2"}
    assert [row.evidence_id for row in ledger.list_evidence()] == [
        row.evidence_id for row in session.evidence_ledger.evidence
    ]
    assert all(row.verify_text() for row in ledger.list_evidence())
    assert len(ledger.list_relationships()) == 2
    assert restored.numerical_results["mean"].value == 80.0
    assert restored.numerical_results["relative_change"].value == 15.0
    assert restored.executable_plan.steps[1].inputs.old_value.step_id == "mean"
    assert (
        restored.plan_execution.resolved_reference_uses[0].resolved_input_value == 80.0
    )
    assert all(
        type(row).__name__ == "StepExecutionResult"
        for row in restored.step_execution_records
    )
    assert restored.invocation_outcomes[1].client_wait_expired is True
    assert restored.invocation_outcomes[1].server_generation_status == "unknown"
    assert restored.invocation_outcomes[1].input_tokens is None
    assert restored.status == "in_progress"
    assert [row.requirement_id for row in restored.remaining_work] == [
        "evidence-review"
    ]
    assert restored.plan_execution.resources.input_tokens is None


def test_completed_fixture_and_invalid_consistency_are_preserved_or_rejected() -> None:
    completed = example.build_session(completed=True)
    assert completed.status == "completed"
    assert completed.rendered_result is not None
    assert completed.synthesis.status == "deterministic_no_evidence"

    payload = json.loads(example.build_session().to_json())
    payload["original_question"] = ""
    with pytest.raises(ValidationError):
        ResearchSession.from_json(json.dumps(payload))

    payload = json.loads(example.build_session().to_json())
    payload["plan_execution"]["resources"]["handler_dispatches"] = -1
    with pytest.raises(ValidationError):
        ResearchSession.from_json(json.dumps(payload))

    payload = json.loads(example.build_session().to_json())
    payload["source_workspace"]["entries"] = []
    with pytest.raises(ValidationError):
        ResearchSession.from_json(json.dumps(payload))

    payload = json.loads(example.build_session().to_json())
    payload["evidence_ledger"]["relationships"][0]["evidence_id"] = "ev:missing"
    with pytest.raises(ValidationError):
        ResearchSession.from_json(json.dumps(payload))

    payload = json.loads(example.build_session().to_json())
    payload["executable_plan"]["steps"][1]["inputs"]["old_value"]["step_id"] = (
        "missing-step"
    )
    with pytest.raises(ValidationError):
        ResearchSession.from_json(json.dumps(payload))


def test_durable_sqlite_round_trip_uses_checkpoint_state(durable_report: dict) -> None:
    result = durable_report["sqlite"]
    assert result["checkpoint_identity_preserved"] is True
    assert result["worker_a"]["checkpoint_id"] == result["worker_b"]["checkpoint_id"]
    assert result["worker_b"]["status"] == "in_progress"
    assert result["worker_b"]["mean"] == 80.0
    assert result["worker_b"]["relative_change"] == 15.0
    assert result["worker_b"]["evidence_integrity"] is True
    assert result["worker_b"]["step_record_types"] == [
        "StepExecutionResult",
        "StepExecutionResult",
    ]
    assert result["worker_b"]["unknown_usage"] is True
    assert result["subprocess_artifacts_removed"] is True
