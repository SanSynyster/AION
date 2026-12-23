"""Integration controls for committed investigation-unit continuation."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

from aion.gap_driven_research import InvocationOutcome
from aion.iterative_investigation import InvestigationContinuationState
from aion.production_research import ProductionResearchRuntime

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
example = importlib.import_module("101_resumable_research_investigation")


@pytest.fixture(scope="module")
def report() -> dict:
    return example.run_example()


def test_continuation_snapshot_is_versioned_and_restores_typed_contracts(
    report: dict,
) -> None:
    assert report["durable"]["worker_a"]["pending"] is True
    assert report["durable"]["worker_a"]["unit"] == 0
    assert report["durable"]["worker_b"]["unit"] is None
    production = ProductionResearchRuntime(run_id="typed-continuation")
    source_snapshot = production.workspace.snapshot()
    evidence_snapshot = production.ledger.snapshot()
    production.close()
    continuation = InvestigationContinuationState(
        run_id="typed-continuation",
        original_question="Continue the existing investigation.",
        budgets=example.make_session(
            "typed-continuation"
        ).configuration.investigation_budgets,
        elapsed_execution_seconds=1.2,
        elapsed_budget_seconds=1.7,
        graph_state={"round_number": 2, "no_progress": 1},
        source_workspace=source_snapshot,
        evidence_ledger=evidence_snapshot,
        claim_generation_invocations=0,
    )
    restored = InvestigationContinuationState.restore(continuation.serialise())
    assert restored == continuation
    assert restored.budgets.followup_rounds == 3
    with pytest.raises(ValueError):
        InvestigationContinuationState.restore(
            continuation.model_copy(update={"schema_version": 2}).model_dump_json()
        )


def test_sqlite_resume_preserves_committed_work_and_does_not_repeat_it(
    report: dict,
) -> None:
    durable = report["durable"]
    worker_a, worker_b, worker_c = (
        durable["worker_a"],
        durable["worker_b"],
        durable["worker_c"],
    )
    assert durable["checkpoint_preserved_before_resume"] is True
    assert worker_a["checkpoint_id"] == worker_b["checkpoint_before_resume"]
    assert worker_b["checkpoint_id"] == worker_c["checkpoint_id"]
    assert worker_a["source_ids"] == worker_b["source_ids"]
    assert worker_b["evidence_ids"] == worker_c["evidence_ids"]
    assert worker_b["evidence_integrity"] is True
    assert worker_a["actions"] == worker_b["actions"][:1]
    assert worker_b["action_dispatches"] == 3
    assert worker_b["provider_requests"] == worker_a["provider_requests"] == 1
    assert worker_a["remaining_budget"]["production_actions"] == 4
    assert worker_a["remaining_budget"]["model_invocations"] < 8
    assert worker_b["model_invocations"] == 5
    assert worker_c["model_calls_local"] == worker_c["synthesis_calls_local"] == 0
    assert worker_c["pending"] is False
    assert durable["temporary_artifacts_removed"] is True


def test_interrupted_units_preserve_assessments_budgets_and_substantive_result(
    report: dict,
) -> None:
    worker_a, worker_b = report["durable"]["worker_a"], report["durable"]["worker_b"]
    uninterrupted = report["uninterrupted"]
    assert worker_a["remaining"]
    assert worker_b["remaining"] == uninterrupted["remaining"] == []
    assert worker_b["progress_history"] == uninterrupted["progress_history"]
    assert worker_b["actions"] == uninterrupted["actions"]
    assert worker_b["action_dispatches"] == uninterrupted["action_dispatches"]
    assert worker_b["synthesis"] == uninterrupted["synthesis"] == "success"
    assert worker_b["verification"] == uninterrupted["verification"] == "success"
    assert report["comparison"]["resumed_matches_uninterrupted"] is True
    assert report["comparison"]["nonpersistent_matches_persistent_outcome"] is True


def test_unknown_timeout_observation_round_trips_without_fabricated_measurements():
    outcome = InvocationOutcome(
        status="timeout",
        error_type="InvocationDeadlineExceeded",
        error_message="caller wait expired",
        model_invocations=1,
        latency_ms=None,
        caller_wait_ms=25.0,
        server_execution_duration_ms=None,
        timeout_seconds=0.025,
        client_wait_expired=True,
        server_generation_status="unknown",
    )
    restored = InvocationOutcome.model_validate_json(outcome.model_dump_json())
    assert restored.latency_ms is None
    assert restored.caller_wait_ms == 25.0
    assert restored.server_execution_duration_ms is None
    assert restored.server_generation_status == "unknown"
    assert restored.input_tokens is restored.output_tokens is None
