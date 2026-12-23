"""Matched multi-session and strict-restoration controls."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
evaluation = importlib.import_module("108_research_session_isolation_evaluation")


@pytest.fixture(scope="module")
def evaluated_sessions() -> dict:
    return evaluation.run_example()


def test_interleaved_sessions_keep_state_and_decisions_isolated(
    evaluated_sessions,
) -> None:
    result = evaluated_sessions
    worker_a = result["worker_a"]
    worker_b = result["worker_b"]
    worker_c = result["worker_c"]

    assert result["temporary_artifacts_removed"]
    assert len(worker_a["session_ids"]) == len(set(worker_a["session_ids"])) == 8
    assert set(worker_a["session_ids"]) == set(worker_a["discovered_ids"])
    assert set(worker_a["creation_attempt_counts"].values()) == {0}
    assert worker_a["unrelated_identity_reuse_rejected"]
    assert worker_a["numerical"]["numerical_results"] == {
        "mean": 80.0,
        "percentage_change": 15.0,
    }
    assert (
        worker_a["numerical_twin"]["numerical_results"]
        == worker_a["numerical"]["numerical_results"]
    )
    assert worker_a["numerical"]["execution_run_ids"] == [
        "84d-numerical",
        "84d-numerical",
    ]
    assert worker_a["numerical_twin"]["execution_run_ids"] == [
        "84d-numerical-twin",
        "84d-numerical-twin",
    ]
    assert set(worker_a["evidence"]["logical_operation_ids"]).isdisjoint(
        worker_a["no_progress"]["logical_operation_ids"]
    )
    assert worker_a["recovered_operation"]["fault_fired"]
    assert worker_a["recovered_operation"]["lifecycle"] == "recoverable_operation"

    assert worker_b["cross_session_response_rejected"]
    assert worker_b["pending_preserved_after_rejection"]
    for session_id in ("84d-clarify-a", "84d-clarify-b"):
        assert worker_b["after"][session_id]["numerical_results"] == {"accuracy": 80.0}
        assert worker_b["after"][session_id]["decision_count"] == 1
    assert worker_b["untouched_numerical_unchanged"]
    assert worker_b["numerical_twin_unchanged"]
    assert all(worker_b["unrelated_sessions_unchanged"].values())
    assert worker_b["recovered_operation_attempt_id_preserved"]
    assert worker_b["recovered_operation_final"]["evidence_count"] == 1
    assert worker_b["budget_limited_final"]["termination_reason"] == (
        "production_action_budget_exhausted"
    )
    assert worker_a["evidence"]["remaining_budgets"]["action_dispatches"] == 4
    assert worker_a["budget_limited"]["production_actions_consumed"] == 1
    assert worker_a["no_progress"]["investigation_failure"] is None
    assert worker_b["no_progress_before_resume"] == 1
    assert worker_b["no_progress_resume_rejected"]
    assert worker_b["no_progress_termination"] == "no_useful_supported_followup"

    assert worker_c["repeated_inspection_unchanged"]
    assert worker_c["research_dispatches_during_inspection"] == 0
    assert worker_c["operation_counts_before"] == worker_c["operation_counts_after"]


def test_strict_mode_restores_application_state_but_reports_checkpoint_types(
    evaluated_sessions,
) -> None:
    result = evaluated_sessions
    strict = result["worker_c"]["strict_probe"]
    errors = result["worker_c"]["strict_probe_stderr"]
    assert all(item["strict_msgpack_enabled"] for item in strict.values())
    for session_id, probe in strict.items():
        restored = probe["sessions"][session_id]
        assert restored["restored"]
        assert restored["checkpoint_history_count"] > 0
    assert errors["84d-numerical"]
    assert errors["84d-clarify-a"]
    blocked_types = {
        line.split("Blocked deserialization of ", 1)[1].split(" -", 1)[0]
        for value in errors.values()
        for line in value.splitlines()
        if "Blocked deserialization of " in line
    }
    assert {
        "aion.research_plans.ExecutableResearchPlan",
        "aion.plan_executor.PlanExecutionBudget",
        "aion.research_plans.StepExecutionResult",
        "aion.plan_executor.NumericalResultOutput",
        "aion.plan_executor.ResolvedReferenceUse",
        "aion.plan_executor.PlanExecutionEvent",
        "aion.research_plans.PercentageChangeInputs",
        "aion.research_plans.MeanInputs",
        "aion.research_plans.AccuracyInputs",
    } <= blocked_types
    numerical = strict["84d-numerical"]["sessions"]["84d-numerical"]
    assert numerical["typed_plan"] == "ExecutableResearchPlan"
    assert numerical["typed_step_records"] == ["StepExecutionResult"] * 2
    assert (
        strict["84d-clarify-a"]["sessions"]["84d-clarify-a"][
            "historical_pending_interventions"
        ]
        >= 1
    )
