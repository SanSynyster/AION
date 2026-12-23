"""SQLite-backed restart recovery tests for experiment 82B."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
experiment = importlib.import_module("95_persisted_execution_recovery")


@pytest.fixture(scope="module")
def report() -> dict:
    return experiment.run_experiment()


def test_durable_recovery_before_operation(report: dict) -> None:
    case = report["before_operation"]
    a, b = case["workers"]
    assert case["checkpoint_preserved_on_restore"] is True
    assert case["pending_work_preserved"] is True
    assert case["task_error_preserved"] is True
    assert case["committed_values_preserved"] is True
    assert case["history_preserved_on_restore"] is True
    assert case["inspection_state_unchanged"] is True
    assert case["inspection_did_not_execute"] is True
    assert case["restored_before_continuation"]["values"]["mean_result"] == 80.0
    assert (
        case["restored_before_continuation"]["values"]["percentage_change_result"]
        is None
    )
    assert case["restored_before_continuation"]["next"] == ["execute_percentage_change"]
    assert b["operation_attempts"] == {"mean": 0, "percentage_change": 1}
    assert a["operation_attempts"] == {"mean": 1, "percentage_change": 0}
    assert case["final"]["values"]["percentage_change_result"] == 15.0
    assert case["final"]["values"]["status"] == "completed"


def test_unpersisted_operation_is_repeated_after_restart(report: dict) -> None:
    case = report["after_operation_return"]
    a, b = case["workers"]
    assert case["restored_before_continuation"]["values"]["mean_result"] == 80.0
    assert (
        case["restored_before_continuation"]["values"]["percentage_change_result"]
        is None
    )
    assert case["restored_before_continuation"]["tasks"][0]["error"]
    assert a["operation_attempts"] == {"mean": 1, "percentage_change": 1}
    assert b["operation_attempts"] == {"mean": 0, "percentage_change": 1}
    assert case["history_preserved_on_restore"] is True
    after_return = next(
        item
        for item in report["comparison"]
        if item["scenario"] == "failure after percentage operation return"
    )
    assert after_return["percentage_attempts_across_workers"] == 2
    assert after_return["repeated_percentage_operation"] == 1
    assert case["final"]["values"]["percentage_change_result"] == 15.0
    assert [
        record["step_id"] for record in case["final"]["values"]["execution_records"]
    ] == [
        "mean",
        "percentage_change",
    ]


def test_finalisation_recovery_and_completed_state_inspection(report: dict) -> None:
    case = report["finalisation_failure"]
    a, b = case["workers"]
    assert case["restored_before_continuation"]["values"]["mean_result"] == 80.0
    assert (
        case["restored_before_continuation"]["values"]["percentage_change_result"]
        == 15.0
    )
    assert case["restored_before_continuation"]["next"] == ["finalise_result"]
    assert a["operation_attempts"] == {"mean": 1, "percentage_change": 1}
    assert b["operation_attempts"] == {"mean": 0, "percentage_change": 0}
    assert case["final"]["values"]["status"] == "completed"

    completed = report["before_operation"]["completed_state_inspection"]
    assert completed["matches_worker_b_final"] is True
    assert completed["history_matches_worker_b"] is True
    assert completed["operation_attempts"] == {"mean": 0, "percentage_change": 0}
    assert completed["inspection_did_not_execute"] is True
    assert completed["inspection_state_unchanged"] is True
    assert completed["restored_record_types"] == [
        "StepExecutionResult",
        "StepExecutionResult",
    ]


def test_history_inspection_and_database_cleanup(report: dict) -> None:
    for key in ("before_operation", "after_operation_return", "finalisation_failure"):
        case = report[key]
        assert case["inspection_did_not_execute"] is True
        assert case["cleanup"] is True
        assert case["checkpoint_history_before_restore"]
        assert case["checkpoint_history_after_continuation"]
        assert any(
            snapshot["parent_checkpoint_id"]
            for snapshot in case["checkpoint_history_after_continuation"]
        )
    assert report["all_temporary_databases_removed"] is True
