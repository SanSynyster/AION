"""Observed node failure and continuation behavior for experiment 82A."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
experiment = importlib.import_module("94_controlled_node_failure")


@pytest.fixture(scope="module")
def report() -> dict:
    return experiment.run_experiment()


def test_successful_baseline_uses_dependent_numeric_outputs(report: dict) -> None:
    case = report["successful"]
    assert case["failure"] is None
    assert case["final"]["values"]["mean_result"] == 80.0
    assert case["final"]["values"]["percentage_change_result"] == 15.0
    assert case["final"]["values"]["status"] == "completed"
    assert case["final"]["next"] == ()
    assert case["metrics"]["operation_attempts"] == {"mean": 1, "percentage_change": 1}
    assert case["final"]["values"]["completed_stages"] == [
        "prepare_investigation",
        "execute_mean",
        "execute_percentage_change",
        "finalise_result",
    ]


def test_failure_before_operations_preserves_committed_boundary(report: dict) -> None:
    first = report["failure_before_mean"]
    assert first["boundary"]["values"].get("mean_result") is None
    assert first["boundary"]["next"] == ("execute_mean",)
    assert first["boundary"]["tasks"][0]["error"]
    assert first["metrics"]["operation_attempts"] == {"mean": 1, "percentage_change": 1}
    assert first["metrics"]["node_entries"]["prepare"] == 1
    assert first["final"]["values"]["mean_result"] == 80.0
    assert first["final"]["values"]["percentage_change_result"] == 15.0

    second = report["failure_before_percentage"]
    assert second["boundary"]["values"]["mean_result"] == 80.0
    assert second["boundary"]["values"].get("percentage_change_result") is None
    assert second["boundary"]["next"] == ("execute_percentage_change",)
    assert second["metrics"]["operation_attempts"] == {
        "mean": 1,
        "percentage_change": 1,
    }
    assert second["metrics"]["node_entries"]["mean"] == 1
    assert second["final"]["values"]["percentage_change_result"] == 15.0


def test_post_operation_failure_repeats_uncommitted_operation(report: dict) -> None:
    case = report["failure_after_percentage_return"]
    boundary = case["boundary"]
    assert boundary["values"]["mean_result"] == 80.0
    assert boundary["values"].get("percentage_change_result") is None
    assert [
        record["step_id"] for record in boundary["values"]["execution_records"]
    ] == ["mean"]
    assert boundary["tasks"][0]["error"]
    assert case["metrics"]["operation_completions"]["percentage_change"] == 2
    assert case["metrics"]["operation_attempts"]["percentage_change"] == 2
    assert case["metrics"]["node_returns"]["percentage_change"] == 1
    assert case["final"]["values"]["percentage_change_result"] == 15.0
    assert case["final"]["values"]["status"] == "completed"


def test_later_failure_and_repeated_failure_do_not_repeat_mean(report: dict) -> None:
    finalise = report["failure_in_finalise"]
    assert finalise["boundary"]["next"] == ("finalise_result",)
    assert finalise["boundary"]["values"]["mean_result"] == 80.0
    assert finalise["boundary"]["values"]["percentage_change_result"] == 15.0
    assert finalise["metrics"]["operation_attempts"] == {
        "mean": 1,
        "percentage_change": 1,
    }
    assert finalise["metrics"]["node_entries"]["finalise"] == 2

    repeated = report["repeated_failure"]
    assert repeated["repeated_failure"]["type"] == "InjectedNodeFailure"
    assert repeated["boundary"]["tasks"][0]["error"]
    assert repeated["metrics"]["operation_attempts"] == {
        "mean": 1,
        "percentage_change": 1,
    }
    assert repeated["metrics"]["node_entries"]["percentage_change"] == 3
    assert repeated["final"]["values"]["percentage_change_result"] == 15.0


def test_checkpoint_inspection_no_saver_and_interrupt_are_distinct(
    report: dict,
) -> None:
    boundary_case = report["failure_after_percentage_return"]
    final = boundary_case["final"]["values"]
    assert final["mean_result"] == 80.0
    assert final["percentage_change_result"] == 15.0
    assert boundary_case["metrics"]["operation_attempts"]["percentage_change"] == 2
    assert boundary_case["history_at_failure"]
    assert boundary_case["history_after"]
    assert all(
        report[key]["history_inspection_unchanged"]
        for key in (
            "successful",
            "failure_before_mean",
            "failure_before_percentage",
            "failure_after_percentage_return",
            "failure_in_finalise",
            "repeated_failure",
        )
    )

    no_saver = report["no_checkpointer"]
    assert no_saver["state_inspection_error"].startswith(
        "ValueError: No checkpointer set"
    )
    assert no_saver["continuation_error"] is None
    assert no_saver["metrics"]["operation_attempts"]["mean"] == 2

    interrupt = report["interrupt_control"]
    assert interrupt["pending_task_error"] is None
    assert interrupt["interrupt_payload"]["kind"] == "continue"
    assert interrupt["response_schema"] == {"type": "boolean"}
    assert interrupt["node_entries"] == 2
    assert interrupt["pending_after_resume"] is False
