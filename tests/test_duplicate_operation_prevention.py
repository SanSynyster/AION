"""Recovery-aware durable result reuse at the completed-outcome boundary."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

EXAMPLE = (
    Path(__file__).parents[1] / "examples" / "97_duplicate_operation_prevention.py"
)
spec = importlib.util.spec_from_file_location("duplicate_operation_prevention", EXAMPLE)
experiment_module = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(experiment_module)


@pytest.fixture(scope="module")
def experiment():
    return experiment_module.run_experiment()


def test_first_execution_and_completed_result_reuse_do_not_duplicate_dispatch_or_records(
    experiment,
):
    successful = experiment["successful_baseline"]
    assert successful["error"] is None
    assert successful["status"] == "completed"
    assert successful["results"] == {"mean": 80, "percentage_change": 15}
    assert successful["dispatches"] == {"mean": 1, "percentage_change": 1}
    assert successful["reuses"] == {"mean": 0, "percentage_change": 0}
    assert successful["attempt_count"] == 2

    reused = experiment["recovery_aware"]
    assert reused["continuation_error"] is None
    assert reused["final_state"]["status"] == "completed"
    assert reused["final_state"]["mean_result"] == 80
    assert reused["final_state"]["percentage_change_result"] == 15
    assert reused["dispatches"] == {"mean": 1, "percentage_change": 1}
    assert reused["node_entries"]["percentage_change"] == 2
    assert reused["reused_results"] == {"mean": 0, "percentage_change": 1}
    assert reused["attempt_count_after_resume"] == 1
    assert reused["attempt_ids_after_resume"] == [reused["original_attempt_id"]]
    assert reused["metrics"]["reuse_observations"] == [
        {
            "step_id": "percentage_change",
            "attempt_id": reused["original_attempt_id"],
        }
    ]
    assert (
        reused["original_record_after_resume"]["execution_record"].status == "completed"
    )
    assert (
        reused["original_record_after_resume"][
            "execution_record"
        ].resources.tool_requests
        == 1
    )
    pct_records = [
        item
        for item in reused["final_state"]["execution_records"]
        if item["step_id"] == "percentage_change"
    ]
    assert len(pct_records) == 1

    tracking_only = experiment["tracking_only"]
    assert tracking_only["dispatches"] == 2
    assert tracking_only["attempt_count"] == 2
    assert tracking_only["repeated_operations"] == 1
    assert tracking_only["final_result"] == 15
    assert experiment["dispatch_reduction"] == 1
    assert (
        tracking_only["multiple_completed_recovery_decision"]
        == "reuse_completed_result"
    )
    assert (
        tracking_only["selected_original_attempt_id"] == tracking_only["attempt_ids"][0]
    )
    assert tracking_only["all_tracking_attempts_preserved"] == 2


def test_representation_and_outcome_controls_are_conservative(experiment):
    decisions = experiment["applicability"]
    assert decisions["matching"] == "reuse_completed_result"
    assert decisions["repeated_matching"] == "reuse_completed_result"
    assert decisions["repeated_inspection_attempt_count"] == 1
    assert decisions["changed_inputs"] == "blocked_representation_mismatch"
    assert decisions["changed_operation_type"] == "blocked_representation_mismatch"
    assert decisions["changed_dependency"] == "blocked_representation_mismatch"
    assert decisions["different_investigation"] == "dispatch_new_operation"
    assert decisions["unresolved_attempt"] == "blocked_unresolved_attempt"
    assert decisions["confirmed_failure"] == "blocked_confirmed_failure"
    assert decisions["multiple_equivalent"] == "reuse_completed_result"
    assert decisions["selected_attempt_is_earliest"] is True
    assert (
        decisions["inconsistent_completed"] == "blocked_inconsistent_completed_results"
    )

    for case in experiment["incomplete_controls"].values():
        assert case["decision"] == "blocked_unresolved_attempt"
        assert case["status"] == "blocked_unresolved_attempt"
        assert (
            case["attempt_count_before_resume"]
            == case["attempt_count_after_resume"]
            == 1
        )
        assert case["percentage_change_result"] is None
        assert case["mean_result"] == 80


def test_durable_cross_process_reuse_and_completed_inspection(experiment):
    durable = experiment["durable"]
    worker_a = durable["worker_a"]
    worker_b = durable["worker_b"]
    worker_c = durable["worker_c"]

    assert worker_a["pid"] != worker_b["pid"] != worker_c["pid"]
    assert worker_a["snapshot"]["next"] == ["execute_percentage_change"]
    assert (
        worker_b["pre_resume"]["snapshot"]["checkpoint_id"]
        == worker_a["snapshot"]["checkpoint_id"]
    )
    assert worker_b["pre_resume"]["snapshot"]["next"] == ["execute_percentage_change"]
    assert worker_b["pre_resume"]["state"]["mean_result"] == 80
    assert "percentage_change_result" not in worker_b["pre_resume"]["state"]
    assert worker_b["pre_resume"]["operation_records"][-1]["result"]["value"] == 15
    assert worker_b["snapshot"]["next"] == []
    assert worker_b["state"]["status"] == "completed"
    assert worker_b["state"]["mean_result"] == 80
    assert worker_b["state"]["percentage_change_result"] == 15
    assert worker_b["metrics"]["operation_attempts"] == {
        "mean": 0,
        "percentage_change": 0,
    }
    assert worker_b["metrics"]["reused_results"]["percentage_change"] == 1
    assert worker_b["attempt_count"] == 1
    assert worker_b["state"]["execution_records"][-1]["step_id"] == "percentage_change"

    assert worker_c["snapshot"]["next"] == []
    assert (
        worker_c["snapshot"]["checkpoint_id"] == worker_b["snapshot"]["checkpoint_id"]
    )
    assert worker_c["state"] == worker_b["state"]
    assert worker_c["metrics"]["operation_attempts"] == {
        "mean": 0,
        "percentage_change": 0,
    }
    assert worker_c["attempt_count"] == 1
    assert durable["cleanup"] is True
