"""Composition tests for AION-007D experiment 81D."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
experiment = importlib.import_module("93_conditional_human_intervention")


@pytest.fixture(scope="module")
def report() -> dict:
    return experiment.run_experiment()


def _row(report: dict, scenario: str, profile: str) -> dict:
    return next(
        row
        for row in report["comparison_table"]
        if row["scenario"] == scenario and row["profile"] == profile
    )


def test_profile_policies_and_matched_numerical_equivalence(report: dict) -> None:
    mean = {profile: _row(report, "mean", profile) for profile in experiment.PROFILES}
    assert [mean[p]["plan"] for p in experiment.PROFILES] == [0, 0, 1]
    assert all(row["status"] == "completed" for row in mean.values())
    assert {
        tuple(item["value"] for item in row["results"]) for row in mean.values()
    } == {(21.0,)}

    clarification = {
        profile: _row(report, "accuracy", profile) for profile in experiment.PROFILES
    }
    assert all(row["clarification"] == 1 for row in clarification.values())
    assert [clarification[p]["plan"] for p in experiment.PROFILES] == [0, 0, 1]
    assert all(row["results"][0]["value"] == 80.0 for row in clarification.values())
    assert report["numerical_results_equal"] == {
        "mean": True,
        "accuracy": True,
        "dependent": True,
    }


def test_dependent_plan_and_expensive_operation_routing(report: dict) -> None:
    dependent = {
        profile: _row(report, "dependent", profile) for profile in experiment.PROFILES
    }
    assert [dependent[p]["plan"] for p in experiment.PROFILES] == [0, 1, 1]
    assert all(row["clarification"] == 0 for row in dependent.values())
    assert all(
        [item["value"] for item in row["results"]] == [80.0, 15.0]
        for row in dependent.values()
    )
    assert all(row["operation_attempts"] == 2 for row in dependent.values())
    assert all(row["completed_operations"] == 2 for row in dependent.values())

    expensive = {
        profile: _row(report, "expensive", profile) for profile in experiment.PROFILES
    }
    assert all(row["resource"] == 1 for row in expensive.values())
    assert [expensive[p]["plan"] for p in experiment.PROFILES] == [0, 0, 1]
    assert all(row["operation_attempts"] == 1 for row in expensive.values())
    assert all(row["status"] == "completed" for row in expensive.values())


def test_multiple_interventions_partial_completion_and_terminal_gates(
    report: dict,
) -> None:
    accepted = report["combined_approved"]["state"]
    assert [item["type"] for item in report["combined_approved"]["accepted"]] == [
        "required_input_clarification",
        "research_plan_approval",
        "resource_operation_approval",
    ]
    assert accepted["input_provenance"]["total_predictions"] == "user_clarification"
    assert [item["value"] for item in accepted["results"]] == [
        80.0,
        "Synthetic result for combined-expensive-001.",
    ]
    assert report["combined_approved"]["metrics"]["simulated_dispatches"] == 1

    rejected = report["combined_rejected"]
    assert rejected["state"]["status"] == "partial_resource_rejected"
    assert rejected["state"]["results"][0]["value"] == 80.0
    assert len(rejected["state"]["execution_records"]) == 1
    assert rejected["metrics"]["simulated_dispatches"] == 0

    assert all(
        item["status"] == "hard_budget_blocked"
        for item in report["hard_controls"].values()
    )
    assert all(
        item["requests"] == {"clarification": 0, "plan": 0, "resource": 0}
        for item in report["hard_controls"].values()
    )
    assert report["unsupported"] == {
        "status": "unsupported_operation",
        "requests": {"clarification": 0, "plan": 0, "resource": 0},
        "dispatches": 0,
    }
    assert report["evidence"]["status"] == "retrieval_required"
    assert report["evidence"]["requests"]["clarification"] == 0
    assert report["evidence"]["dispatches"] == 0

    assert report["approval_consistency"] == {
        "plan_matches_approval": True,
        "changed_plan_rejected": True,
        "operation_matches_approval": True,
        "changed_operation_rejected": True,
        "changed_estimate_rejected": True,
    }


def test_durable_multi_intervention_restoration(report: dict) -> None:
    durable = report["durable"]
    assert durable["all_exit_zero"] is True
    assert durable["a_to_b_checkpoint_preserved"] is True
    assert durable["a_to_b_clarification_preserved"] is True
    assert durable["a_to_b_schema_preserved"] is True
    assert durable["b_to_c_checkpoint_preserved"] is True
    assert durable["b_to_c_plan_preserved"] is True
    assert durable["b_to_c_schema_preserved"] is True
    assert durable["c_to_d_checkpoint_preserved"] is True
    assert durable["c_to_d_resource_preserved"] is True
    assert durable["c_to_d_schema_preserved"] is True
    assert durable["numeric_result_preserved_c_to_d"] is True
    assert durable["final_status"] == "completed"
    assert durable["simulated_dispatches"] == 1
    assert durable["database_removed"] is True
