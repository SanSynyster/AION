"""Focused tests for Experiment 81C resource-aware admission."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
spec = importlib.util.spec_from_file_location(
    "aion_resource_aware_approval", EXAMPLES / "92_resource_aware_approval.py"
)
assert spec is not None and spec.loader is not None
experiment = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = experiment
spec.loader.exec_module(experiment)


@pytest.fixture(scope="module")
def report() -> dict:
    return experiment.run_experiment()


def test_estimate_contract_and_policy_boundaries(report: dict) -> None:
    with pytest.raises(ValidationError):
        experiment.ResourceEstimate(
            operation_id="invalid",
            estimated_model_calls="1",
            estimation_origin="fixture",
        )
    with pytest.raises(ValidationError):
        experiment.ResourceEstimate(
            operation_id="negative",
            estimated_cost_minor_units=-1,
            estimation_origin="fixture",
        )
    expected = {
        "below_soft": "autonomous",
        "at_soft": "autonomous",
        "above_soft": "approval_required",
        "exact_remaining_hard": "autonomous",
        "above_remaining_hard": "hard_budget_blocked",
    }
    assert {
        key: value["decision"] for key, value in report["threshold_cases"].items()
    } == expected


def test_autonomous_numerical_and_expensive_approval_rejection(report: dict) -> None:
    numerical = report["scenarios"]["autonomous_numerical"]
    assert numerical["status"] == "completed"
    assert numerical["approval_requests"] == 0
    assert numerical["execution_records"][0]["result"] == 21.0
    assert (
        numerical["execution_records"][0]["execution_result"]["resources"][
            "model_invocations"
        ]
        == 0
    )
    assert (
        numerical["execution_records"][0]["execution_result"]["resources"][
            "input_tokens"
        ]
        == 0
    )
    assert (
        numerical["execution_records"][0]["actual_usage"]["origin"] == "aion_executor"
    )

    approved = report["scenarios"]["expensive_approved"]
    assert approved["policy_decision"] == "approval_required"
    assert approved["approval_requests"] == 1
    record = approved["execution_records"][0]
    assert record["simulated"] is True
    assert record["measurement_origin"] == "deterministic_fixture"
    assert record["estimate"]["estimated_total_tokens"] == 7_000
    assert record["actual_usage"]["measurements"]["input_tokens"] == 7_600
    assert record["over_or_under_estimate"]["total_tokens"] == 600
    assert record["over_or_under_estimate"]["cost_minor_units"] == 1

    rejected = report["scenarios"]["expensive_rejected"]
    assert rejected["status"] == "operation_rejected"
    assert rejected["approval_requests"] == 1
    assert rejected["execution_records"] == []
    assert rejected["metrics"]["handler_dispatches"] == 0
    assert rejected["cumulative_usage"]["total_tokens"] == 0


def test_hard_and_unknown_estimates_never_assume_zero(report: dict) -> None:
    hard = report["scenarios"]["hard_budget_exceeded"]
    assert hard["status"] == "hard_budget_blocked"
    assert hard["approval_requests"] == 0
    assert hard["metrics"]["handler_dispatches"] == 0
    assert hard["execution_records"] == []

    unknown = report["scenarios"]["unknown_hard_estimate"]
    assert unknown["status"] == "resource_estimate_required"
    assert unknown["estimate"]["estimated_total_tokens"] is None
    assert unknown["approval_requests"] == 0
    assert unknown["metrics"]["handler_dispatches"] == 0

    soft_unknown = report["scenarios"]["unknown_soft_estimate_approved"]
    assert soft_unknown["estimate"]["estimated_cost_minor_units"] is None
    assert soft_unknown["approval_requests"] == 1
    assert (
        soft_unknown["execution_records"][0]["estimate"]["estimated_cost_minor_units"]
        is None
    )
    assert soft_unknown["cumulative_usage"]["cost_minor_units"] == 6
    assert soft_unknown["remaining_budget"]["cost_minor_units"] is None

    assert report["unknown_aggregation"] == {
        "current_known_zero_plus_unknown_actual": None,
        "unknown_plus_known_afterward": None,
    }
    unknown_actual = report["scenarios"]["unknown_actual_usage"]
    assert unknown_actual["cumulative_usage"]["total_tokens"] is None
    assert unknown_actual["status"] == "resource_estimate_required"
    assert unknown_actual["metrics"]["handler_dispatches"] == 1


def test_cumulative_budget_and_actual_overrun(report: dict) -> None:
    sequence = report["scenarios"]["cumulative_budget"]
    assert sequence["status"] == "partial_budget_exhausted"
    records = sequence["execution_records"]
    assert [record["operation_id"] for record in records] == [
        "sequence-1",
        "sequence-2",
    ]
    assert records[0]["estimate"]["estimated_total_tokens"] == 4_000
    assert records[0]["actual_usage"]["measurements"]["input_tokens"] == 4_500
    assert records[1]["estimate"]["estimated_total_tokens"] == 7_000
    assert records[1]["actual_usage"]["measurements"]["input_tokens"] == 7_500
    assert sequence["cumulative_usage"]["total_tokens"] == 12_000
    assert sequence["remaining_budget"]["total_tokens"] == 3_000
    assert sequence["metrics"]["handler_dispatches"] == 2

    overrun = report["scenarios"]["actual_overrun"]
    assert overrun["status"] == "partial_budget_exhausted"
    assert len(overrun["execution_records"]) == 1
    assert (
        overrun["execution_records"][0]["estimate"]["estimated_total_tokens"] == 7_000
    )
    assert overrun["cumulative_usage"]["total_tokens"] == 16_000
    assert overrun["remaining_budget"]["total_tokens"] == -1_000
    assert (
        overrun["execution_records"][0]["over_or_under_estimate"]["total_tokens"]
        == 9_000
    )
    assert overrun["metrics"]["handler_dispatches"] == 1


def test_approval_identity_and_durable_restoration(report: dict) -> None:
    assert report["approval_consistency"] == {
        "changed_estimate_rejected": True,
        "changed_operation_rejected": True,
        "wrong_operation_identity_rejected_before_invoke": True,
        "checkpoint_unchanged": True,
    }
    durable = report["durable"]
    first, second = durable["workers"]
    assert first["pid"] != second["pid"]
    assert first["returncode"] == second["returncode"] == 0
    assert durable["checkpoint_preserved"] is True
    assert durable["interrupt_preserved"] is True
    assert durable["state_preserved"] is True
    assert first["metrics"]["handler_dispatches"] == 0
    assert second["metrics"]["simulated_dispatches"] == 1
    assert second["final"]["values"]["status"] == "completed"
    assert durable["database_removed"] is True
