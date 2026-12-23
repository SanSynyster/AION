"""Uncertainty-aware reconciliation with a deterministic simulated service."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).parents[1] / "examples" / "98_uncertain_external_execution.py"
spec = importlib.util.spec_from_file_location("uncertain_external_execution", EXAMPLE)
module = importlib.util.module_from_spec(spec)
assert spec and spec.loader
sys.modules[spec.name] = module
spec.loader.exec_module(module)


@pytest.fixture(scope="module")
def experiment():
    return module.run_experiment()


def test_actual_accuracy_and_successful_simulated_external_baseline(experiment):
    baseline = experiment["baseline"]
    assert baseline["state"]["status"] == "completed"
    assert baseline["state"]["accuracy_result"] == 80
    assert baseline["state"]["external_result"]["kind"] == "synthetic_analysis"
    assert baseline["service_calls"]["dispatch_requests"] == 1
    assert baseline["service_calls"]["executions"] == 1
    assert baseline["service_calls"]["reconciliation_requests"] == 0
    assert baseline["attempt_count"] == 2
    assert baseline["snapshot"]["next"] == ()


def test_timeout_after_completion_reconciles_original_attempt_without_redispatch(
    experiment,
):
    case = experiment["cases"]["timeout_after_completion"]
    attempt = case["attempts"][0]
    assert case["initial"]["status"] == "outcome_unknown"
    assert attempt["invocation_observation"]["status"] == "caller_wait_timeout"
    assert attempt["invocation_observation"]["server_execution_status"] == "unknown"
    assert attempt["external_execution_id"] is not None
    assert attempt["external_status"] == "completed"
    assert attempt["terminal_kind"] == "completed"
    assert attempt["result"]["value"]["accuracy_percent"] == 80
    assert len(attempt["reconciliation_observations"]) == 1
    assert case["service_calls"]["dispatch_requests"] == 1
    assert case["service_calls"]["executions"] == 1
    assert case["service_calls"]["reconciliation_requests"] == 1
    assert attempt["external_resources"]["input_tokens"] == 340


def test_nonexecution_requires_confirmation_and_retry_is_explicit(experiment):
    confirmed = experiment["cases"]["confirmed_non_execution"]
    assert confirmed["status"] == "blocked_confirmed_non_execution"
    assert len(confirmed["attempts"]) == 1
    assert confirmed["attempts"][0]["external_status"] == "not_executed"
    assert confirmed["service_calls"]["executions"] == 0

    unknown = experiment["cases"]["non_execution_unconfirmed"]
    assert unknown["status"] == "outcome_unknown"
    assert unknown["service_calls"]["requests_received"] == 0
    assert unknown["service_calls"]["executions"] == 0
    assert len(unknown["attempts"]) == 1
    assert unknown["attempts"][0]["external_status"] == "unknown"

    retry = experiment["cases"]["permitted_retry_after_non_execution"]
    assert retry["status"] == "completed"
    assert len(retry["attempts"]) == 2
    assert retry["attempts"][0]["external_status"] == "not_executed"
    assert retry["attempts"][1]["terminal_kind"] == "completed"
    assert retry["service_calls"]["executions"] == 1
    assert retry["coordinator_metrics"]["explicitly_permitted_retries"] == 1


def test_running_failure_unavailable_and_reconciliation_failures(experiment):
    running = experiment["cases"]["running_then_completed"]
    assert [
        item["status"] for item in running["explicit_reconciliations_or_continuations"]
    ] == [
        "running",
        "completed",
    ]
    assert running["service_calls"]["dispatch_requests"] == 1
    assert running["service_calls"]["reconciliation_requests"] == 2

    failed = experiment["cases"]["confirmed_failure"]
    assert failed["status"] == "blocked_confirmed_failure"
    assert failed["attempts"][0]["terminal_kind"] == "confirmed_failure"
    assert failed["attempts"][0]["execution_record"].status == "failed"
    assert failed["attempts"][0]["result"] is None
    assert failed["service_calls"]["dispatch_requests"] == 1

    retry = experiment["cases"]["permitted_retry_after_failure"]
    assert len(retry["attempts"]) == 2
    assert retry["attempts"][0]["terminal_kind"] == "confirmed_failure"
    assert retry["attempts"][1]["terminal_kind"] == "completed"
    assert retry["attempts"][0]["attempt_id"] != retry["attempts"][1]["attempt_id"]
    assert retry["service_calls"]["executions"] == 2

    unavailable = experiment["cases"]["completed_result_unavailable"]
    assert unavailable["status"] == "completed_result_unavailable"
    assert unavailable["attempts"][0]["external_status"] == "completed"
    assert unavailable["attempts"][0]["external_result_available"] is False
    assert unavailable["attempts"][0]["terminal_kind"] is None
    assert unavailable["attempts"][0]["result"] is None

    assert (
        experiment["cases"]["reconciliation_unsupported"]["status"]
        == "reconciliation_unsupported"
    )
    assert experiment["cases"]["reconciliation_unknown"]["status"] == "outcome_unknown"
    assert (
        experiment["cases"]["reconciliation_timeout"]["status"]
        == "reconciliation_timeout"
    )
    assert (
        experiment["cases"]["transport_timeout"]["attempts"][0][
            "invocation_observation"
        ]["status"]
        == "transport_timeout"
    )


def test_identity_consistency_resource_unknowns_and_explicit_ground_truth_boundary(
    experiment,
):
    consistency = experiment["consistency"]
    assert consistency["wrong_investigation"] == "reconciliation_identity_mismatch"
    assert consistency["wrong_operation"] == "reconciliation_identity_mismatch"
    assert consistency["wrong_external_id"] == "reconciliation_identity_mismatch"
    assert (
        consistency["wrong_result_provenance"]
        == "reconciliation_result_provenance_mismatch"
    )
    assert consistency["changed_operation_input"] == "blocked_representation_mismatch"
    assert consistency["changed_input_attempt_count"] == 1
    assert consistency["changed_input_dispatch_requests"] == 1
    assert (
        consistency["contradictory_terminal_observation"] == "reconciliation_conflict"
    )
    assert consistency["original_completed_outcome_preserved"] is True
    assert consistency["conflicting_reconciliation_preserved"] is True

    available = experiment["cases"]["timeout_after_completion"]["resource_aggregate"]
    assert available["totals"]["input_tokens"] == 340
    assert available["complete"] is True
    unknown = experiment["cases"]["confirmed_failure"]["resource_aggregate"]
    assert unknown["totals"]["input_tokens"] is None
    assert unknown["known_subtotals"]["input_tokens"] is None
    retry = experiment["cases"]["permitted_retry_after_failure"]["resource_aggregate"]
    assert retry["totals"]["input_tokens"] is None
    assert retry["known_subtotals"]["input_tokens"] == 300
    assert retry["complete"] is False
    assert "ground truth" in experiment["ground_truth_boundary"]


def test_durable_reconciliation_partial_state_and_completed_inspection(experiment):
    durable = experiment["durable"]
    worker_a, worker_b, worker_c = durable["workers"]
    assert len({worker_a["pid"], worker_b["pid"], worker_c["pid"]}) == 3
    assert durable["checkpoint_restored_before_reconcile"] is True
    assert worker_a["state"]["accuracy_result"] == 80
    assert worker_a["state"]["status"] == "partial_external_outcome_unknown"
    assert worker_a["snapshot"]["next"] == ["execute_or_recover_external_operation"]
    assert (
        worker_a["attempts"][0]["invocation_observation"]["status"]
        == "caller_wait_timeout"
    )
    assert worker_a["attempts"][0]["external_status"] == "unknown"

    assert worker_b["pre_resume"]["state"]["accuracy_result"] == 80
    assert worker_b["pre_resume"]["attempts"][0]["terminal_kind"] is None
    assert worker_b["metrics"]["dispatch_calls"] == 0
    assert worker_b["metrics"]["reconciliation_requests"] == 1
    assert worker_b["metrics"]["recovered_results"] == 1
    assert worker_b["state"]["status"] == "completed"
    assert worker_b["state"]["external_result"]["accuracy_percent"] == 80
    assert worker_b["attempts"][0]["terminal_kind"] == "completed"
    assert (
        worker_b["attempts"][0]["invocation_observation"]["status"]
        == "caller_wait_timeout"
    )
    assert len(worker_b["attempts"][0]["reconciliation_observations"]) == 1

    assert worker_c["state"] == worker_b["state"]
    assert worker_c["metrics"]["dispatch_calls"] == 0
    assert worker_c["metrics"]["reconciliation_requests"] == 0
    assert len(worker_c["attempts"]) == 1
    assert durable["cleanup"] is True

    partial = experiment["partial_completion"]
    assert partial["status"] == "partial_external_outcome_unknown"
    assert partial["accuracy_result"] == 80
    assert partial["external_result"] is None
    assert partial["unresolved_attempt_preserved"] is True
    assert partial["resource_usage"]["input_tokens"] is None
