"""Integrated production-operation recovery evaluation controls."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

evaluation = importlib.import_module("107_integrated_operation_recovery_evaluation")


def test_search_inspection_and_evidence_recovery_preserve_results() -> None:
    results = evaluation._operation_scenarios()
    reference = results["uninterrupted_reference"]

    assert reference["status"] == "finalised"
    assert reference["source_count"] == 1
    assert reference["evidence_count"] == 1
    assert reference["evidence_integrity"]
    for operation in (
        "search_scholarly_literature",
        "inspect_source",
        "read_source_sections",
    ):
        recovered = results[f"recover_{operation}"]
        assert recovered["fault_fired"]
        assert recovered["recovery_count"] == 1
        assert recovered["status"] == "finalised"
        assert recovered["operation_types"].count(operation) == 1
        assert recovered["physical_attempts"] == 3
        assert recovered["matches_reference_content"]
        assert recovered["evidence_integrity"]


def test_approval_and_hard_budget_survive_operation_recovery() -> None:
    approved = evaluation._approved_recovery()
    assert approved["fault_fired"]
    assert approved["request_operation_id"].endswith(":g1:g1:v1")
    assert approved["decision_history_at_recovery"] == 1
    assert approved["final_status"] == "finalised"
    assert approved["search_attempts"] == 1
    assert approved["intervention_history"] == 1
    assert approved["pending_intervention"] is None

    rejected = evaluation._rejected_approval_control()
    assert rejected["lifecycle"] == "rejected"
    assert rejected["attempt_count"] == 0
    assert rejected["source_count"] == 0
    assert rejected["decision_history"] == 1

    limited = evaluation._measure(
        evaluation._run_session(
            "84c-test-budget", fail_on="search_scholarly_literature", action_budget=2
        )
    )
    assert limited["actual_dispatches"] == 2
    assert limited["termination_reason"] == "production_action_budget_exhausted"
    assert limited["evidence_count"] == 0


def test_recovered_followup_dispatches_consume_the_original_action_budget_once() -> (
    None
):
    reference = evaluation._measure(
        evaluation._run_session("84h-c1-reference", action_budget=2)
    )
    search = evaluation._measure(
        evaluation._run_session(
            "84h-c1-search", fail_on="search_scholarly_literature", action_budget=2
        )
    )
    inspection = evaluation._measure(
        evaluation._run_session(
            "84h-c1-inspection", fail_on="inspect_source", action_budget=2
        )
    )
    evidence_read = evaluation._measure(
        evaluation._run_session(
            "84h-c1-evidence-read", fail_on="read_source_sections", action_budget=3
        )
    )

    for measured in (reference, search, inspection):
        assert measured["actual_dispatches"] == 2
        assert (
            measured["investigation_resource_measurements"]["production_actions"] == 2
        )
        assert measured["evidence_count"] == 0
        assert measured["termination_reason"] == "production_action_budget_exhausted"
    assert search["reused_results"] == 1
    assert search["operation_types"].count("search_scholarly_literature") == 1
    assert inspection["reused_results"] == 1
    assert inspection["operation_types"].count("inspect_source") == 1

    assert evidence_read["actual_dispatches"] == 3
    assert (
        evidence_read["investigation_resource_measurements"]["production_actions"] == 3
    )
    assert evidence_read["reused_results"] == 1
    assert evidence_read["evidence_count"] == 1
    assert evidence_read["evidence_integrity"]
    assert evidence_read["termination_reason"] == "provisional_coverage_achieved"


def test_unresolved_and_fresh_process_recovery_are_conservative() -> None:
    unresolved = evaluation._incomplete_attempt_control()
    assert unresolved["lifecycle"] == "blocked_unresolved_operation"
    assert unresolved["attempts"] == 1
    assert unresolved["terminal_kind"] is None
    assert unresolved["source_count"] == 0

    durable = evaluation._durable_manager_recovery()
    worker_a = durable["worker_a"]
    worker_b = durable["worker_b"]
    worker_c = durable["worker_c"]
    assert durable["temporary_artifacts_removed"]
    assert worker_a["lifecycle"] == "recoverable_operation"
    assert worker_a["attempt_id"] == worker_b["initial_attempt_id"]
    assert worker_b["status"] == "finalised"
    assert worker_b["evidence_count"] == 1
    assert worker_b["evidence_integrity"]
    assert worker_b["final_attempts"] == 3
    assert worker_c["attempts_before"] == worker_c["attempts_after"] == 3
    assert worker_c["research_dispatches_during_inspection"] == 0
