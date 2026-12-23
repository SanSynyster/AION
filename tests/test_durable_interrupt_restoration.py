"""Integration tests for durable interrupt restoration across processes."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
spec = importlib.util.spec_from_file_location(
    "aion_durable_interrupt_restoration",
    EXAMPLES / "89_durable_interrupt_restoration.py",
)
assert spec is not None and spec.loader is not None
experiment = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = experiment
spec.loader.exec_module(experiment)


def test_five_process_durable_interactive_lifecycle(run_report: dict) -> None:
    report = run_report
    workers = report["workers"]
    assert all(
        worker["returncode"] == 0 and worker["exit"] == "normal"
        for worker in workers.values()
    )
    assert report["database_existed_before_cleanup"] is True
    assert report["temporary_directory_removed"] is True

    assert all(report["comparisons"].values())
    assert report["primary_total_node_entries"] == 10
    assert report["primary_synthetic_operations"] == 1
    assert all(
        workers[role]["node_entries_before_resume"] == {} for role in ("B", "C", "D")
    )
    assert workers["E"]["inspection_metrics"]["node_entries"] == {}
    assert report["primary_node_entries"] == {
        "prepare_research": 1,
        "request_clarification": 2,
        "construct_plan": 1,
        "request_plan_decision": 2,
        "execute_synthetic_research": 1,
        "request_synthesis_preferences": 2,
        "finalise_report": 1,
    }

    final = workers["E"]["primary_final"]
    assert final["values"]["status"] == "completed"
    assert final["values"]["execution_count"] == 7
    assert final["next"] == []
    assert "runtime_dependency" not in final["values"]
    assert workers["D"]["final"]["values"] == final["values"]
    assert workers["D"]["primary_metrics"]["synthetic_research_operations"] == 0
    assert workers["E"]["inspection_metrics"]["node_entries"] == {}


def test_secondary_thread_stays_suspended_and_distinct(run_report: dict) -> None:
    report = run_report
    a = report["workers"]["A"]["secondary_snapshot"]
    e = report["workers"]["E"]["secondary_final"]
    assert a["checkpoint_id"] == e["checkpoint_id"]
    assert a["values"] == e["values"]
    assert a["interrupts"] == e["interrupts"]
    assert e["next"] == ["request_clarification"]
    assert e["interrupts"][0]["value"]["question"] == (
        "How do reproducibility practices differ across research fields?"
    )
    assert (
        report["workers"]["B"]["secondary_snapshot"]["checkpoint_id"]
        == a["checkpoint_id"]
    )
    assert (
        report["workers"]["C"]["secondary_snapshot"]["checkpoint_id"]
        == a["checkpoint_id"]
    )


def test_stale_guard_and_invalid_response_after_restart(run_report: dict) -> None:
    report = run_report
    c = report["workers"]["C"]
    invalid = c["invalid_control"]
    assert c["stale_guard_unchanged"] is True
    assert c["stale_guard"]["accepted"] is False
    assert invalid["failure"]["type"] == "ValidationError"
    assert invalid["failure"]["error_count"] > 0
    assert invalid["after_invalid"]["interrupts"]
    assert invalid["metrics"]["returned"] == 1
    assert invalid["final"]["values"]["accepted"]["research_scope"] == (
        "Restart validation control"
    )
    assert invalid["final"]["next"] == []


def test_stage_contracts_reject_cross_stage_values() -> None:
    with pytest.raises(ValidationError):
        experiment.workflow.PlanDecision.model_validate(
            experiment.workflow.valid_comparative()
        )
    with pytest.raises(ValidationError):
        experiment.workflow.SynthesisPreferences.model_validate(
            {
                "format": "brief",
                "include_limitations": "true",
                "include_methodology": False,
            }
        )


@pytest.fixture(scope="module")
def run_report() -> dict:
    return experiment.run_experiment()
