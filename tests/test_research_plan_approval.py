"""Focused tests for Experiment 81A plan approval."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
spec = importlib.util.spec_from_file_location(
    "aion_research_plan_approval", EXAMPLES / "90_research_plan_approval.py"
)
assert spec is not None and spec.loader is not None
experiment = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = experiment
spec.loader.exec_module(experiment)


@pytest.fixture(scope="module")
def report() -> dict:
    return experiment.run_experiment()


def test_actual_plan_contracts_and_numerical_dependency_are_valid() -> None:
    high, executable, _, _ = experiment.numerical_plans()
    assert high.steps[0].action == "calculate"
    assert executable.execution_order() == ("mean", "improvement")
    second = executable.steps[1]
    assert second.dependencies == ("mean",)
    assert second.inputs.old_value.step_id == "mean"
    assert experiment.validate_plan(
        executable.model_dump(mode="json"),
        experiment._json(
            experiment.QuestionAnalysis(
                topic="calculation",
                intent="calculation",
                complexity="low",
                requires_external_evidence=False,
                rationale="deterministic fixture",
            )
        ),
    )["valid"]


def test_approval_executes_actual_tools_with_resolved_result(report: dict) -> None:
    state = report["numerical_final"]["values"]
    execution = state["execution"]
    assert report["numerical_resume_result"]["accepted"] is True
    assert state["execution_status"] == "completed"
    assert state["execution_count"] == len(state["completed_stages"]) == 6
    assert [item["numerical_value"] for item in execution["output_summaries"]] == [
        80.0,
        15.0,
    ]
    assert execution["resolved_reference_uses"][0]["resolved_input_value"] == 80.0
    assert report["numerical_metrics"]["operation_inputs"][1]["inputs"] == {
        "old_value": 80.0,
        "new_value": 92.0,
    }
    assert execution["resources"]["handler_dispatches"] == 2
    assert execution["resources"]["completed_actions"] == 2
    assert execution["resources"]["failed_actions"] == 0
    assert execution["resources"]["model_invocations"] is None
    assert "Relative percentage improvement" in state["output"]
    assert "not a percentage-point difference" in state["output"]


def test_rejection_revision_validation_mismatch_and_consistency(report: dict) -> None:
    rejection = report["rejection"]
    assert rejection["state"]["values"]["execution_status"] == "cancelled_by_reviewer"
    assert rejection["operations"] == 0
    assert rejection["approved_thread_unchanged"] is True

    revision = report["evidence_revision"]
    assert revision["plan_version_history"] == [1, 2]
    assert revision["original_plan_preserved"] is True
    assert revision["revalidated"] is True
    assert revision["revision_suspension_next"] == ("request_plan_decision",)
    assert revision["revision_approval_status"] == "pending"
    assert revision["approved_v2"] is True
    assert revision["final_status"] == "approved_plan_boundary_only"
    assert revision["research_executed"] == 0
    assert len(revision["decision_history"]) == 2

    assert report["invalid_plan"] == {
        "valid": False,
        "status": "invalid_plan",
        "operations": 0,
        "pending_interrupts": 0,
    }
    assert report["plan_version_mismatch"] == {
        "accepted": False,
        "reason": "plan_version_mismatch",
        "unchanged": True,
    }
    assert report["approved_plan_consistency"]["dispatch_guard_detects_change"] is True

    limit = report["revision_limit"]
    assert limit["status"] == "revision_limit"
    assert limit["revision_count"] == 1
    assert limit["pending_nodes"] == ()
    assert len(limit["decisions"]) == 2
    assert limit["operations"] == 0


def test_plan_decision_contract_and_durable_approval_restoration(report: dict) -> None:
    with pytest.raises(ValidationError):
        experiment.PlanDecision.model_validate(
            {"decision": "revise", "plan_version": 1, "revision_note": "  "}
        )
    with pytest.raises(ValidationError):
        experiment.PlanDecision.model_validate(
            {
                "decision": "approve",
                "plan_version": "1",
                "unexpected": True,
            }
        )

    durable = report["durable_approval"]
    assert durable["checkpoint_preserved"] is True
    assert durable["interrupt_preserved"] is True
    assert durable["database_removed"] is True
    first, second = durable["workers"]
    assert first["pid"] != second["pid"]
    assert first["operations"] == 0
    assert second["operations"] == 2
    assert second["decision_accepted"] is True
    assert second["final"]["values"]["execution_status"] == "completed"
    assert second["final"]["values"]["execution"]["resources"]["completed_actions"] == 2
