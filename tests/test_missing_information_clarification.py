"""Focused tests for Experiment 81B missing-input clarification."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
spec = importlib.util.spec_from_file_location(
    "aion_missing_information_clarification",
    EXAMPLES / "91_missing_information_clarification.py",
)
assert spec is not None and spec.loader is not None
experiment = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = experiment
spec.loader.exec_module(experiment)


@pytest.fixture(scope="module")
def report() -> dict:
    return experiment.run_experiment()


def test_complete_accuracy_runs_without_interruption(report: dict) -> None:
    complete = report["scenarios"]["A complete accuracy"]
    assert complete["initially_missing"] == []
    assert complete["clarification_requests"] == 0
    assert complete["status"] == "completed"
    assert complete["result"] == "Accuracy: 80%."
    assert complete["operation_attempts"] == complete["operation_completed"] == 1
    assert complete["provenance"] == {
        "correct_predictions": "original_question",
        "total_predictions": "original_question",
    }


def test_denominator_and_baseline_are_clarified_then_executed(report: dict) -> None:
    accuracy = report["scenarios"]["B clarified accuracy"]
    assert accuracy["initially_missing"] == ["total_predictions"]
    assert accuracy["clarification_requests"] == 1
    assert accuracy["first_suspension"]["operation_attempts"] == 0
    assert "execution" not in accuracy["first_suspension"]["values"]
    payload = accuracy["first_suspension"]["interrupt"]["value"]
    assert (
        payload["clarification_question"]
        == "How many observations were classified in total?"
    )
    assert payload["missing_required_inputs"] == ["total_predictions"]
    assert accuracy["result"] == "Accuracy: 80%."
    assert accuracy["provenance"]["correct_predictions"] == "original_question"
    assert accuracy["provenance"]["total_predictions"] == "user_clarification"
    assert accuracy["operation_attempts"] == 1

    baseline = report["scenarios"]["C clarified latency baseline"]
    assert baseline["initially_missing"] == ["old_value"]
    assert baseline["first_suspension"]["operation_attempts"] == 0
    assert baseline["operation_inputs"][0]["inputs"] == {
        "old_value": 60.0,
        "new_value": 42.0,
    }
    assert baseline["result"] == "Signed latency change: -30%; this is a 30% reduction."
    assert baseline["provenance"] == {
        "new_value": "original_question",
        "old_value": "user_clarification",
    }


def test_invalid_input_correction_unavailable_and_bounded_attempts(
    report: dict,
) -> None:
    corrected = report["invalid_correction"]
    assert corrected["status"] == "completed"
    assert corrected["clarification_attempts"] == 2
    assert corrected["rejected_response_count"] == 1
    assert corrected["clarification_errors"] == []
    assert corrected["inputs"]["total_predictions"] == 100
    assert corrected["inputs"]["total_predictions"] != 50
    assert len(corrected["execution"]["step_results"]) == 1
    assert corrected["operation_attempts"] == 1

    unavailable = report["unavailable"]
    assert unavailable["status"] == "insufficient_information"
    assert unavailable["inputs"] == {"correct_predictions": 80}
    assert (
        unavailable["result"]
        == "Cannot calculate accuracy: total_predictions was not supplied."
    )
    assert unavailable["operation_attempts"] == 0
    assert unavailable["next"] == ()

    bounded = report["bounded_attempts"]
    assert bounded["status"] == "clarification_limit"
    assert bounded["clarification_attempts"] == 3
    assert bounded["rejected_response_count"] == 3
    assert bounded["operation_attempts"] == 0
    assert bounded["next"] == ()
    assert bounded["execution"] is None
    assert all(report["focused_invalid_fixtures"].values())


def test_dependency_evidence_and_unsupported_boundaries(report: dict) -> None:
    dependent = report["scenarios"]["D dependent calculation"]
    assert dependent["status"] == "completed"
    assert dependent["clarification_requests"] == 0
    assert dependent["operation_attempts"] == dependent["operation_completed"] == 2
    assert dependent["result"] == "Mean: 80%; relative percentage improvement: 15%."
    assert dependent["operation_inputs"][1]["inputs"]["old_value"] == 80.0
    assert dependent["provenance"]["improvement.old_value"] == "previous_operation"
    assert (
        dependent["execution"]["resolved_reference_uses"][0]["resolved_input_value"]
        == 80.0
    )

    evidence = report["scenarios"]["E external evidence"]
    assert evidence["status"] == "external_evidence_required"
    assert evidence["evidence_routing_consistent"] is True
    assert evidence["clarification_requests"] == evidence["operation_attempts"] == 0
    assert "no retrieval was performed" in evidence["result"]

    unsupported = report["scenarios"]["F unsupported operation"]
    assert unsupported["status"] == "unsupported_operation"
    assert (
        unsupported["clarification_requests"] == unsupported["operation_attempts"] == 0
    )


def test_clarification_contracts_and_durable_restoration(report: dict) -> None:
    for invalid in (
        {"available": True, "total_predictions": 0},
        {"available": True, "total_predictions": -1},
        {"available": True, "total_predictions": "100"},
        {"available": True, "total_predictions": 100, "extra": 1},
    ):
        with pytest.raises(ValidationError):
            experiment.AccuracyClarification.model_validate(invalid)
    with pytest.raises(ValidationError):
        experiment.BaselineClarification.model_validate(
            {"available": True, "old_value": "60"}
        )

    durable = report["durable"]
    first, second = durable["workers"]
    assert first["returncode"] == second["returncode"] == 0
    assert first["pid"] != second["pid"]
    assert durable["checkpoint_preserved"] is True
    assert durable["interrupt_preserved"] is True
    assert durable["state_preserved"] is True
    assert first["metrics"]["operation_attempts"] == 0
    assert second["metrics"]["operation_attempts"] == 1
    assert second["final"]["values"]["result_text"] == "Accuracy: 80%."
    assert (
        second["final"]["values"]["input_provenance"]["total_predictions"]
        == "user_clarification"
    )
    assert durable["database_removed"] is True
