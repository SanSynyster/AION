"""Integration tests for persisted research decisions in the AION graph."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

from aion.sessions import (
    InteractionPolicy,
    InterventionRequest,
    ResearchSession,
    ResourceEstimate,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
example = importlib.import_module("102_human_in_the_loop_research")


@pytest.fixture(scope="module")
def report() -> dict:
    return example.run_example()


def test_default_direct_route_has_no_unnecessary_intervention(report: dict) -> None:
    assert report["direct"]["route"] == "direct_conceptual"
    assert report["direct"]["interventions"] == 0
    assert report["direct"]["status"] == "finalised"


def test_required_input_clarification_precedes_plan_and_resource_approval(
    report: dict,
) -> None:
    worker = report["durable"]["worker_b"]
    assert worker["decision_types"] == [
        "clarification",
        "proposal_approval",
        "resource_approval",
    ]
    assert worker["clarifications"] == {"total_predictions": 100}
    assert worker["clarification_provenance"] == {
        "total_predictions": "user_clarification"
    }
    assert worker["original_question"] == example.QUESTION
    assert worker["numerical_results"] == {"accuracy": 80.0}
    assert worker["dispatches"] == 1


def test_invalid_stale_and_unavailable_responses_do_not_authorize_execution(
    report: dict,
) -> None:
    assert report["invalid_decisions"] == {
        "stale_request_rejected": True,
        "denominator_below_correct_rejected": True,
        "pending_request_preserved": True,
    }
    assert report["unavailable"] == {
        "results": 0,
        "status": "blocked",
        "termination_reason": "required_information_unavailable",
    }


def test_proposal_and_resource_rejection_preserve_correct_outcomes(
    report: dict,
) -> None:
    assert report["proposal_rejection"] == {
        "status": "stopped",
        "termination_reason": "proposal_approval_rejected",
        "investigation_started": False,
    }
    assert report["resource_rejection"] == {
        "status": "stopped",
        "termination_reason": "resource_approval_rejected",
        "accuracy_result_present": False,
        "clarification_preserved": True,
    }
    assert report["hard_limit"]["status"] == "blocked"
    assert report["hard_limit"]["termination_reason"] == (
        "hard_resource_limit:action_dispatches"
    )
    assert report["hard_limit"]["pending_intervention"] is False
    assert report["hard_limit"]["dispatches"] == 0


def test_profiles_apply_only_configured_proposal_review(report: dict) -> None:
    profiles = report["profiles"]
    assert profiles["autonomous"]["intervention_types"] == []
    assert profiles["guided"]["intervention_types"] == ["proposal_approval"]
    assert profiles["approval_based"]["intervention_types"] == ["proposal_approval"]
    assert {row["evidence_count"] for row in profiles.values()} == {1}
    assert {row["dispatches"] for row in profiles.values()} == {4}


def test_fresh_process_restores_decision_and_inspection_does_no_work(
    report: dict,
) -> None:
    durable = report["durable"]
    a, b, c = durable["worker_a"], durable["worker_b"], durable["worker_c"]
    assert b["decision_ids"][0] == a["request_id"]
    assert a["checkpoint_id"] == b["checkpoint_before"]
    assert b["checkpoint_id"] == c["checkpoint_id"]
    assert a["session_id"] == b["session_id"] == c["session_id"]
    assert c["pending"] is False
    assert c["dispatches"] == 0
    assert durable["temporary_artifacts_removed"] is True


def test_interaction_policy_is_typed_and_default_is_autonomous() -> None:
    session = ResearchSession(
        session_id="default-profile",
        original_question="A stable original question.",
    )
    assert session.interaction_policy == InteractionPolicy(profile="autonomous")
    restored = ResearchSession.from_json(session.to_json())
    assert restored.interaction_policy.profile == "autonomous"
    assert restored.original_question == session.original_question


def test_approval_identity_binds_the_reviewed_representation_and_unknown_estimate():
    first = InterventionRequest.identified(
        session_id="identity-control",
        intervention_type="proposal_approval",
        representation={"question": "Q", "strategy": "search"},
        reason="Review this proposal.",
        context={"strategy": "search"},
        response_schema={"decision": ["approve", "reject"]},
        proposal_id="proposal-v1",
    )
    changed = InterventionRequest.identified(
        session_id="identity-control",
        intervention_type="proposal_approval",
        representation={"question": "Q", "strategy": "calculate"},
        reason="Review this proposal.",
        context={"strategy": "calculate"},
        response_schema={"decision": ["approve", "reject"]},
        proposal_id="proposal-v2",
    )
    assert first.request_id != changed.request_id
    assert (
        ResourceEstimate(model_calls=None, action_dispatches=None).model_calls is None
    )
    with pytest.raises(ValueError, match="explicit currency"):
        ResourceEstimate(cost_minor_units=5)
