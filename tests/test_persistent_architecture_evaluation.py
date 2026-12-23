"""Regression controls for the final integrated architecture evaluation."""

from __future__ import annotations

import importlib
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
fixture100 = importlib.import_module("100_persistent_research_graph")
fixture101 = importlib.import_module("101_resumable_research_investigation")
fixture107 = importlib.import_module("107_integrated_operation_recovery_evaluation")
fixture109 = importlib.import_module("109_persistent_architecture_evaluation")


def _resource_admission_control(
    category: str,
    *,
    prior: int,
    estimate: int,
    hard_limit: int,
) -> object:
    from aion.research_session_graph import build_persistent_research_graph
    from aion.sessions import InteractionPolicy, ResearchSession

    session_id = f"84h-c3-{category}-{prior}-{estimate}-{hard_limit}"
    operation_estimate: dict[str, object] = {category: estimate}
    if category == "cost_minor_units":
        operation_estimate["currency"] = "USD"
    session = fixture101.make_session(session_id).model_copy(
        update={
            "interaction_policy": InteractionPolicy(
                profile="autonomous", resource_approval_thresholds={category: 0}
            ),
            "progress": {
                "require_intervention_before_next_unit": True,
                "proposed_operation_id": f"{session_id}:followup",
                "proposed_resource_estimate": operation_estimate,
                "hard_resource_limits": {category: hard_limit},
                "resource_consumption": {category: prior},
            },
        }
    )
    graph = build_persistent_research_graph(fixture101.make_dependencies())
    config = {"configurable": {"thread_id": session_id}}
    result = graph.invoke({"session_json": session.to_json()}, config)
    return ResearchSession.from_json(result["session_json"])


def test_initial_plan_reuse_is_included_without_counting_uninterrupted_work():
    baseline = fixture107._measure(fixture107._run_session("84e-test-baseline"))
    recovered = fixture107._measure(
        fixture107._run_session(
            "84e-test-search-recovery", fail_on="search_scholarly_literature"
        )
    )

    assert baseline["reused_results"] == 0
    assert recovered["reused_results"] == 1
    assert recovered["physical_attempts"] == 3
    assert recovered["actual_dispatches"] == 3


def test_numerical_operation_attempts_are_visible_in_session_summary():
    with tempfile.TemporaryDirectory(prefix="aion-84e-summary-") as directory:
        root = Path(directory)
        from aion.session_manager import ResearchSessionManager

        with ResearchSessionManager(
            checkpoint_path=root / "checkpoints.sqlite",
            operation_path=root / "operations.sqlite",
            dependencies_factory=lambda: fixture100.make_dependencies("numerical"),
        ) as manager:
            template = fixture100._session(
                fixture100.NUMERICAL_QUESTION, "84e-test-numerical", "numerical"
            )
            manager.create_session(
                template.original_question,
                session_id=template.session_id,
                configuration=template.configuration,
                initial_progress=template.progress,
            )
            manager.execute(template.session_id)
            summary = manager.inspect(template.session_id)
            operations = manager.get_operation_history(template.session_id)

    assert summary.numerical_results == {
        "mean": 80.0,
        "percentage_change": 15.0,
    }
    assert summary.physical_operation_attempt_count == 2
    assert summary.completed_operation_count == 2
    assert [row["operation_type"] for row in operations] == [
        "calculate_mean",
        "calculate_percentage_change",
    ]
    assert operations[1]["resolved_inputs"]["old_value"] == 80.0
    assert operations[1]["dependency_references"][0]["producer_step_id"] == "mean"


def test_deterministic_assessment_callbacks_are_not_model_invocation_attempts():
    from aion.research_run import run_research

    result = run_research(
        fixture101.QUESTION,
        fixture101.make_session("84e-test-invocation-accounting").configuration,
        fixture101.make_dependencies(),
    )
    resources = result.investigation_outcome["resources"]

    assert resources["model_invocations"] == 5
    assert resources["model_call_records"] and len(resources["model_call_records"]) == 8
    assert result.resource_measurements.model_call_attempts == 6
    assert result.resource_measurements.model_calls_by_stage["research_assessment"] == 0
    assert result.resource_measurements.model_calls_by_stage["followup_proposal"] == 2


def test_depleted_hard_budget_blocks_before_resource_approval():
    result = fixture109._depleted_budget_approval(
        resource_consumption={"action_dispatches": 0}
    )

    assert result["termination_reason"] == "hard_resource_limit:action_dispatches"
    assert result["pending_intervention"] is False
    assert result["actual_action_dispatches"] == 1
    assert result["sources_preserved"] == 1


def test_hard_admission_uses_measured_and_disjoint_supplied_consumption():
    measured_only = fixture109._depleted_budget_approval()
    explicit_zero = fixture109._depleted_budget_approval(
        resource_consumption={"action_dispatches": 0}
    )
    prior_one_plus_measured_one = fixture109._depleted_budget_approval(
        resource_consumption={"action_dispatches": 1}, hard_limit=2
    )

    for result in (measured_only, explicit_zero, prior_one_plus_measured_one):
        assert result["termination_reason"] == "hard_resource_limit:action_dispatches"
        assert result["pending_intervention"] is False
        assert result["actual_action_dispatches"] == 1
        assert result["sources_preserved"] == 1


def test_admissible_resource_approval_remains_available_with_combined_context():
    result = fixture109._admissible_resource_approval()

    assert result["pending_type"] == "resource_approval"
    assert result["consumed_context"]["action_dispatches"] == 1
    assert result["sources_preserved"] == 1


@pytest.mark.parametrize(
    ("category", "prior", "estimate", "hard_limit"),
    [
        ("total_tokens", 900, 200, 1_000),
        ("external_requests", 900, 200, 1_000),
        ("duration_seconds", 900.0, 200.0, 1_000),
        ("cost_minor_units", 900, 200, 1_000),
    ],
)
def test_supplied_only_resource_categories_are_preserved_for_hard_admission(
    category, prior, estimate, hard_limit
):
    blocked = _resource_admission_control(
        category, prior=prior, estimate=estimate, hard_limit=hard_limit
    )

    assert blocked.termination_reason == f"hard_resource_limit:{category}"
    assert blocked.pending_intervention is None
    assert blocked.source_workspace and len(blocked.source_workspace.entries) == 1
    assert blocked.investigation_result.resources["production_actions"] == 1


def test_admissible_supplied_only_estimate_reports_preserved_remaining_allowance():
    pending = _resource_admission_control(
        "total_tokens", prior=900, estimate=50, hard_limit=1_000
    )

    assert pending.pending_intervention.intervention_type == "resource_approval"
    assert pending.pending_intervention.context["supplied_prior_consumption"] == {
        "total_tokens": 900
    }
    assert pending.pending_intervention.context["consumed"]["total_tokens"] == 900
    assert pending.pending_intervention.context["remaining"]["total_tokens"] == 100
