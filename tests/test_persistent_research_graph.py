"""Integration controls for the stage-checkpointed research graph."""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

import pytest

from aion.evidence_ledger import EvidenceLedger
from aion.iterative_investigation import (
    InvestigationBudgets,
    IterativeInvestigationRuntime,
)
from aion.production_research import ProductionResearchRuntime
from aion.research_assessment import ResearchObjective
from aion.research_run import ResearchDependencies
from aion.research_session_graph import invoke_persistent_research
from aion.retrieval.workspace import SourceWorkspace
from aion.sessions import ResearchSession

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
example = importlib.import_module("100_persistent_research_graph")


@pytest.fixture(scope="module")
def report() -> dict:
    return example.run_example()


def test_direct_route_and_existing_nonpersistent_compatibility(report: dict) -> None:
    assert report["direct"]["route"] == "direct_conceptual"
    assert "Overfitting" in report["direct"]["answer"]
    assert report["direct"]["invocation"]["status"] == "completed"
    assert report["compatibility"]["direct"]["outcome_equivalent"] is True
    evidence_match = report["compatibility"]["evidence"]
    assert evidence_match["nonpersistent_route"] == evidence_match["persistent_route"]
    assert (
        evidence_match["nonpersistent_termination"]
        == evidence_match["persistent_termination"]
    )
    assert (
        evidence_match["nonpersistent_synthesis"]
        == evidence_match["persistent_synthesis"]
    )
    assert (
        evidence_match["nonpersistent_verification"]
        == evidence_match["persistent_verification"]
    )
    assert (
        evidence_match["nonpersistent_source_count"]
        == evidence_match["persistent_source_count"]
    )
    assert (
        evidence_match["nonpersistent_evidence_count"]
        == evidence_match["persistent_evidence_count"]
    )


def test_actual_numerical_plan_dependencies_and_execution_are_preserved(
    report: dict,
) -> None:
    numeric = report["numerical"]
    assert numeric["values"] == {"mean": 80.0, "percentage_change": 15.0}
    assert [row["step_id"] for row in numeric["step_records"]] == [
        "mean",
        "percentage_change",
    ]
    assert numeric["dependency_rows"][1]["dependency_result_ids"] == ["mean"]
    assert numeric["dependency_rows"][1]["inputs"]["old_value"]["step_id"] == "mean"
    assert numeric["synthesis"] == "success"
    assert numeric["verification"] == "success"


def test_evidence_route_uses_workspace_ledger_and_grounding_checks(
    report: dict,
) -> None:
    evidence = report["evidence"]
    assert evidence["route"] == "research"
    assert evidence["source_ids"] == ["openalex:fixture-work-1"]
    assert len(evidence["evidence_ids"]) == 1
    assert evidence["integrity"] is True
    assert evidence["synthesis"] == "success"
    assert "synthetic fixture" in evidence["rendered"].lower()
    assert "Semantic evidence support was not assessed" in evidence["rendered"]


def test_completed_sqlite_session_restores_without_running_research(
    report: dict,
) -> None:
    durable = report["durable"]
    worker_a, worker_b = durable["worker_a"], durable["worker_b"]
    assert durable["checkpoint_identity_preserved"] is True
    assert worker_a["checkpoint_id"] == worker_b["checkpoint_id"]
    assert worker_b["session_id"] == "83b-durable-evidence"
    assert worker_b["source_ids"] == worker_a["source_ids"]
    assert worker_b["evidence_ids"] == worker_a["evidence_ids"]
    assert worker_b["evidence_integrity"] is True
    assert worker_b["synthesis_status"] == "success"
    assert worker_b["verification_status"] == "success"
    assert worker_b["status"] == "finalised"
    assert len(worker_b["checkpoint_history"]) >= 5
    assert durable["temporary_artifacts_removed"] is True


def test_restored_source_and_evidence_contracts_keep_registered_identity(
    report: dict,
) -> None:
    durable_session = example._session(
        example.EVIDENCE_QUESTION, "integrity-check", "research"
    )
    # The same public reconstruction boundaries are exercised by the worker; use
    # the run's complete result to check those typed contracts directly as well.
    restored, _ = example.invoke_persistent_research(
        durable_session, example.make_dependencies("evidence")
    )
    workspace = SourceWorkspace.from_snapshot(restored.source_workspace)
    ledger = EvidenceLedger.from_snapshot(restored.evidence_ledger, workspace)
    assert all(item.verify_text() for item in ledger.list_evidence())
    assert set(workspace.entries) == {"openalex:fixture-work-1"}
    assert [item.evidence_id for item in ledger.list_evidence()] == report["evidence"][
        "evidence_ids"
    ]
    assert ResearchSession.from_json(restored.to_json()) == restored


def test_unknown_invocation_outcome_blocks_synthesis_and_preserves_partial_state() -> (
    None
):
    question = "A research question with uncertain model execution"
    objective = ResearchObjective(
        objective_id="O-uncertain",
        description="Retain an unresolved assessment outcome.",
        provenance="explicit_user",
    )

    def factory(*, question, run_id, model, **_):
        production = ProductionResearchRuntime(run_id=run_id)

        def assess(*_args):
            time.sleep(0.03)
            raise TimeoutError("fixture caller wait expired")

        return IterativeInvestigationRuntime(
            run_id=run_id,
            question=question,
            objectives=(objective,),
            production=production,
            initial_executor=lambda: {
                "status": "partial",
                "requirements": [],
                "numerical_results": [
                    {
                        "result_id": "N1",
                        "operation": "calculate_mean",
                        "value": 80.0,
                        "status": "completed",
                    }
                ],
                "resources": {},
            },
            observe=lambda *_args: example.ApplicationResearchState(
                research_question=question, objectives=(objective,)
            ),
            assess=assess,
            model=model,
            model_execution_kind="simulated",
            budgets=InvestigationBudgets(
                model_invocations=1,
                production_actions=1,
                followup_rounds=0,
                invocation_timeout_seconds=0.005,
                overall_timeout_seconds=1,
            ),
        )

    dependencies = ResearchDependencies(
        model=example._model_for("evidence"),
        investigation_factory=factory,
        classify_route=lambda _: "research",
        model_execution_kind="simulated",
    )
    session = ResearchSession(
        session_id="unknown-outcome",
        original_question=question,
        configuration=example._session(
            question, "unknown-outcome-config", "research"
        ).configuration,
    )
    restored, _ = invoke_persistent_research(session, dependencies)
    assert restored.termination_reason == "uncertain_server_execution"
    raw_outcome = restored.progress["investigation"]["resources"]["invocations"][0]
    assert raw_outcome["server_generation_status"] == "unknown"
    assert raw_outcome["input_tokens"] is None
    assert restored.invocation_outcomes[0].latency_ms is None
    assert restored.invocation_outcomes[0].caller_wait_ms is not None
    assert restored.invocation_outcomes[0].server_execution_duration_ms is None
    assert restored.synthesis.status == "skipped_uncertain_upstream_invocation"
    assert restored.synthesis.actual_model_invocations == 0
    assert restored.numerical_results["N1"].value == 80.0
