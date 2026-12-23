"""Round-trip a typed AION research session through SQLite checkpoints."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from aion.evidence import EvidenceLink, ResearchClaim, make_evidence_record
from aion.evidence_ledger import EvidenceLedger
from aion.gap_driven_research import FollowupProposal, InvocationOutcome
from aion.plan_executor import (
    NumericalResultOutput,
    PlanExecutionBudget,
    PlanExecutionResources,
    PlanExecutionResult,
    ResolvedReferenceUse,
    StepExecutionResult,
    StepOutputSummary,
)
from aion.procedural_verification import (
    ProceduralVerificationReport,
    RequirementOutcome,
)
from aion.progressive_research import ResearchRequirement
from aion.research_plans import (
    ExecutableResearchPlan,
    ExecutableStep,
    MeanInputs,
    OutputReference,
    PercentageChangeInputs,
    StepResourceMeasurements,
)
from aion.research_run import ResearchRunConfig
from aion.retrieval.documents import ContentSection, InspectedSource, SourceReference
from aion.retrieval.workspace import SourceWorkspace
from aion.schemas import QuestionAnalysis, ResearchPlan, ResearchStep
from aion.sessions import ResearchSession
from aion.synthesis import SynthesisRunResult
from aion.tools import calculate_mean, calculate_percentage_change

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "Calculate the mean of 70%, 80% and 90%, then calculate the relative percentage improvement from that mean to 92%."


def _plan() -> ExecutableResearchPlan:
    high_level = ResearchPlan(
        objective="Compute the mean and then the relative percentage improvement.",
        research_questions=[QUESTION],
        steps=[
            ResearchStep(
                action="calculate",
                description="Calculate the mean.",
                expected_output="Mean percentage.",
            ),
            ResearchStep(
                action="calculate",
                description="Calculate the relative change to 92%.",
                expected_output="Signed relative percentage change.",
            ),
        ],
        evidence_requirements=[],
        limitations=["Deterministic arithmetic only."],
    )
    return ExecutableResearchPlan(
        plan_id="persistent-numerical-plan-v1",
        objective=high_level.objective,
        steps=(
            ExecutableStep(
                step_id="mean",
                action="calculate_mean",
                description="Calculate the mean of 70, 80 and 90.",
                inputs=MeanInputs(values=(70.0, 80.0, 90.0)),
                expected_output_type="numerical_result",
            ),
            ExecutableStep(
                step_id="relative_change",
                action="calculate_percentage_change",
                description="Calculate relative percentage improvement to 92.",
                inputs=PercentageChangeInputs(
                    old_value=OutputReference(
                        step_id="mean",
                        output_type="numerical_result",
                        selection="first_result",
                    ),
                    new_value=92.0,
                ),
                dependencies=("mean",),
                expected_output_type="numerical_result",
            ),
        ),
        high_level_plan=high_level,
    )


def _workspace_and_ledger(run_id: str) -> tuple[SourceWorkspace, EvidenceLedger]:
    workspace = SourceWorkspace(run_id=run_id)
    ledger = EvidenceLedger(run_id=run_id)
    for index in (1, 2):
        ref = SourceReference(
            provider="fixture",
            provider_source_id=f"fixture-{index}",
            title=f"Synthetic fixture source {index}",
            canonical_url=f"https://fixture.invalid/{index}",
            source_type="synthetic_fixture",
            peer_review_status="unknown",
        )
        key = workspace.seed(
            ref, "synthetic educational fixture; not retrieved research"
        )
        section = ContentSection(
            section_id="fixture-section",
            section_type="article_section",
            heading="Synthetic content",
            text=f"Synthetic fixture passage {index}; not a scientific finding.",
            source_location_url=ref.canonical_url,
        )
        inspected = InspectedSource(
            source=ref,
            retrieval_method="manual_entry",
            content_availability="partial_document_content",
            sections=(section,),
            document_content_complete=False,
            limitations=("Synthetic fixture content; not a genuine source.",),
        )
        workspace.replace_inspection(workspace.resolve(key), inspected)
        record = make_evidence_record(
            inspected, section, 0, len(section.text), limitations=inspected.limitations
        )
        ledger.register_evidence(record, source=inspected, section=section)
        claim = ResearchClaim(
            claim_id=f"fixture-claim-{index}",
            statement=f"Fixture claim {index} for structural preservation only.",
            proposed_by="deterministic_fixture",
        )
        ledger.register_claim(claim)
        ledger.register_relationship(
            EvidenceLink(
                claim_id=claim.claim_id,
                evidence_id=record.evidence_id,
                relationship="contextualises",
                rationale="Fixture link only.",
            )
        )
    return workspace, ledger


def build_session(
    *, completed: bool = False, session_id: str | None = None
) -> ResearchSession:
    now = datetime.now(UTC)
    session_id = session_id or uuid4().hex
    plan = _plan()
    workspace, ledger = _workspace_and_ledger(session_id)
    mean = calculate_mean.invoke({"values": [70.0, 80.0, 90.0]})
    change = calculate_percentage_change.invoke({"old_value": mean, "new_value": 92.0})
    mean_record = StepExecutionResult(
        step_id="mean",
        action="calculate_mean",
        status="completed",
        output_type="numerical_result",
        output_count=1,
        run_id=session_id,
        resources=StepResourceMeasurements(
            model_invocations=0, tool_requests=0, http_requests=0
        ),
    )
    change_record = StepExecutionResult(
        step_id="relative_change",
        action="calculate_percentage_change",
        status="completed",
        output_type="numerical_result",
        output_count=1,
        run_id=session_id,
        resources=StepResourceMeasurements(
            model_invocations=0, tool_requests=0, http_requests=0
        ),
    )
    resolved_mean = ResolvedReferenceUse(
        producer_step_id="mean",
        output_type="numerical_result",
        requested_selection="first_result",
        resolved_input_value=mean,
    )
    plan_result = PlanExecutionResult(
        run_id=session_id,
        plan_id=plan.plan_id,
        status="completed",
        step_results=(mean_record, change_record),
        output_summaries=(
            StepOutputSummary(
                step_id="mean",
                output_type="numerical_result",
                output_count=1,
                numerical_value=mean,
            ),
            StepOutputSummary(
                step_id="relative_change",
                output_type="numerical_result",
                output_count=1,
                numerical_value=change,
            ),
        ),
        dispatch_order=("mean", "relative_change"),
        resolved_reference_uses=(resolved_mean,),
        budget=PlanExecutionBudget(max_attempted_actions=2),
        resources=PlanExecutionResources(
            handler_dispatches=2,
            completed_actions=2,
            failed_actions=0,
            model_invocations=0,
            tool_requests=0,
            http_requests=0,
            input_tokens=None,
            output_tokens=None,
            action_elapsed_ms=0.0,
        ),
        limitations=(
            "Fixture execution records preserve deterministic local tool results.",
        ),
    )
    req_done = ResearchRequirement(
        requirement_id="numerical-results",
        operation="calculate_mean_and_change",
        origin="explicit",
        supported=True,
        satisfied=True,
    )
    req_open = ResearchRequirement(
        requirement_id="evidence-review",
        operation="review_external_evidence",
        origin="explicit",
        supported=True,
        satisfied=False,
        limitation="Evidence review remains uncompleted in this partial fixture.",
    )
    success = InvocationOutcome(
        status="success",
        proposal=FollowupProposal(
            action="no_useful_action",
            arguments={
                "rationale": "Fixture completed.",
                "limitations": ["Synthetic invocation fixture."],
            },
        ),
        model_invocations=1,
        input_tokens=120,
        output_tokens=20,
        latency_ms=25.0,
        timeout_seconds=10.0,
        server_generation_status="not_applicable",
    )
    timeout = InvocationOutcome(
        status="timeout",
        error_type="TimeoutError",
        error_message="fixture caller deadline expired",
        model_invocations=1,
        input_tokens=None,
        output_tokens=None,
        latency_ms=100.0,
        timeout_seconds=1.0,
        client_wait_expired=True,
        server_generation_status="unknown",
    )
    report = SynthesisRunResult(
        status="deterministic_no_evidence",
        actual_model_invocations=0,
        input_tokens=None,
        output_tokens=None,
        total_tokens=None,
        elapsed_ms=0.0,
        structured_output_status="not_attempted",
        structural_validation_status="not_attempted",
    )
    verification = ProceduralVerificationReport(
        original_question=QUESTION,
        requirement_inventory_status="incomplete",
        requirement_inventory_provenance="deterministic fixture",
        requirements=(
            RequirementOutcome(
                requirement_id="numerical-results",
                description="Calculate both values.",
                requirement_type="numerical",
                origin="explicit",
                status="satisfied",
                matching_execution_records=("mean", "relative_change"),
                justification="Both deterministic operation records are present.",
            ),
            RequirementOutcome(
                requirement_id="evidence-review",
                description="Review external evidence.",
                requirement_type="evidence",
                origin="explicit",
                status="not_executed",
                justification="The fixture performs no external retrieval.",
            ),
        ),
        unresolved_requirements=("evidence-review",),
        unsupported_requirements=(),
        incorrect_execution_findings=(),
        limitations=(
            "This structural fixture does not establish scientific validity.",
        ),
    )
    return ResearchSession(
        session_id=session_id,
        original_question=QUESTION,
        created_at=now,
        updated_at=now,
        status="completed" if completed else "in_progress",
        configuration=ResearchRunConfig(
            run_id=session_id, verification_mode="deterministic"
        ),
        question_analysis=QuestionAnalysis(
            topic="deterministic numerical investigation",
            intent="calculation",
            complexity="low",
            requires_external_evidence=False,
            rationale="The fixture asks for two arithmetic operations.",
        ),
        requirements=(req_done, req_open),
        research_plan=plan.high_level_plan,
        executable_plan=plan,
        source_workspace=workspace.snapshot(),
        evidence_ledger=ledger.snapshot(),
        numerical_results={
            "mean": NumericalResultOutput(output_type="numerical_result", value=mean),
            "relative_change": NumericalResultOutput(
                output_type="numerical_result", value=change
            ),
        },
        step_execution_records=(mean_record, change_record),
        plan_execution=plan_result,
        resolved_dependencies=(resolved_mean,),
        invocation_outcomes=(success, timeout),
        remaining_work=() if completed else (req_open,),
        progress={
            "completed_rounds": 1,
            "completed_requirements": ["numerical-results"],
            "fixture": True,
        },
        termination_reason="fixture complete"
        if completed
        else "external evidence review remains",
        synthesis=report,
        procedural_verification=verification,
        rendered_result="Synthetic deterministic session rendering; not a scientific conclusion."
        if completed
        else None,
        limitations=(
            "Fixture evidence is synthetic and supports no scientific claim.",
        ),
    )


class PersistState(TypedDict):
    session_json: str


def _graph(saver):
    builder = StateGraph(PersistState)
    builder.add_node(
        "persist_session", lambda state: {"session_json": state["session_json"]}
    )
    builder.add_edge(START, "persist_session")
    builder.add_edge("persist_session", END)
    return builder.compile(checkpointer=saver)


def _worker(role: str, database: str, thread_id: str) -> dict:
    import sqlite3

    connection = sqlite3.connect(database, check_same_thread=False)
    try:
        saver = SqliteSaver(connection)
        graph = _graph(saver)
        config = {"configurable": {"thread_id": thread_id}}
        if role == "write":
            session = build_session(session_id=thread_id.removeprefix("thread-"))
            graph.invoke({"session_json": session.to_json()}, config)
        snapshot = graph.get_state(config)
        session = ResearchSession.from_json(snapshot.values["session_json"])
        workspace = SourceWorkspace.from_snapshot(session.source_workspace)
        ledger = EvidenceLedger.from_snapshot(session.evidence_ledger, workspace)
        evidence_ok = all(record.verify_text() for record in ledger.list_evidence())
        return {
            "checkpoint_id": snapshot.config["configurable"]["checkpoint_id"],
            "session_id": session.session_id,
            "question": session.original_question,
            "mean": session.numerical_results["mean"].value,
            "relative_change": session.numerical_results["relative_change"].value,
            "evidence_ids": [item.evidence_id for item in ledger.list_evidence()],
            "source_ids": sorted(workspace.entries),
            "step_record_types": [
                type(item).__name__ for item in session.step_execution_records
            ],
            "unknown_usage": session.invocation_outcomes[1].input_tokens is None,
            "evidence_integrity": evidence_ok,
            "status": session.status,
            "remaining_work": [item.requirement_id for item in session.remaining_work],
            "pending": list(snapshot.next),
        }
    finally:
        connection.close()


def run_example() -> dict:
    partial = build_session()
    completed = build_session(completed=True)
    restored = ResearchSession.from_json(partial.to_json())
    restored_workspace = SourceWorkspace.from_snapshot(restored.source_workspace)
    restored_ledger = EvidenceLedger.from_snapshot(
        restored.evidence_ledger, restored_workspace
    )
    with tempfile.TemporaryDirectory(prefix="aion-83a-") as directory:
        database = str(Path(directory) / "session.sqlite")
        thread_id = f"thread-{partial.session_id}"
        args = [sys.executable, str(Path(__file__).resolve()), "--worker"]
        worker_a = subprocess.run(
            [*args, "write", database, thread_id],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        worker_b = subprocess.run(
            [*args, "read", database, thread_id],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        a, b = json.loads(worker_a.stdout), json.loads(worker_b.stdout)
        result = {
            "partial": {
                "status": restored.status,
                "operations": {
                    key: item.value for key, item in restored.numerical_results.items()
                },
                "sources": len(restored_workspace.entries),
                "evidence": len(restored_ledger.list_evidence()),
                "remaining_work": [
                    item.requirement_id for item in restored.remaining_work
                ],
                "unknown_timeout_tokens": restored.invocation_outcomes[1].input_tokens,
            },
            "completed": {
                "status": completed.status,
                "rendered_result": completed.rendered_result,
                "synthesis_status": completed.synthesis.status,
            },
            "sqlite": {
                "checkpoint_identity_preserved": a["checkpoint_id"]
                == b["checkpoint_id"],
                "worker_a": a,
                "worker_b": b,
            },
        }
    result["sqlite"]["subprocess_artifacts_removed"] = not Path(directory).exists()
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        print(json.dumps(_worker(*sys.argv[2:]), sort_keys=True))
    else:
        run_example()
