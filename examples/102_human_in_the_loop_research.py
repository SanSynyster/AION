"""Exercise structured intervention in AION's persistent research graph."""

from __future__ import annotations

import importlib
import json
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from aion.plan_executor import PlanExecutionBudget
from aion.production_research import ProductionResearchRuntime
from aion.research_plans import AccuracyInputs, ExecutableResearchPlan, ExecutableStep
from aion.research_run import ResearchDependencies, ResearchRunConfig
from aion.research_session_graph import (
    build_persistent_research_graph,
    resume_research_intervention,
)
from aion.sessions import InteractionPolicy, ResearchSession

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
fixture100 = importlib.import_module("100_persistent_research_graph")
fixture101 = importlib.import_module("101_resumable_research_investigation")
QUESTION = "Calculate the accuracy of a classifier that made 80 correct predictions."


def accuracy_dependencies() -> ResearchDependencies:
    base = fixture100.make_dependencies("numerical")

    def factory(*, question, run_id, model, **_):
        supplied = {}
        marker = "User-provided clarifications: "
        if marker in question:
            supplied = json.loads(question.split(marker, 1)[1])
        total = supplied.get("total_predictions")
        if total is None:
            raise ValueError("total_predictions is required; no value is inferred")
        production = ProductionResearchRuntime(run_id=run_id)
        plan = ExecutableResearchPlan(
            plan_id=f"{run_id}-accuracy-v1",
            objective=QUESTION,
            steps=(
                ExecutableStep(
                    step_id="accuracy",
                    action="calculate_accuracy",
                    description="Calculate accuracy from user-supplied counts.",
                    inputs=AccuracyInputs(
                        correct_predictions=80, total_predictions=total
                    ),
                    expected_output_type="numerical_result",
                ),
            ),
        )

        class PlanRuntime:
            def __init__(self):
                self.production = production
                self.plan = plan
                self.question_analysis = None
                self.requirements = ()

            def invoke(self):
                return production.execute(
                    plan, budget=PlanExecutionBudget(max_attempted_actions=1)
                )

            def close(self):
                return None

        return PlanRuntime()

    return ResearchDependencies(
        model=base.model,
        investigation_factory=factory,
        classify_route=lambda _: "research",
        direct_answer=base.direct_answer,
        model_execution_kind="simulated",
        synthesis_execution_kind="simulated",
        verification_execution_kind="simulated",
    )


def make_session(session_id: str, *, hard_limit: int = 3) -> ResearchSession:
    return ResearchSession(
        session_id=session_id,
        original_question=QUESTION,
        configuration=ResearchRunConfig(
            run_id=session_id,
            response_path="research",
            model_call_budget=8,
            reserved_synthesis_calls=1,
            overall_timeout_seconds=60,
            synthesis_timeout_seconds=5,
        ),
        interaction_policy=InteractionPolicy(
            profile="approval_based",
            resource_approval_thresholds={"action_dispatches": 0},
        ),
        progress={
            "required_inputs": {
                "total_predictions": {"type": "integer", "minimum": 80}
            },
            "known_inputs": {"correct_predictions": 80},
            "investigation_proposal": {
                "strategy": "execute the supported accuracy calculation"
            },
            "proposed_operation_id": f"{session_id}:accuracy",
            "proposed_resource_estimate": {"action_dispatches": 1},
            "hard_resource_limits": {"action_dispatches": hard_limit},
            "resource_consumption": {"action_dispatches": 0},
        },
    )


def _pending(graph, config):
    snapshot = graph.get_state(config)
    session = ResearchSession.from_json(snapshot.values["session_json"])
    if session.pending_intervention is None:
        raise AssertionError("expected a persisted human intervention")
    return session


def _response(session: ResearchSession) -> dict:
    request = session.pending_intervention
    if request is None:
        raise AssertionError("no pending request")
    if request.intervention_type == "clarification":
        response = {
            "decision": "provide",
            "request_id": request.request_id,
            "values": {"total_predictions": 100},
        }
    else:
        response = {"decision": "approve", "request_id": request.request_id}
    return response


def _worker(role: str, database: str, thread_id: str) -> dict:
    connection = sqlite3.connect(database, check_same_thread=False)
    try:
        saver = SqliteSaver(connection)
        graph = build_persistent_research_graph(
            accuracy_dependencies(), checkpointer=saver
        )
        config = {"configurable": {"thread_id": thread_id}}
        if role == "write":
            graph.invoke({"session_json": make_session(thread_id).to_json()}, config)
            session = _pending(graph, config)
            return {
                "session_id": session.session_id,
                "request_id": session.pending_intervention.request_id,
                "type": session.pending_intervention.intervention_type,
                "checkpoint_id": graph.get_state(config).config["configurable"][
                    "checkpoint_id"
                ],
                "clarification_dispatches": 0,
            }
        snapshot = graph.get_state(config)
        before = ResearchSession.from_json(snapshot.values["session_json"])
        checkpoint_before = snapshot.config["configurable"]["checkpoint_id"]
        if role == "continue":
            session = before
            observed_types = []
            while session.pending_intervention is not None:
                observed_types.append(session.pending_intervention.intervention_type)
                session = resume_research_intervention(
                    graph,
                    config=config,
                    request_id=session.pending_intervention.request_id,
                    response=_response(session),
                )
                if session.pending_intervention is None and session.status not in {
                    "blocked",
                    "stopped",
                    "finalised",
                }:
                    # The graph has committed its next node; pending requests are
                    # always read from the checkpoint rather than passed in.
                    session = ResearchSession.from_json(
                        graph.get_state(config).values["session_json"]
                    )
            return {
                "session_id": session.session_id,
                "original_question": session.original_question,
                "clarifications": session.clarifications,
                "clarification_provenance": session.progress.get(
                    "clarification_provenance"
                ),
                "decision_types": [
                    row.request.intervention_type
                    for row in session.intervention_history
                ],
                "decision_ids": [
                    row.request.request_id for row in session.intervention_history
                ],
                "decision_outcomes": [
                    row.outcome for row in session.intervention_history
                ],
                "numerical_results": {
                    key: value.value for key, value in session.numerical_results.items()
                },
                "dispatches": len(session.plan_execution.step_results)
                if session.plan_execution
                else 0,
                "status": session.status,
                "termination_reason": session.termination_reason,
                "checkpoint_before": checkpoint_before,
                "checkpoint_id": graph.get_state(config).config["configurable"][
                    "checkpoint_id"
                ],
                "observed_types": observed_types,
            }
        session = before
        return {
            "session_id": session.session_id,
            "request_id": session.pending_intervention.request_id
            if session.pending_intervention
            else None,
            "status": session.status,
            "pending": session.pending_intervention is not None,
            "checkpoint_id": snapshot.config["configurable"]["checkpoint_id"],
            "dispatches": 0,
        }
    finally:
        connection.close()


def durable_scenario() -> dict:
    with tempfile.TemporaryDirectory(prefix="aion-83d-") as directory:
        database = str(Path(directory) / "research.sqlite")
        command = [sys.executable, str(Path(__file__).resolve()), "--worker"]
        a = subprocess.run(
            [*command, "write", database, "83d-durable-accuracy"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        b = subprocess.run(
            [*command, "continue", database, "83d-durable-accuracy"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if b.returncode:
            raise RuntimeError(f"continuation worker failed: {b.stderr}")
        c = subprocess.run(
            [*command, "inspect", database, "83d-durable-accuracy"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        worker_a, worker_b, worker_c = (json.loads(item.stdout) for item in (a, b, c))
        directory_path = Path(directory)
    return {
        "worker_a": worker_a,
        "worker_b": worker_b,
        "worker_c": worker_c,
        "temporary_artifacts_removed": not directory_path.exists(),
    }


def profile_scenario(profile: str) -> ResearchSession:
    question = fixture100.EVIDENCE_QUESTION
    session = fixture100._session(question, f"83d-profile-{profile}", "research")
    session = session.model_copy(
        update={
            "interaction_policy": InteractionPolicy(
                profile=profile,
                review_initial_proposal=(profile == "guided"),
            ),
            "progress": {
                "investigation_proposal": {
                    "strategy": "acquire and inspect the supplied synthetic source"
                }
            },
        }
    )
    dependencies = fixture100.make_dependencies("evidence")
    graph = build_persistent_research_graph(dependencies)
    config = {"configurable": {"thread_id": session.session_id}}
    graph.invoke({"session_json": session.to_json()}, config)
    while True:
        snapshot = graph.get_state(config)
        current = ResearchSession.from_json(snapshot.values["session_json"])
        if current.pending_intervention is not None:
            graph.invoke(
                Command(
                    resume={
                        "decision": "approve",
                        "request_id": current.pending_intervention.request_id,
                    }
                ),
                config,
            )
        elif any(getattr(task, "interrupts", ()) for task in snapshot.tasks):
            graph.invoke(Command(resume={"decision": "continue"}), config)
        else:
            return current


def rejected_proposal_scenario() -> ResearchSession:
    session = fixture100._session(
        fixture100.EVIDENCE_QUESTION, "83d-proposal-rejected", "research"
    ).model_copy(
        update={
            "interaction_policy": InteractionPolicy(profile="approval_based"),
            "progress": {"investigation_proposal": {"strategy": "fixture plan"}},
        }
    )
    graph = build_persistent_research_graph(fixture100.make_dependencies("evidence"))
    config = {"configurable": {"thread_id": session.session_id}}
    graph.invoke({"session_json": session.to_json()}, config)
    pending = _pending(graph, config)
    return resume_research_intervention(
        graph,
        config=config,
        request_id=pending.pending_intervention.request_id,
        response={
            "decision": "reject",
            "request_id": pending.pending_intervention.request_id,
        },
    )


def rejected_resource_scenario() -> ResearchSession:
    session = make_session("83d-resource-rejected")
    graph = build_persistent_research_graph(accuracy_dependencies())
    config = {"configurable": {"thread_id": session.session_id}}
    graph.invoke({"session_json": session.to_json()}, config)
    current = ResearchSession.from_json(graph.get_state(config).values["session_json"])
    while current.pending_intervention is not None:
        request = current.pending_intervention
        response = (
            {
                "decision": "provide",
                "request_id": request.request_id,
                "values": {"total_predictions": 100},
            }
            if request.intervention_type == "clarification"
            else {
                "decision": "reject"
                if request.intervention_type == "resource_approval"
                else "approve",
                "request_id": request.request_id,
            }
        )
        current = resume_research_intervention(
            graph,
            config=config,
            request_id=request.request_id,
            response=response,
        )
        current = ResearchSession.from_json(
            graph.get_state(config).values["session_json"]
        )
    return current


def partial_investigation_rejection() -> ResearchSession:
    session = fixture101.make_session("83d-partial-intervention").model_copy(
        update={
            "interaction_policy": InteractionPolicy(
                profile="autonomous",
                resource_approval_thresholds={"action_dispatches": 0},
            ),
            "progress": {
                "require_intervention_before_next_unit": True,
                "proposed_operation_id": "83d-partial-intervention:next-unit",
                "proposed_resource_estimate": {"action_dispatches": 1},
                "hard_resource_limits": {"action_dispatches": 5},
                "resource_consumption": {"action_dispatches": 1},
            },
        }
    )
    graph = build_persistent_research_graph(fixture101.make_dependencies())
    config = {"configurable": {"thread_id": session.session_id}}
    graph.invoke({"session_json": session.to_json()}, config)
    partial = _pending(graph, config)
    committed_sources = (
        len(partial.source_workspace.entries) if partial.source_workspace else 0
    )
    request = partial.pending_intervention
    if request.intervention_type != "resource_approval":
        raise AssertionError("expected resource approval after a committed unit")
    stopped = resume_research_intervention(
        graph,
        config=config,
        request_id=request.request_id,
        response={"decision": "reject", "request_id": request.request_id},
    )
    if len(stopped.source_workspace.entries) != committed_sources:
        raise AssertionError("rejection discarded previously committed sources")
    return stopped


def run_example() -> dict:
    direct_session = ResearchSession(
        session_id="83d-autonomous-direct",
        original_question="What is overfitting in machine learning?",
        configuration=ResearchRunConfig(
            run_id="83d-autonomous-direct", response_path="direct_conceptual"
        ),
    )
    direct, _ = fixture100.invoke_persistent_research(
        direct_session, fixture100.make_dependencies("direct")
    )

    # Invalid/stale decisions are rejected before the graph advances.
    mismatch_session = make_session("83d-mismatch")
    mismatch_graph = build_persistent_research_graph(accuracy_dependencies())
    mismatch_config = {"configurable": {"thread_id": mismatch_session.session_id}}
    mismatch_graph.invoke({"session_json": mismatch_session.to_json()}, mismatch_config)
    pending = _pending(mismatch_graph, mismatch_config)
    stale_rejected = False
    try:
        resume_research_intervention(
            mismatch_graph,
            config=mismatch_config,
            request_id="stale-request",
            response={"decision": "approve", "request_id": "stale-request"},
        )
    except ValueError:
        stale_rejected = True
    invalid_clarification_rejected = False
    try:
        resume_research_intervention(
            mismatch_graph,
            config=mismatch_config,
            request_id=pending.pending_intervention.request_id,
            response={
                "decision": "provide",
                "request_id": pending.pending_intervention.request_id,
                "values": {"total_predictions": 70},
            },
        )
    except ValueError:
        invalid_clarification_rejected = True

    unavailable_session = make_session("83d-unavailable")
    unavailable_graph = build_persistent_research_graph(accuracy_dependencies())
    unavailable_config = {"configurable": {"thread_id": unavailable_session.session_id}}
    unavailable_graph.invoke(
        {"session_json": unavailable_session.to_json()}, unavailable_config
    )
    unavailable_pending = _pending(unavailable_graph, unavailable_config)
    unavailable = resume_research_intervention(
        unavailable_graph,
        config=unavailable_config,
        request_id=unavailable_pending.pending_intervention.request_id,
        response={
            "decision": "unavailable",
            "request_id": unavailable_pending.pending_intervention.request_id,
        },
    )

    hard_session = make_session("83d-hard-block", hard_limit=0)
    hard_graph = build_persistent_research_graph(accuracy_dependencies())
    hard_config = {"configurable": {"thread_id": hard_session.session_id}}
    hard_graph.invoke({"session_json": hard_session.to_json()}, hard_config)
    hard = _pending(hard_graph, hard_config)
    # Approve prior gates; the hard resource limit blocks before dispatch.
    while hard.pending_intervention is not None:
        hard = resume_research_intervention(
            hard_graph,
            config=hard_config,
            request_id=hard.pending_intervention.request_id,
            response=_response(hard),
        )
        hard = ResearchSession.from_json(
            hard_graph.get_state(hard_config).values["session_json"]
        )

    durable = durable_scenario()
    profiles = {
        profile: profile_scenario(profile)
        for profile in ("autonomous", "guided", "approval_based")
    }
    rejected_proposal = rejected_proposal_scenario()
    rejected_resource = rejected_resource_scenario()
    partial_rejection = partial_investigation_rejection()
    return {
        "direct": {
            "route": direct.route,
            "status": direct.status,
            "interventions": len(direct.intervention_history),
            "answer": direct.direct_response,
        },
        "durable": durable,
        "invalid_decisions": {
            "stale_request_rejected": stale_rejected,
            "denominator_below_correct_rejected": invalid_clarification_rejected,
            "pending_request_preserved": mismatch_graph.get_state(
                mismatch_config
            ).values["session_json"]
            and ResearchSession.from_json(
                mismatch_graph.get_state(mismatch_config).values["session_json"]
            ).pending_intervention.request_id
            == pending.pending_intervention.request_id,
        },
        "unavailable": {
            "status": unavailable.status,
            "termination_reason": unavailable.termination_reason,
            "results": len(unavailable.numerical_results),
        },
        "hard_limit": {
            "status": hard.status,
            "termination_reason": hard.termination_reason,
            "pending_intervention": hard.pending_intervention is not None,
            "dispatches": 0,
        },
        "proposal_rejection": {
            "status": rejected_proposal.status,
            "termination_reason": rejected_proposal.termination_reason,
            "investigation_started": rejected_proposal.investigation_result is not None,
        },
        "resource_rejection": {
            "status": rejected_resource.status,
            "termination_reason": rejected_resource.termination_reason,
            "accuracy_result_present": "accuracy"
            in rejected_resource.numerical_results,
            "clarification_preserved": rejected_resource.clarifications.get(
                "total_predictions"
            )
            == 100,
        },
        "partial_rejection": {
            "status": partial_rejection.status,
            "termination_reason": partial_rejection.termination_reason,
            "source_count": len(partial_rejection.source_workspace.entries)
            if partial_rejection.source_workspace
            else 0,
            "continuation_preserved": partial_rejection.investigation_continuation
            is not None,
            "evidence_count": len(partial_rejection.evidence_ledger.evidence)
            if partial_rejection.evidence_ledger
            else 0,
            "completed_action_dispatches": (
                partial_rejection.investigation_result.resources.get(
                    "production_actions", 0
                )
                if partial_rejection.investigation_result
                else 0
            ),
        },
        "profiles": {
            profile: {
                "intervention_types": [
                    row.request.intervention_type
                    for row in session.intervention_history
                ],
                "dispatches": (
                    len(session.plan_execution.step_results)
                    if session.plan_execution
                    else session.investigation_result.resources.get(
                        "production_actions", 0
                    )
                    if session.investigation_result
                    else 0
                ),
                "model_invocation_attempts": (
                    session.investigation_result.resources.get("model_invocations", 0)
                    + (
                        session.synthesis.actual_model_invocations
                        if session.synthesis
                        else 0
                    )
                    if session.investigation_result
                    else 0
                ),
                "completed_operations": len(
                    session.investigation_result.execution_outcomes
                )
                if session.investigation_result
                else len(session.step_execution_records),
                "source_count": len(session.source_workspace.entries)
                if session.source_workspace
                else 0,
                "evidence_count": len(session.evidence_ledger.evidence)
                if session.evidence_ledger
                else 0,
                "termination": session.termination_reason,
            }
            for profile, session in profiles.items()
        },
        "fixture_boundary": "Interpretation metadata, resource estimates, model responses, and all non-direct research dependencies are deterministic fixtures; the accuracy operation uses AION's existing numerical executor.",
    }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        print(json.dumps(_worker(*sys.argv[2:]), sort_keys=True))
    else:
        print(json.dumps(run_example(), indent=2, sort_keys=True))
