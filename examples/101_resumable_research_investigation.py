"""Demonstrate durable continuation at AION investigation-unit boundaries."""

from __future__ import annotations

import importlib
import json
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from aion.evidence_ledger import EvidenceLedger
from aion.gap_driven_research import (
    ApplicationResearchState,
    ReadObservation,
    SearchObservation,
    SectionObservation,
    SourceObservation,
)
from aion.iterative_investigation import (
    InvestigationBudgets,
    IterativeInvestigationRuntime,
)
from aion.production_research import ProductionResearchRuntime
from aion.progressive_research import (
    ProgressiveDecision,
    ProgressiveResearchRuntime,
    QuestionAnalysis,
)
from aion.research_assessment import (
    ResearchAssessment,
    ResearchObjective,
    ValidatedObjectiveCoverage,
)
from aion.research_run import ResearchDependencies, ResearchRunConfig, run_research
from aion.research_session_graph import (
    build_persistent_research_graph,
    continue_persistent_research_unit,
    invoke_persistent_research,
    start_persistent_research_unit,
)
from aion.retrieval.workspace import SourceWorkspace
from aion.sessions import ResearchSession
from aion.synthesis import ModelFinding, SynthesisProposal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
fixtures = importlib.import_module("100_persistent_research_graph")
QUESTION = "Describe the method reported by the synthetic fixture source."


class ResumableFixtureModel:
    """Deterministic follow-up and synthesis response fixture."""

    model = "resumable-fixture"

    def __init__(self):
        self.followup_calls = 0
        self.synthesis_calls = 0

    def bind_tools(self, tools):
        names = {tool.name for tool in tools}

        def select(messages):
            self.followup_calls += 1
            rows = (
                messages.to_messages() if hasattr(messages, "to_messages") else messages
            )
            text = rows[-1].content
            context = json.loads(text.split("Research decision context:\n", 1)[1])
            objectives = [item["objective_id"] for item in context["objectives"]]
            gaps = [item["gap_id"] for item in context["gaps"]]
            shared = {
                "objective_ids": objectives[:1],
                "gap_ids": gaps[:1],
                "rationale": "Use the next existing AION research capability.",
                "expected_information_contribution": "Inspect and register the fixture passage.",
                "limitations": ["Source text is synthetic fixture content."],
            }
            if "inspect_source" in names:
                action = "inspect_source"
                arguments = {
                    **shared,
                    "source_alias": context["available_sources"][0]["source_alias"],
                }
            elif "read_source_sections" in names:
                source = context["available_sources"][0]
                unread = next(
                    section for section in source["sections"] if not section["read"]
                )
                action = "read_source_sections"
                arguments = {
                    **shared,
                    "source_alias": source["source_alias"],
                    "section_alias": unread["section_alias"],
                    "start_offset": 0,
                    "max_characters": 800,
                }
            elif "search_scholarly_literature" in names:
                action = "search_scholarly_literature"
                arguments = {**shared, "query": "synthetic fixture method"}
            else:
                action = "no_useful_action"
                arguments = {
                    "rationale": "No additional fixture action is needed.",
                    "limitations": ["Fixture evidence is not scientific evidence."],
                }
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": action,
                        "args": arguments,
                        "id": f"fixture-followup-{self.followup_calls}",
                        "type": "tool_call",
                    }
                ],
                usage_metadata={
                    "input_tokens": 24,
                    "output_tokens": 8,
                    "total_tokens": 32,
                },
            )

        return RunnableLambda(select)

    def with_structured_output(self, _schema, **_kwargs):
        def synthesize(_messages):
            self.synthesis_calls += 1
            return {
                "parsed": SynthesisProposal(
                    findings=(
                        ModelFinding(
                            text="The synthetic fixture reports a comparison of two configured conditions.",
                            kind="evidence",
                            evidence_aliases=("E1",),
                        ),
                    )
                ),
                "raw": AIMessage(
                    content="",
                    usage_metadata={
                        "input_tokens": 30,
                        "output_tokens": 12,
                        "total_tokens": 42,
                    },
                ),
            }

        return RunnableLambda(synthesize)


def make_dependencies() -> ResearchDependencies:
    model = ResumableFixtureModel()

    def factory(*, question, run_id, budgets, overall_deadline, **_):
        production = ProductionResearchRuntime(
            run_id=run_id,
            scholarly_provider=fixtures.FixtureSearchProvider(),
            openalex_inspector=fixtures.FixtureInspector(),
            claim_model=model,
        )
        objective = ResearchObjective(
            objective_id="O1",
            description="Describe the method stated in the source passage.",
            requested_dimensions=("reported method",),
            procedural_requirements=("search", "inspect_source", "read_section"),
            provenance="explicit_user",
        )
        analysis = QuestionAnalysis(
            topic="synthetic fixture method",
            intent="investigation",
            complexity="low",
            requires_external_evidence=True,
            rationale="Deterministic interpretation fixture.",
        )

        def initial_decision(inputs):
            state = json.loads(inputs["state"])
            actions = state.get("available_actions", ())
            action = (
                "search_scholarly_literature"
                if "search_scholarly_literature" in actions
                else "complete"
            )
            return {
                "parsed": ProgressiveDecision(
                    action=action,
                    query="synthetic fixture method"
                    if action.startswith("search")
                    else None,
                )
            }

        progressive = ProgressiveResearchRuntime(
            run_id=run_id,
            production_runtime=production,
            model=model,
            classification_chain=RunnableLambda(lambda _: {"parsed": analysis}),
            decision_chain=RunnableLambda(initial_decision),
            direct_chain=RunnableLambda(lambda _: AIMessage(content="unused")),
            model_execution_kind="simulated",
            max_model_invocations=8,
            max_action_dispatches=1,
            invocation_timeout_seconds=budgets.invocation_timeout_seconds,
            overall_deadline=overall_deadline,
        )

        def observe(initial, shared, actions):
            entries = sorted(
                shared.workspace.entries.values(), key=lambda item: item.key
            )
            evidence = shared.ledger.list_evidence()
            read_ids = {
                (item.passage.source_id, item.passage.section_id) for item in evidence
            }
            sources = []
            for index, entry in enumerate(entries, 1):
                sections = tuple(
                    SectionObservation(
                        section_alias=f"A{section_index}",
                        section_id=section.section_id,
                        content_type=section.section_type,
                        character_count=len(section.text),
                        read=(entry.key, section.section_id) in read_ids,
                        potentially_relevant=True,
                    )
                    for section_index, section in enumerate(entry.inspected.sections, 1)
                )
                sources.append(
                    SourceObservation(
                        source_alias=f"S{index}",
                        source_id=entry.key,
                        provider=entry.reference.provider,
                        title=entry.reference.title,
                        objective_id="O1",
                        inspected=entry.provider_inspected,
                        sections=sections,
                        inspection_required=True,
                    )
                )
            searches = (
                (
                    SearchObservation(
                        provider="openalex",
                        query="synthetic fixture method",
                        result_count=len(entries),
                        succeeded=bool(entries),
                        objective_id="O1",
                    ),
                )
                if entries
                else ()
            )
            return ApplicationResearchState(
                research_question=question,
                objectives=(objective,),
                searches=searches,
                sources=tuple(sources),
                registered_evidence_count=len(evidence),
                evidence_required=True,
                evidence_required_objective_ids=("O1",),
                read_history=tuple(
                    ReadObservation(
                        source_id=item.passage.source_id,
                        section_id=item.passage.section_id,
                        succeeded=True,
                    )
                    for item in evidence
                ),
                action_history=tuple(item["action"] for item in actions),
                known_limitations=("All source content is synthetic fixture data.",),
            )

        def assess(app, shared):
            evidence = shared.ledger.list_evidence()
            status = "provisionally_covered" if evidence else "partially_covered"
            return ResearchAssessment(
                research_question=question,
                objectives=(objective,),
                objective_assessments=(
                    ValidatedObjectiveCoverage(
                        objective_id="O1",
                        status=status,
                        evidence_aliases=("E1",) if evidence else (),
                        rationale="Fixture assessment records passage availability only.",
                    ),
                ),
                research_gaps=(),
                overall_limitations=(
                    "Synthetic fixture; no scientific claim is established.",
                ),
                evidence_aliases={
                    item.evidence_id: f"E{index}"
                    for index, item in enumerate(evidence, 1)
                },
                included_evidence_ids=tuple(item.evidence_id for item in evidence),
                omitted_evidence_ids=(),
                context_id=f"fixture-round-{len(evidence)}",
                model_invocations=0,
                input_tokens=0,
                output_tokens=0,
                latency_ms=0,
            )

        return IterativeInvestigationRuntime.from_progressive_runtime(
            progressive=progressive,
            question=question,
            run_id=run_id,
            production=production,
            objectives=(objective,),
            model=model,
            model_execution_kind="simulated",
            production_execution_kind="actual",
            budgets=budgets,
            observe=observe,
            assess=assess,
        )

    return ResearchDependencies(
        model=model,
        investigation_factory=factory,
        classify_route=lambda _: "research",
        model_execution_kind="simulated",
        synthesis_execution_kind="simulated",
        verification_execution_kind="simulated",
    )


def make_session(run_id: str) -> ResearchSession:
    return ResearchSession(
        session_id=run_id,
        original_question=QUESTION,
        configuration=ResearchRunConfig(
            run_id=run_id,
            verification_mode="deterministic",
            model_call_budget=12,
            reserved_synthesis_calls=1,
            investigation_budgets=InvestigationBudgets(
                followup_rounds=3,
                model_invocations=8,
                production_actions=5,
                document_attempts=2,
                claim_invocations=0,
                invocation_timeout_seconds=3,
                overall_timeout_seconds=30,
                no_progress_rounds=2,
            ),
            overall_timeout_seconds=30,
            synthesis_timeout_seconds=3,
            response_path="research",
        ),
    )


def _summary(session: ResearchSession) -> dict:
    initial_events = (
        session.investigation_result.initial_execution.get("events", ())
        if session.investigation_result
        and isinstance(session.investigation_result.initial_execution, dict)
        else ()
    )
    initial_actions = [
        {
            "action": row["action"],
            "status": row["status"],
            "stage": row["stage"],
        }
        for row in initial_events
        if row.get("stage") == "production_action" and row.get("action")
    ]
    continuation = session.investigation_continuation
    continuation_state = continuation.graph_state if continuation else {}
    return {
        "session_id": session.session_id,
        "status": session.status,
        "termination_reason": session.termination_reason,
        "unit": session.progress.get("investigation_unit_committed"),
        "units": len(session.investigation_result.progress_history)
        if session.investigation_result
        else 0,
        "actions": initial_actions
        + [dict(item) for item in session.investigation_result.action_history]
        if session.investigation_result
        else [],
        "model_invocations": session.investigation_result.resources["model_invocations"]
        if session.investigation_result
        else 0,
        "total_model_invocations_including_synthesis": (
            session.investigation_result.resources["model_invocations"]
            if session.investigation_result
            else 0
        )
        + (session.synthesis.actual_model_invocations if session.synthesis else 0),
        "action_dispatches": session.investigation_result.resources[
            "production_actions"
        ]
        if session.investigation_result
        else 0,
        "resource_consumption": session.investigation_result.resources
        if session.investigation_result
        else {},
        "remaining_budget": (
            {
                "model_invocations": max(
                    0,
                    continuation.budgets.model_invocations
                    - int(continuation_state.get("model_invocations", 0)),
                ),
                "production_actions": max(
                    0,
                    continuation.budgets.production_actions
                    - int(continuation_state.get("action_dispatches", 0)),
                ),
                "document_attempts": max(
                    0,
                    continuation.budgets.document_attempts
                    - int(continuation_state.get("document_attempts", 0)),
                ),
            }
            if continuation
            else None
        ),
        "provider_requests": session.source_workspace.counters.get("search_requests", 0)
        if session.source_workspace
        else 0,
        "source_ids": [item.key for item in session.source_workspace.entries]
        if session.source_workspace
        else [],
        "evidence_ids": [item.evidence_id for item in session.evidence_ledger.evidence]
        if session.evidence_ledger
        else [],
        "remaining": [item.requirement_id for item in session.remaining_work],
        "progress_history": [
            item.model_dump(mode="json")
            for item in session.investigation_result.progress_history
        ]
        if session.investigation_result
        else [],
        "synthesis": session.synthesis.status if session.synthesis else None,
        "verification": session.deterministic_verification.status
        if session.deterministic_verification
        else None,
        "rendered": session.rendered_result,
    }


def _durable_worker(role: str, database: str, thread_id: str) -> dict:
    connection = sqlite3.connect(database, check_same_thread=False)
    try:
        saver = SqliteSaver(connection)
        dependencies = make_dependencies()
        config = {"configurable": {"thread_id": thread_id}}
        if role == "write":
            session, graph = start_persistent_research_unit(
                make_session(thread_id), dependencies, checkpointer=saver, config=config
            )
        elif role == "continue":
            graph = build_persistent_research_graph(dependencies, checkpointer=saver)
            snapshot = graph.get_state(config)
            before = ResearchSession.from_json(snapshot.values["session_json"])
            checkpoint_before_resume = snapshot.config["configurable"]["checkpoint_id"]
            session, graph = continue_persistent_research_unit(
                dependencies, checkpointer=saver, config=config
            )
            while any(
                getattr(task, "interrupts", ())
                for task in graph.get_state(config).tasks
            ):
                result = graph.invoke(
                    Command(resume={"decision": "continue"}),
                    config,
                )
                session = ResearchSession.from_json(result["session_json"])
        else:
            dependencies = ResearchDependencies(
                model=ResumableFixtureModel(),
                investigation_factory=lambda **_: (_ for _ in ()).throw(
                    AssertionError("completed-session inspection executed research")
                ),
                classify_route=lambda _: "research",
                direct_answer=lambda *_: (_ for _ in ()).throw(
                    AssertionError("inspection invoked direct response")
                ),
                model_execution_kind="simulated",
            )
            graph = build_persistent_research_graph(dependencies, checkpointer=saver)
            snapshot = graph.get_state(config)
            session = ResearchSession.from_json(snapshot.values["session_json"])
            before = session
        workspace = (
            SourceWorkspace.from_snapshot(session.source_workspace)
            if session.source_workspace is not None
            else None
        )
        ledger = (
            EvidenceLedger.from_snapshot(session.evidence_ledger, workspace)
            if session.evidence_ledger is not None and workspace is not None
            else None
        )
        snapshot = graph.get_state(config)
        history = [
            {
                "checkpoint_id": item.config["configurable"]["checkpoint_id"],
                "next": list(item.next),
                "unit": (
                    ResearchSession.from_json(item.values["session_json"]).progress.get(
                        "investigation_unit_committed"
                    )
                    if item.values.get("session_json")
                    else None
                ),
            }
            for item in graph.get_state_history(config)
        ]
        return {
            **_summary(session),
            "checkpoint_id": snapshot.config["configurable"]["checkpoint_id"],
            "checkpoint_before_resume": checkpoint_before_resume
            if role == "continue"
            else None,
            "pending": bool(snapshot.next),
            "same_state_on_inspection": role != "inspect"
            or session.session_id == before.session_id,
            "evidence_integrity": ledger is None
            or all(item.verify_text() for item in ledger.list_evidence()),
            "checkpoint_history": history,
            "model_calls_local": dependencies.model.followup_calls
            if hasattr(dependencies.model, "followup_calls")
            else 0,
            "synthesis_calls_local": dependencies.model.synthesis_calls
            if hasattr(dependencies.model, "synthesis_calls")
            else 0,
        }
    finally:
        connection.close()


def run_example() -> dict:
    uninterrupted, _ = invoke_persistent_research(
        make_session("83c-uninterrupted"), make_dependencies()
    )
    nonpersistent = run_research(
        QUESTION,
        make_session("83c-nonpersistent").configuration,
        make_dependencies(),
    )
    with tempfile.TemporaryDirectory(prefix="aion-83c-") as directory:
        database = str(Path(directory) / "research.sqlite")
        thread_id = "83c-durable-research"
        command = [sys.executable, str(Path(__file__).resolve()), "--worker"]
        worker_a = subprocess.run(
            [*command, "write", database, thread_id],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        worker_b = subprocess.run(
            [*command, "continue", database, thread_id],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        worker_c = subprocess.run(
            [*command, "inspect", database, thread_id],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        a, b, c = (json.loads(item.stdout) for item in (worker_a, worker_b, worker_c))
        temporary_directory = Path(directory)
    removed = not temporary_directory.exists()
    nonpersistent_summary = {
        "route": nonpersistent.response_path,
        "termination": nonpersistent.termination_information.get("investigation"),
        "synthesis": nonpersistent.synthesis_outcome.status
        if nonpersistent.synthesis_outcome
        else None,
        "verification": nonpersistent.deterministic_finding_verification.status
        if nonpersistent.deterministic_finding_verification
        else None,
        "model_invocations": nonpersistent.resource_measurements.actual_model_calls
        + nonpersistent.resource_measurements.simulated_model_calls,
        "source_count": len(
            (nonpersistent.investigation_outcome or {})
            .get("source_workspace", {})
            .get("sources", ())
        ),
        "evidence_count": len(
            (nonpersistent.investigation_outcome or {})
            .get("evidence_ledger", {})
            .get("evidence", ())
        ),
    }
    return {
        "uninterrupted": _summary(uninterrupted),
        "durable": {
            "worker_a": a,
            "worker_b": b,
            "worker_c": c,
            "checkpoint_preserved_before_resume": a["checkpoint_id"]
            == b["checkpoint_before_resume"],
            "final_checkpoint_preserved": b["checkpoint_id"] == c["checkpoint_id"],
            "temporary_artifacts_removed": removed,
        },
        "comparison": {
            "resumed_matches_uninterrupted": all(
                _summary(uninterrupted)[key] == b[key]
                for key in (
                    "actions",
                    "action_dispatches",
                    "provider_requests",
                    "source_ids",
                    "evidence_ids",
                    "progress_history",
                    "termination_reason",
                    "synthesis",
                    "verification",
                )
            ),
            "nonpersistent_matches_persistent_outcome": all(
                nonpersistent_summary[key] == expected
                for key, expected in (
                    ("route", "research"),
                    ("termination", uninterrupted.termination_reason),
                    ("synthesis", uninterrupted.synthesis.status),
                    ("verification", uninterrupted.deterministic_verification.status),
                    ("source_count", len(uninterrupted.source_workspace.entries)),
                    ("evidence_count", len(uninterrupted.evidence_ledger.evidence)),
                )
            ),
        },
        "nonpersistent": nonpersistent_summary,
        "checkpoint_identity_preserved_before_resume": a["checkpoint_id"]
        == b["checkpoint_before_resume"],
        "fixture_boundary": "All interpretation, model decisions, model usage, providers, inspection and source content are deterministic fixtures; no live inference or retrieval occurred.",
    }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        print(json.dumps(_durable_worker(*sys.argv[2:]), sort_keys=True))
    else:
        print(json.dumps(run_example(), indent=2, sort_keys=True))
