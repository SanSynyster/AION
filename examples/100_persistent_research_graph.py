"""Exercise persistent AION research stages with deterministic dependencies."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.sqlite import SqliteSaver

from aion.gap_driven_research import ApplicationResearchState
from aion.iterative_investigation import (
    InvestigationBudgets,
    IterativeInvestigationRuntime,
)
from aion.plan_executor import PlanExecutionBudget
from aion.production_research import ProductionResearchRuntime
from aion.progressive_research import (
    ProgressiveDecision,
    ProgressiveResearchRuntime,
    QuestionAnalysis,
    ResearchRequirement,
)
from aion.research_assessment import (
    ResearchAssessment,
    ResearchObjective,
    ValidatedObjectiveCoverage,
)
from aion.research_plans import (
    ExecutableResearchPlan,
    ExecutableStep,
    MeanInputs,
    OutputReference,
    PercentageChangeInputs,
)
from aion.research_run import ResearchDependencies, ResearchRunConfig, run_research
from aion.research_session_graph import (
    build_persistent_research_graph,
    invoke_persistent_research,
)
from aion.retrieval.documents import ContentSection, InspectedSource
from aion.retrieval.schemas import SearchResponse, SearchResult
from aion.sessions import ResearchSession
from aion.synthesis import ModelFinding, SynthesisProposal

ROOT = Path(__file__).resolve().parents[1]
NUMERICAL_QUESTION = "Calculate the mean of 70%, 80% and 90%, then calculate the relative percentage improvement from that mean to 92%."
EVIDENCE_QUESTION = "How does the fixture paper describe its research method?"
DIRECT_QUESTION = "What is overfitting in machine learning?"


class FixtureSearchProvider:
    provider = "openalex"

    def search(self, request):
        return SearchResponse(
            provider="openalex",
            query=request.query,
            requested_limit=request.limit,
            results=(
                SearchResult(
                    provider="openalex",
                    source_id="fixture-work-1",
                    title="Synthetic fixture paper",
                    source_url="https://fixture.invalid/work-1",
                    excerpt="A synthetic description of the fixture method.",
                    excerpt_type="abstract",
                    source_type="synthetic fixture",
                ),
            ),
        )


class FixtureInspector:
    provider = "openalex"

    def inspect(self, source):
        return InspectedSource(
            source=source,
            retrieval_method="provider_inspection",
            content_availability="abstract_available",
            sections=(
                ContentSection(
                    section_id="abstract",
                    section_type="abstract",
                    text="Synthetic fixture paper. Its stated method compares two configured conditions.",
                    heading="Abstract",
                    source_location_url=source.canonical_url,
                ),
            ),
            limitations=("Synthetic fixture content; not a scientific source.",),
        )


class FixtureSynthesisModel:
    model = "deterministic-fixture"

    def __init__(self, proposal: SynthesisProposal):
        self.proposal = proposal
        self.calls = 0

    def with_structured_output(self, _schema, **_kwargs):
        def respond(_messages):
            self.calls += 1
            return {
                "parsed": self.proposal,
                "raw": AIMessage(
                    content="",
                    usage_metadata={
                        "input_tokens": 30,
                        "output_tokens": 12,
                        "total_tokens": 42,
                    },
                ),
            }

        return RunnableLambda(respond)


def _model_for(kind: str) -> FixtureSynthesisModel:
    if kind == "numerical":
        proposal = SynthesisProposal(
            findings=(
                ModelFinding(
                    text="The mean is 80%, and the relative increase from 80% to 92% is 15%.",
                    kind="numerical",
                    numerical_result_ids=("mean", "percentage_change"),
                ),
            )
        )
    elif kind == "evidence":
        proposal = SynthesisProposal(
            findings=(
                ModelFinding(
                    text="The synthetic fixture says it compares two configured conditions.",
                    kind="evidence",
                    evidence_aliases=("E1",),
                ),
            )
        )
    else:
        proposal = SynthesisProposal()
    return FixtureSynthesisModel(proposal)


def make_dependencies(kind: str) -> ResearchDependencies:
    model = _model_for(kind)

    def factory(
        *, question, run_id, model, budgets, overall_deadline, model_execution_kind
    ):
        providers = {"openalex": FixtureSearchProvider()}
        inspectors = {"openalex": FixtureInspector()}
        production = ProductionResearchRuntime(
            run_id=run_id,
            scholarly_provider=providers["openalex"],
            openalex_inspector=inspectors["openalex"],
            claim_model=model,
        )
        objective = ResearchObjective(
            objective_id="O1",
            description=(
                "Calculate the requested dependent numerical values."
                if kind == "numerical"
                else "Describe the method reported by the synthetic fixture."
            ),
            requested_dimensions=("mean", "relative percentage improvement")
            if kind == "numerical"
            else ("reported method",),
            procedural_requirements=("calculate_mean", "calculate_percentage_change")
            if kind == "numerical"
            else ("search", "inspect_source", "read_section"),
            provenance="explicit_user",
        )
        analysis = QuestionAnalysis(
            topic="deterministic numerical calculation"
            if kind == "numerical"
            else "synthetic fixture method",
            intent="calculation" if kind == "numerical" else "investigation",
            complexity="low",
            requires_external_evidence=(kind == "evidence"),
            rationale="Deterministic interpretation fixture for this controlled integration.",
        )

        if kind == "numerical":
            plan = ExecutableResearchPlan(
                plan_id=f"{run_id}-fixture-plan-v1",
                objective=question,
                steps=(
                    ExecutableStep(
                        step_id="mean",
                        action="calculate_mean",
                        description="Calculate the mean of 70%, 80% and 90%.",
                        inputs=MeanInputs(values=(70.0, 80.0, 90.0)),
                        expected_output_type="numerical_result",
                    ),
                    ExecutableStep(
                        step_id="percentage_change",
                        action="calculate_percentage_change",
                        description="Calculate the relative improvement to 92%.",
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
            )

            class PlanRuntime:
                def __init__(self):
                    self.production = production
                    self.plan = plan
                    self.question_analysis = analysis
                    self.requirements = (
                        ResearchRequirement(
                            requirement_id="mean",
                            operation="calculate_mean",
                            origin="explicit",
                            supported=True,
                            satisfied=True,
                        ),
                        ResearchRequirement(
                            requirement_id="relative-change",
                            operation="calculate_percentage_change",
                            origin="explicit",
                            supported=True,
                            satisfied=True,
                        ),
                    )

                def invoke(self):
                    return production.execute(
                        plan, budget=PlanExecutionBudget(max_attempted_actions=2)
                    )

                def close(self):
                    return None

            return PlanRuntime()

        def choose(inputs):
            context = json.loads(inputs["state"])
            open_requirements = [
                row
                for row in context.get("requirements", ())
                if row.get("supported") and not row.get("satisfied")
            ]
            actions = context.get("available_actions", ())
            if kind == "numerical":
                operation = (
                    open_requirements[0]["operation"]
                    if open_requirements
                    else "complete"
                )
                if operation == "calculate_mean":
                    decision = ProgressiveDecision(
                        action=operation, values=[70.0, 80.0, 90.0]
                    )
                elif operation == "calculate_percentage_change":
                    decision = ProgressiveDecision(
                        action=operation, alias="N1", new_value=92.0
                    )
                else:
                    decision = ProgressiveDecision(action="complete")
            elif "search" in {row["operation"] for row in open_requirements}:
                decision = ProgressiveDecision(
                    action="search_scholarly_literature", query="fixture method"
                )
            elif "select_source" in actions:
                alias = next(iter(context.get("sources", {})), "S1")
                decision = ProgressiveDecision(action="select_source", alias=alias)
            elif "select_section" in actions:
                alias = next(iter(context.get("sections", {})), "A1")
                decision = ProgressiveDecision(action="select_section", alias=alias)
            else:
                decision = ProgressiveDecision(action="complete")
            return {"parsed": decision}

        progressive = ProgressiveResearchRuntime(
            run_id=run_id,
            production_runtime=production,
            model=model,
            classification_chain=RunnableLambda(lambda _: {"parsed": analysis}),
            decision_chain=RunnableLambda(choose),
            direct_chain=RunnableLambda(
                lambda _: AIMessage(content="Unused investigation route.")
            ),
            model_execution_kind="simulated",
            max_model_invocations=8,
            max_action_dispatches=8,
            invocation_timeout_seconds=min(5.0, budgets.invocation_timeout_seconds),
            overall_deadline=overall_deadline,
        )

        def observe(initial, shared, actions):
            numeric = {
                row["result_id"]: row["value"]
                for row in getattr(initial, "numerical_results", ())
            }
            return ApplicationResearchState(
                research_question=question,
                objectives=(objective,),
                numeric_results=numeric,
                registered_evidence_count=len(shared.ledger.list_evidence()),
                evidence_required=(kind == "evidence"),
                action_history=tuple(item.get("action", "") for item in actions),
                known_limitations=(
                    "Evidence and source content are synthetic fixtures.",
                )
                if kind == "evidence"
                else (),
            )

        def assess(app, _shared):
            coverage = (
                "provisionally_covered"
                if (app.numeric_results or app.registered_evidence_count)
                else "no_relevant_evidence"
            )
            return ResearchAssessment(
                research_question=question,
                objectives=(objective,),
                objective_assessments=(
                    ValidatedObjectiveCoverage(
                        objective_id="O1",
                        status=coverage,
                        rationale="Fixture assessment records structural availability only.",
                    ),
                ),
                research_gaps=(),
                overall_limitations=app.known_limitations,
                evidence_aliases={},
                included_evidence_ids=tuple(
                    row.evidence_id for row in production.ledger.list_evidence()
                ),
                omitted_evidence_ids=(),
                context_id="fixture-assessment",
                model_invocations=0,
                input_tokens=0,
                output_tokens=0,
                latency_ms=0.0,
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

    direct = lambda _question, _model: (
        "Overfitting occurs when a model fits training data too closely and generalises poorly."
    )
    return ResearchDependencies(
        model=model,
        investigation_factory=factory,
        classify_route=lambda _question: (
            "direct_conceptual" if kind == "direct" else "research"
        ),
        direct_answer=direct,
        model_execution_kind="simulated",
        synthesis_execution_kind="simulated",
        verification_execution_kind="simulated",
    )


def _session(question: str, run_id: str, mode: str) -> ResearchSession:
    return ResearchSession(
        session_id=run_id,
        original_question=question,
        configuration=ResearchRunConfig(
            run_id=run_id,
            verification_mode="deterministic",
            model_call_budget=12,
            reserved_synthesis_calls=1,
            investigation_budgets=InvestigationBudgets(
                model_invocations=8,
                production_actions=8,
                followup_rounds=0,
                invocation_timeout_seconds=5,
                overall_timeout_seconds=30,
            ),
            overall_timeout_seconds=30,
            synthesis_timeout_seconds=5,
            response_path="direct_conceptual" if mode == "direct" else "research",
        ),
    )


def _durable_worker(role: str, database: str, thread_id: str) -> dict:
    connection = sqlite3.connect(database, check_same_thread=False)
    try:
        saver = SqliteSaver(connection)
        dependencies = (
            make_dependencies("evidence")
            if role == "write"
            else ResearchDependencies(
                model=_model_for("evidence"),
                investigation_factory=lambda **_: (_ for _ in ()).throw(
                    AssertionError("restore must not execute research")
                ),
                classify_route=lambda _: "research",
                direct_answer=lambda *_: (_ for _ in ()).throw(
                    AssertionError("restore must not invoke model")
                ),
                model_execution_kind="simulated",
            )
        )
        graph = build_persistent_research_graph(dependencies, checkpointer=saver)
        config = {"configurable": {"thread_id": thread_id}}
        if role == "write":
            graph.invoke(
                {
                    "session_json": _session(
                        EVIDENCE_QUESTION, thread_id, "research"
                    ).to_json()
                },
                config,
            )
        snapshot = graph.get_state(config)
        restored = ResearchSession.from_json(snapshot.values["session_json"])
        workspace = restored.source_workspace
        evidence_ids = (
            [item.evidence_id for item in restored.evidence_ledger.evidence]
            if restored.evidence_ledger
            else []
        )
        from aion.evidence_ledger import EvidenceLedger
        from aion.retrieval.workspace import SourceWorkspace

        restored_workspace = (
            SourceWorkspace.from_snapshot(workspace) if workspace else None
        )
        ledger = (
            EvidenceLedger.from_snapshot(restored.evidence_ledger, restored_workspace)
            if restored_workspace and restored.evidence_ledger
            else None
        )
        history = [
            {
                "checkpoint_id": item.config["configurable"]["checkpoint_id"],
                "writes": item.metadata.get("writes", {}),
            }
            for item in graph.get_state_history(config)
        ]
        return {
            "checkpoint_id": snapshot.config["configurable"]["checkpoint_id"],
            "session_id": restored.session_id,
            "route": restored.route,
            "status": restored.status,
            "rendered_result": restored.rendered_result,
            "source_ids": sorted(restored_workspace.entries)
            if restored_workspace
            else [],
            "evidence_ids": evidence_ids,
            "evidence_integrity": bool(ledger)
            and all(row.verify_text() for row in ledger.list_evidence()),
            "numerical_results": {
                key: value.value for key, value in restored.numerical_results.items()
            },
            "synthesis_status": restored.synthesis.status
            if restored.synthesis
            else None,
            "verification_status": restored.deterministic_verification.status
            if restored.deterministic_verification
            else None,
            "checkpoint_history": history,
        }
    finally:
        connection.close()


def run_example() -> dict:
    direct, _ = invoke_persistent_research(
        _session(DIRECT_QUESTION, "83b-direct", "direct"), make_dependencies("direct")
    )
    numeric_deps = make_dependencies("numerical")
    numeric, _ = invoke_persistent_research(
        _session(NUMERICAL_QUESTION, "83b-numeric", "numerical"), numeric_deps
    )
    evidence, _ = invoke_persistent_research(
        _session(EVIDENCE_QUESTION, "83b-evidence", "evidence"),
        make_dependencies("evidence"),
    )
    direct_compatibility = run_research(
        DIRECT_QUESTION,
        _session(DIRECT_QUESTION, "83b-compat", "direct").configuration,
        make_dependencies("direct"),
    )
    evidence_compatibility = run_research(
        EVIDENCE_QUESTION,
        _session(EVIDENCE_QUESTION, "83b-compat-evidence", "evidence").configuration,
        make_dependencies("evidence"),
    )
    with tempfile.TemporaryDirectory(prefix="aion-83b-") as directory:
        database = str(Path(directory) / "research.sqlite")
        thread_id = "83b-durable-evidence"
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
            [*command, "read", database, thread_id],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        persisted_a, persisted_b = (
            json.loads(worker_a.stdout),
            json.loads(worker_b.stdout),
        )
        temporary_directory = Path(directory)
    result = {
        "direct": {
            "route": direct.route,
            "answer": direct.direct_response,
            "rendered": direct.rendered_result,
            "invocation": direct.direct_invocation_outcome,
        },
        "numerical": {
            "route": numeric.route,
            "termination": numeric.termination_reason,
            "values": {
                key: value.value for key, value in numeric.numerical_results.items()
            },
            "dependency_rows": numeric.progress["investigation_data"][
                "initial_execution"
            ]["numerical_results"],
            "step_records": [
                item.model_dump(mode="json") for item in numeric.step_execution_records
            ],
            "synthesis": numeric.synthesis.status if numeric.synthesis else None,
            "verification": numeric.deterministic_verification.status
            if numeric.deterministic_verification
            else None,
            "model_calls": numeric.synthesis.actual_model_invocations
            if numeric.synthesis
            else 0,
        },
        "evidence": {
            "route": evidence.route,
            "termination": evidence.termination_reason,
            "source_ids": [item.key for item in evidence.source_workspace.entries],
            "evidence_ids": [
                item.evidence_id for item in evidence.evidence_ledger.evidence
            ],
            "integrity": bool(evidence.evidence_ledger),
            "synthesis": evidence.synthesis.status if evidence.synthesis else None,
            "rendered": evidence.rendered_result,
            "limitations": evidence.limitations,
        },
        "compatibility": {
            "direct": {
                "nonpersistent_route": direct_compatibility.response_path,
                "persistent_route": direct.route,
                "nonpersistent_answer": direct_compatibility.direct_response,
                "persistent_answer": direct.direct_response,
                "outcome_equivalent": (
                    direct_compatibility.response_path == direct.route
                    and direct_compatibility.direct_response == direct.direct_response
                ),
            },
            "evidence": {
                "nonpersistent_route": evidence_compatibility.response_path,
                "persistent_route": evidence.route,
                "nonpersistent_termination": (
                    evidence_compatibility.termination_information.get("investigation")
                ),
                "persistent_termination": evidence.termination_reason,
                "nonpersistent_synthesis": evidence_compatibility.synthesis_outcome.status
                if evidence_compatibility.synthesis_outcome
                else None,
                "persistent_synthesis": evidence.synthesis.status
                if evidence.synthesis
                else None,
                "nonpersistent_verification": evidence_compatibility.deterministic_finding_verification.status
                if evidence_compatibility.deterministic_finding_verification
                else None,
                "persistent_verification": evidence.deterministic_verification.status
                if evidence.deterministic_verification
                else None,
                "nonpersistent_source_count": len(
                    (evidence_compatibility.investigation_outcome or {})
                    .get("source_workspace", {})
                    .get("sources", ())
                ),
                "persistent_source_count": len(evidence.source_workspace.entries),
                "nonpersistent_evidence_count": len(
                    (evidence_compatibility.investigation_outcome or {})
                    .get("evidence_ledger", {})
                    .get("evidence", ())
                ),
                "persistent_evidence_count": len(evidence.evidence_ledger.evidence),
            },
        },
        "durable": {
            "checkpoint_identity_preserved": persisted_a["checkpoint_id"]
            == persisted_b["checkpoint_id"],
            "worker_a": persisted_a,
            "worker_b": persisted_b,
            "temporary_artifacts_removed": not temporary_directory.exists(),
        },
        "fixture_boundary": "All model responses, source content, providers and inspections are deterministic fixtures; no live inference or retrieval.",
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        print(json.dumps(_durable_worker(*sys.argv[2:]), sort_keys=True))
    else:
        run_example()
