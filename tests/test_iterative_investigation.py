import time
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from aion.evidence import make_evidence_record
from aion.gap_driven_research import (
    ApplicationResearchState,
    BudgetObservation,
    OperationObservation,
    SearchObservation,
    derive_application_gaps,
)
from aion.iterative_investigation import (
    InvestigationBudgets,
    InvestigationContinuationState,
    IterativeInvestigationRuntime,
)
from aion.production_research import ProductionResearchRuntime
from aion.progressive_research import ProgressiveResearchRuntime, QuestionAnalysis
from aion.research_assessment import (
    ResearchAssessment,
    ResearchObjective,
    ValidatedObjectiveCoverage,
)
from aion.retrieval.documents import ContentSection, InspectedSource, SourceReference


def _model(action, args):
    model = Mock()
    model.bind_tools.return_value = RunnableLambda(
        lambda _messages: AIMessage(
            content="",
            tool_calls=[
                {"name": action, "args": args, "id": "call-1", "type": "tool_call"}
            ],
        )
    )
    return model


def _assessment(question, objectives):
    return ResearchAssessment(
        research_question=question,
        objectives=tuple(objectives),
        objective_assessments=tuple(
            ValidatedObjectiveCoverage(
                objective_id=item.objective_id,
                status="no_relevant_evidence",
                rationale="No evidence has been semantically assessed in this fixture.",
            )
            for item in objectives
        ),
        research_gaps=(),
        overall_limitations=("Synthetic assessment fixture.",),
        evidence_aliases={},
        included_evidence_ids=(),
        omitted_evidence_ids=(),
        context_id="synthetic-assessment",
        model_invocations=1,
        input_tokens=4,
        output_tokens=2,
        latency_ms=1,
    )


def test_iterative_graph_dispatches_grounded_numerical_followup_and_reassesses():
    question = "Calculate the mean of the authorized measurements."
    objective = ResearchObjective(
        objective_id="O1",
        description="Calculate a requested mean.",
        requested_dimensions=("mean",),
        procedural_requirements=("calculate_mean",),
        provenance="explicit_user",
    )
    pending = ApplicationResearchState(
        research_question=question,
        objectives=(objective,),
        operations=(
            OperationObservation(
                objective_id="O1",
                operation="calculate_mean",
                origin="explicit",
                supported=True,
                executed=False,
            ),
        ),
        authorized_numeric_inputs=(70, 80, 90),
        budget=BudgetObservation(
            model_invocations_remaining=8,
            action_dispatches_remaining=8,
            document_attempts_remaining=2,
        ),
    )
    gap = derive_application_gaps(pending)[0]
    model = _model(
        "calculate_mean",
        {
            "objective_ids": ["O1"],
            "gap_ids": [gap.gap_id],
            "values": [70, 80, 90],
            "rationale": "Complete the explicitly requested supported calculation.",
            "expected_information_contribution": "Return the deterministic requested mean.",
            "limitations": ["This numerical result is not scientific evidence."],
        },
    )
    production = ProductionResearchRuntime(run_id="iterative-test")
    assessments = []

    def observe(_initial, _production, actions):
        done = any(row["action"] == "calculate_mean" for row in actions)
        return pending.model_copy(
            update={
                "operations": (
                    pending.operations[0].model_copy(update={"executed": done}),
                )
            }
        )

    def assess(app, _production):
        assessments.append(app.operations[0].executed)
        return _assessment(question, (objective,))

    runtime = IterativeInvestigationRuntime(
        run_id=production.run_id,
        question=question,
        objectives=(objective,),
        production=production,
        initial_executor=lambda: SimpleNamespace(
            status="requirements_completed",
            resources=SimpleNamespace(
                model_invocations=1,
                action_dispatches=0,
                input_tokens=5,
                output_tokens=3,
            ),
        ),
        observe=observe,
        assess=assess,
        model=model,
        budgets=InvestigationBudgets(followup_rounds=2),
    )
    result = runtime.invoke()
    production.close()

    assert assessments == [False, True]
    assert result.termination_reason == "provisional_coverage_achieved", (
        result.followup_proposals,
        result.gap_inventory,
    )
    assert result.resources["production_actions"] == 1
    assert result.resources["model_invocations"] == 4
    assert result.execution_outcomes[0]["output"]["value"] == 80
    assert result.graph_transitions.count("dispatch") == 1
    assert result.serialise()


def test_iterative_runtime_requires_shared_workspace_identity():
    production = ProductionResearchRuntime(run_id="production-run")
    objective = ResearchObjective(
        objective_id="O1", description="Known objective.", provenance="explicit_user"
    )
    with pytest.raises(ValueError, match="share run_id"):
        IterativeInvestigationRuntime(
            run_id="other-run",
            question="Question",
            objectives=(objective,),
            production=production,
            initial_executor=lambda: None,
            observe=lambda *_: ApplicationResearchState(
                research_question="Question", objectives=(objective,)
            ),
            assess=lambda *_: None,
            model=Mock(),
        )
    production.close()


def test_iterative_unit_state_restores_and_executes_only_remaining_action():
    question = "Calculate the mean of the authorized measurements."
    objective = ResearchObjective(
        objective_id="O-resume",
        description="Calculate a requested mean.",
        procedural_requirements=("calculate_mean",),
        provenance="explicit_user",
    )
    pending = ApplicationResearchState(
        research_question=question,
        objectives=(objective,),
        operations=(
            OperationObservation(
                objective_id="O-resume",
                operation="calculate_mean",
                origin="explicit",
                supported=True,
                executed=False,
            ),
        ),
        authorized_numeric_inputs=(70, 80, 90),
    )
    gap_id = derive_application_gaps(pending)[0].gap_id
    model = _model(
        "calculate_mean",
        {
            "objective_ids": ["O-resume"],
            "gap_ids": [gap_id],
            "values": [70, 80, 90],
            "rationale": "Execute the authorized mean operation.",
            "expected_information_contribution": "Return the requested mean.",
            "limitations": ["This calculation is not scientific evidence."],
        },
    )

    def build_runtime(production, *, initial):
        def observe(_initial, _production, actions):
            completed = next(
                (item for item in actions if item["action"] == "calculate_mean"),
                None,
            )
            value = completed["output"]["value"] if completed else None
            return pending.model_copy(
                update={
                    "operations": (
                        pending.operations[0].model_copy(
                            update={"executed": completed is not None}
                        ),
                    ),
                    "numeric_results": {"N1": value} if value is not None else {},
                    "action_history": tuple(item["action"] for item in actions),
                }
            )

        return IterativeInvestigationRuntime(
            run_id=production.run_id,
            question=question,
            objectives=(objective,),
            production=production,
            initial_executor=(
                lambda: (
                    {
                        "status": "partial",
                        "resources": {
                            "model_invocations": 0,
                            "action_dispatches": 0,
                            "input_tokens": 0,
                            "output_tokens": 0,
                        },
                    }
                    if initial
                    else lambda: pytest.fail("initial execution repeated after restore")
                )
            ),
            observe=observe,
            assess=lambda *_: _assessment(question, (objective,)),
            model=model,
            budgets=InvestigationBudgets(
                followup_rounds=2,
                model_invocations=8,
                production_actions=4,
            ),
        )

    first_production = ProductionResearchRuntime(run_id="iterative-unit-resume")
    first_runtime = build_runtime(first_production, initial=True)
    first = first_runtime.invoke_unit()
    assert first.continuation_state is not None
    assert first.action_history == ()
    assert first.continuation_state.graph_state["round_number"] == 0
    restored_contract = InvestigationContinuationState.restore(
        first.continuation_state.serialise()
    )
    first_runtime.close()
    first_production.close()

    second_production = ProductionResearchRuntime(run_id="iterative-unit-resume")
    second_runtime = build_runtime(second_production, initial=False)
    final = second_runtime.invoke_unit(restored_contract)
    second_runtime.close()
    second_production.close()

    assert final.continuation_state is None
    assert final.termination_reason == "provisional_coverage_achieved"
    assert len(final.action_history) == 1
    assert final.execution_outcomes[0]["output"]["value"] == 80
    assert final.resources["production_actions"] == 1
    assert final.resources["model_invocations"] == 3


def test_global_action_budget_prevents_followup_model_call():
    question = "Find information about the requested topic."
    objective = ResearchObjective(
        objective_id="O-budget",
        description="Gather supporting information.",
        provenance="explicit_user",
    )
    app = ApplicationResearchState(
        research_question=question,
        objectives=(objective,),
        searches=(
            SearchObservation(
                provider="openalex",
                query="previous broad search",
                result_count=0,
                succeeded=True,
                objective_id=objective.objective_id,
            ),
        ),
        budget=BudgetObservation(
            model_invocations_remaining=10,
            action_dispatches_remaining=20,
            document_attempts_remaining=2,
        ),
    )
    production = ProductionResearchRuntime(run_id="action-budget")
    model = Mock()
    runtime = IterativeInvestigationRuntime(
        run_id=production.run_id,
        question=question,
        objectives=(objective,),
        production=production,
        initial_executor=lambda: {
            "status": "initial",
            "resources": {
                "model_invocations": 0,
                "action_dispatches": 20,
                "input_tokens": 0,
                "output_tokens": 0,
            },
        },
        observe=lambda *_: app,
        assess=lambda *_: _assessment(question, (objective,)),
        model=model,
        budgets=InvestigationBudgets(production_actions=20),
    )
    result = runtime.invoke()
    production.close()

    assert result.termination_reason == "production_action_budget_exhausted"
    model.bind_tools.assert_not_called()
    assert result.resources["production_actions"] == 20


def test_assessment_failure_without_observed_gaps_does_not_claim_coverage():
    question = "What is the general topic?"
    objective = ResearchObjective(
        objective_id="O-unassessed",
        description="Unassessed conceptual objective.",
        provenance="explicit_user",
    )
    app = ApplicationResearchState(research_question=question, objectives=(objective,))
    production = ProductionResearchRuntime(run_id="unassessed-no-gaps")

    def fail_assessment(*_):
        raise ValueError("scripted invalid assessment")

    result = IterativeInvestigationRuntime(
        run_id=production.run_id,
        question=question,
        objectives=(objective,),
        production=production,
        initial_executor=lambda: {"status": "initial", "resources": {}},
        observe=lambda *_: app,
        assess=fail_assessment,
        model=Mock(),
    ).invoke()
    production.close()

    assert result.termination_reason == "assessment_unavailable_no_actionable_gaps"
    assert result.scientific_validity == "not_verified"
    assert not result.followup_proposals


def test_initial_progressive_calls_share_runtime_and_are_accounted_individually():
    question = "Explain a concept without external evidence."
    objective = ResearchObjective(
        objective_id="initial-O1",
        description="Explain the concept.",
        provenance="explicit_user",
    )
    production = ProductionResearchRuntime(run_id="initial-shared-budget")
    classification = RunnableLambda(
        lambda _: {
            "parsed": QuestionAnalysis(
                topic="concept",
                intent="explanation",
                complexity="low",
                requires_external_evidence=False,
                rationale="Conceptual request.",
            ),
            "raw": AIMessage(
                content="",
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 4,
                    "total_tokens": 14,
                },
            ),
        }
    )
    direct = RunnableLambda(lambda _: AIMessage(content="Conceptual response."))
    progressive = ProgressiveResearchRuntime(
        model=Mock(),
        classification_chain=classification,
        decision_chain=RunnableLambda(lambda _: None),
        direct_chain=direct,
        production_runtime=production,
        run_id=production.run_id,
        model_execution_kind="actual",
    )
    seen = []
    runtime = IterativeInvestigationRuntime.from_progressive_runtime(
        progressive=progressive,
        run_id=production.run_id,
        question=question,
        objectives=(objective,),
        production=production,
        observe=lambda initial, shared, _actions: (
            seen.append(
                (
                    initial.run_id,
                    shared.workspace is production.workspace,
                    shared.ledger is production.ledger,
                )
            )
            or ApplicationResearchState(
                research_question=question, objectives=(objective,)
            )
        ),
        assess=lambda *_: _assessment(question, (objective,)),
        model=Mock(),
        budgets=InvestigationBudgets(model_invocations=2),
    )
    result = runtime.invoke()
    runtime.close()

    assert seen[0] == (production.run_id, True, True)
    assert result.resources["model_invocations"] == 2
    assert result.resources["actual_model_invocations"] == 2
    assert result.resources["simulated_model_invocations"] == 0
    assert [row["purpose"] for row in result.resources["model_call_records"]][:2] == [
        "classification",
        "initial_direct",
    ]
    assert result.resources["actual_input_tokens"] is None
    assert result.resources["actual_output_tokens"] is None
    assert result.serialise()
    production.close()


def test_initial_model_timeout_is_recorded_with_unknown_server_state():
    question = "Explain a concept without external evidence."
    objective = ResearchObjective(
        objective_id="timeout-O1",
        description="Explain the concept.",
        provenance="explicit_user",
    )
    production = ProductionResearchRuntime(run_id="initial-timeout")

    def slow(_):
        time.sleep(0.05)
        return {
            "parsed": QuestionAnalysis(
                topic="concept",
                intent="explanation",
                complexity="low",
                requires_external_evidence=False,
                rationale="Conceptual request.",
            )
        }

    progressive = ProgressiveResearchRuntime(
        model=Mock(),
        classification_chain=RunnableLambda(slow),
        decision_chain=RunnableLambda(lambda _: None),
        direct_chain=RunnableLambda(lambda _: None),
        production_runtime=production,
        run_id=production.run_id,
        invocation_timeout_seconds=0.01,
        model_execution_kind="actual",
    )
    runtime = IterativeInvestigationRuntime.from_progressive_runtime(
        progressive=progressive,
        run_id=production.run_id,
        question=question,
        objectives=(objective,),
        production=production,
        observe=lambda *_: ApplicationResearchState(
            research_question=question, objectives=(objective,)
        ),
        assess=lambda *_: (_ for _ in ()).throw(
            ValueError("assessment fixture unavailable")
        ),
        model=Mock(),
        budgets=InvestigationBudgets(invocation_timeout_seconds=0.01),
    )
    result = runtime.invoke()
    runtime.close()
    production.close()

    first = result.resources["model_call_records"][0]
    assert first["purpose"] == "classification"
    assert first["status"] == "caller_wait_timeout"
    assert first["server_execution_status"] == "unknown"
    assert result.resources["actual_model_invocations"] == 1


def test_initial_registered_passage_is_visible_to_assessment_after_shared_execution():
    question = "Investigate accuracy and efficiency."
    objective = ResearchObjective(
        objective_id="corrected-C01-objective",
        description="Accuracy and efficiency.",
        requested_dimensions=("accuracy", "efficiency"),
        provenance="explicit_user",
    )
    production = ProductionResearchRuntime(run_id="corrected-C01")
    source = SourceReference(
        provider="openalex",
        provider_source_id="synthetic-accuracy",
        title="Synthetic accuracy fixture",
        canonical_url="https://example.invalid/accuracy",
    )
    section = ContentSection(
        section_id="accuracy-results",
        section_type="article_section",
        heading="Accuracy",
        text="Synthetic fixture reports accuracy of 91 percent.",
    )
    inspected = InspectedSource(
        source=source,
        retrieval_method="provider_inspection",
        content_availability="partial_document_content",
        document_content_complete=False,
        sections=(section,),
        limitations=("Synthetic evidence only.",),
    )

    def initial():
        key = production.workspace.seed(source, "synthetic corrected C01")
        entry = production.workspace.resolve(key)
        entry.inspected = inspected
        production.ledger.register_evidence(
            make_evidence_record(
                inspected, section, 0, len(section.text), limitations=("synthetic",)
            ),
            source=inspected,
            section=section,
        )
        return {"status": "synthetic_initial", "resources": {}}

    observed = []

    def assess(_app, shared):
        observed.extend(item.text for item in shared.ledger.snapshot().evidence)
        return _assessment(question, (objective,))

    result = IterativeInvestigationRuntime(
        run_id=production.run_id,
        question=question,
        objectives=(objective,),
        production=production,
        initial_executor=initial,
        observe=lambda *_: ApplicationResearchState(
            research_question=question, objectives=(objective,)
        ),
        assess=assess,
        model=Mock(),
        model_execution_kind="simulated",
    ).invoke()
    production.close()

    assert observed == [section.text]
    assert len(result.evidence_ledger["evidence"]) == 1
    assert result.resources["simulated_model_invocations"] >= 1
    assert result.resources["actual_model_invocations"] == 0


def test_invalid_assessment_preserves_reported_tokens_and_caller_elapsed():
    question = "Assess this synthetic objective."
    objective = ResearchObjective(
        objective_id="invalid-assessment-O1",
        description="A synthetic objective.",
        provenance="explicit_user",
    )
    production = ProductionResearchRuntime(run_id="invalid-assessment-usage")

    def invalid_assessment(*_):
        error = ValueError("scripted validation rejection")
        error.input_tokens = 17
        error.output_tokens = 5
        raise error

    result = IterativeInvestigationRuntime(
        run_id=production.run_id,
        question=question,
        objectives=(objective,),
        production=production,
        initial_executor=lambda: {"resources": {}},
        observe=lambda *_: ApplicationResearchState(
            research_question=question, objectives=(objective,)
        ),
        assess=invalid_assessment,
        model=Mock(),
        model_execution_kind="simulated",
    ).invoke()
    production.close()

    record = next(
        row
        for row in result.resources["model_call_records"]
        if row["purpose"] == "research_assessment"
    )
    assert record["status"] == "invalid"
    assert record["input_tokens"] == 17
    assert record["output_tokens"] == 5
    assert record["elapsed_seconds"] >= 0


def test_assessment_invocation_deadline_preserves_unknown_usage():
    question = "A conceptual question without execution requirements."
    objective = ResearchObjective(
        objective_id="O-timeout",
        description="Unassessed objective.",
        provenance="explicit_user",
    )
    app = ApplicationResearchState(research_question=question, objectives=(objective,))
    production = ProductionResearchRuntime(run_id="assessment-timeout")

    def slow_assessment(*_):
        time.sleep(0.05)
        raise ValueError("late scripted result")

    result = IterativeInvestigationRuntime(
        run_id=production.run_id,
        question=question,
        objectives=(objective,),
        production=production,
        initial_executor=lambda: {"status": "initial", "resources": {}},
        observe=lambda *_: app,
        assess=slow_assessment,
        model=Mock(),
        budgets=InvestigationBudgets(
            invocation_timeout_seconds=0.01, overall_timeout_seconds=1
        ),
    ).invoke()
    production.close()

    assert result.termination_reason == "uncertain_server_execution"
    assert result.resources["input_tokens"] == 0
    assert result.resources["output_tokens"] == 0
    assert result.resources["token_usage_incomplete"] is False
    assert result.resources["invocations"][0]["status"] == "timeout"
    assert result.resources["invocations"][0]["server_generation_status"] == "unknown"


def test_httpx_read_timeout_assessment_is_recorded_as_uncertain():
    question = "A synthetic evidence question."
    objective = ResearchObjective(
        objective_id="O-http-timeout",
        description="Preserve a synthetic objective.",
        provenance="explicit_user",
    )
    app = ApplicationResearchState(research_question=question, objectives=(objective,))
    production = ProductionResearchRuntime(run_id="assessment-read-timeout")
    earlier = {
        "purpose": "earlier_completed_stage",
        "execution": "simulated",
        "status": "completed",
        "input_tokens": 3,
        "output_tokens": 2,
    }

    def timed_out(*_):
        raise httpx.ReadTimeout("synthetic assessment timeout")

    result = IterativeInvestigationRuntime(
        run_id=production.run_id,
        question=question,
        objectives=(objective,),
        production=production,
        initial_executor=lambda: {
            "status": "initial",
            "resources": {},
            "invocation_records": [earlier],
        },
        observe=lambda *_: app,
        assess=timed_out,
        model=Mock(),
        budgets=InvestigationBudgets(invocation_timeout_seconds=0.2),
    ).invoke()
    production.close()

    records = result.resources["model_call_records"]
    assert records[0]["purpose"] == "earlier_completed_stage"
    assessment = records[-1]
    assert assessment["purpose"] == "research_assessment"
    assert assessment["status"] == "transport_timeout"
    assert assessment["error_type"] == "ReadTimeout"
    assert assessment["server_execution_status"] == "unknown"
    assert result.termination_reason == "uncertain_server_execution"
    assert assessment["input_tokens"] is None
    assert assessment["output_tokens"] is None
