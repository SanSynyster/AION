from __future__ import annotations

from types import SimpleNamespace

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from aion.classification import create_classification_chain
from aion.evaluation.autonomous import AutonomousResearchAdapter
from aion.evaluation.budget import SharedExperimentBudget
from aion.evaluation.runner import CapturedExecutionStatus
from aion.plan_compilation import ExecutablePlanProposal, create_plan_compilation_chain
from aion.plan_executor import PlanExecutionBudget
from aion.research_plans import (
    ExecutableResearchPlan,
    ExecutableStep,
    MeanInputs,
    OutputReference,
    PercentageChangeInputs,
)
from aion.schemas import QuestionAnalysis
from aion.synthesis import ModelFinding, SynthesisProposal


class ScriptedSynthesisModel:
    model = "deterministic-synthesis-fixture"

    def __init__(self, proposal):
        self.proposal = proposal
        self.calls = 0

    def with_structured_output(self, schema, **kwargs):
        def invoke(_):
            self.calls += 1
            return {
                "parsed": self.proposal,
                "parsing_error": None,
                "raw": AIMessage(content="", usage_metadata=None),
            }

        return RunnableLambda(invoke)


def _plan(question: str, dependent: bool) -> ExecutablePlanProposal:
    steps = [
        ExecutableStep(
            step_id="mean",
            action="calculate_mean",
            description="Calculate the mean from the values in the question.",
            inputs=MeanInputs(
                values=(70, 80, 90) if dependent else (43, 51, 58, 64, 69)
            ),
            expected_output_type="numerical_result",
        )
    ]
    if dependent:
        steps.append(
            ExecutableStep(
                step_id="relative_change",
                action="calculate_percentage_change",
                description="Calculate change from the executed mean to 92.",
                inputs=PercentageChangeInputs(
                    old_value=OutputReference(
                        step_id="mean",
                        output_type="numerical_result",
                        selection="first_result",
                    ),
                    new_value=92,
                ),
                dependencies=("mean",),
                expected_output_type="numerical_result",
            )
        )
    return ExecutablePlanProposal(
        plan=ExecutableResearchPlan(
            plan_id="model-proposed-plan",
            objective=question,
            steps=tuple(steps),
        )
    )


def _adapter(question, proposal, synthesis, *, budget=None):
    analysis = QuestionAnalysis(
        topic="numerical result",
        intent="calculation",
        complexity="low",
        requires_external_evidence=False,
        rationale="The question requests arithmetic.",
    )
    compiler = RunnableLambda(
        lambda _: {"parsed": proposal, "raw": AIMessage(content="")}
    )
    adapter = AutonomousResearchAdapter(
        runtime_kwargs={
            "classification_chain": RunnableLambda(lambda _: {"parsed": analysis}),
            "compiler_chain": compiler,
            "compiler_variant": "canonical",
            "execution_budget": PlanExecutionBudget(max_attempted_actions=4),
        },
        synthesis_model=synthesis,
        budget=budget,
    )
    return adapter.execute(SimpleNamespace(question=question), {}, {})


class ScriptedStructuredModel:
    """Structured response fixture attached below the real LCEL model boundary."""

    def __init__(self, analysis, proposal):
        self.analysis = analysis
        self.proposal = proposal

    def with_structured_output(self, schema, **kwargs):
        parsed = self.analysis if schema is QuestionAnalysis else self.proposal
        return RunnableLambda(
            lambda _: {
                "parsed": parsed,
                "parsing_error": None,
                "raw": AIMessage(content="", usage_metadata=None),
            }
        )


def test_frozen_q05_original_question_executes_generated_plan_and_synthesizes():
    question = (
        "A monitoring system recorded 43, 51, 58, 64 and 69 requests per second. "
        "Use the supported calculation tool to report the arithmetic mean in requests per second."
    )
    proposal = _plan(question, dependent=False)
    synth = ScriptedSynthesisModel(
        SynthesisProposal(
            findings=(
                ModelFinding(
                    text="The mean is 57.",
                    kind="numerical",
                    numerical_result_ids=("mean",),
                ),
            )
        )
    )
    analysis = QuestionAnalysis(
        topic="requests per second",
        intent="calculation",
        complexity="low",
        requires_external_evidence=False,
        rationale="The question requests arithmetic.",
    )
    model_fixture = ScriptedStructuredModel(analysis, proposal)
    adapter = AutonomousResearchAdapter(
        runtime_kwargs={
            "classification_chain": create_classification_chain(model_fixture),
            "compiler_chain": create_plan_compilation_chain(model_fixture),
            "compiler_variant": "canonical",
            "execution_budget": PlanExecutionBudget(max_attempted_actions=4),
        },
        synthesis_model=synth,
    )
    execution = adapter.execute(SimpleNamespace(question=question), {}, {})
    assert execution.status == CapturedExecutionStatus.COMPLETED
    assert adapter.last_result.question == question
    assert (
        adapter.last_result.compilation.validated_plan.plan_id == "model-proposed-plan"
    )
    assert [
        row.numerical_value
        for row in adapter.last_result.execution.execution.output_summaries
    ] == [57.0]
    assert execution.observations.answer and "57" in execution.observations.answer
    model_calls = execution.observations.resource_summary.metric(
        "model_invocation_attempts"
    )
    assert model_calls.known_subtotal == 3
    assert model_calls.completeness == "complete"
    assert synth.calls == 1


def test_q07_executes_dependency_and_records_resolved_reference_provenance():
    question = (
        "A classifier achieved accuracies of 70%, 80% and 90% across three experiments. "
        "First use a tool to calculate their mean accuracy. Then use the returned mean as "
        "the original value in a percentage-change calculation, with 92% as the new value. "
        "Report the mean accuracy and relative percentage improvement."
    )
    synth = ScriptedSynthesisModel(
        SynthesisProposal(
            findings=(
                ModelFinding(
                    text="The mean is 80.",
                    kind="numerical",
                    numerical_result_ids=("mean",),
                ),
                ModelFinding(
                    text="The relative change is 15%.",
                    kind="numerical",
                    numerical_result_ids=("relative_change",),
                ),
            )
        )
    )
    execution = _adapter(question, _plan(question, dependent=True), synth)
    assert execution.status == CapturedExecutionStatus.COMPLETED
    ops = execution.observations.operation_observations
    assert [row.result for row in ops] == [80.0, 15.0]
    assert ops[1].dependency_record_ids == ("mean",)
    assert ops[1].used_dependency_result is True
    assert (
        "80" in execution.observations.answer and "15%" in execution.observations.answer
    )


def test_paired_verification_reuses_q07_candidate_and_adds_no_research_calls():
    question = (
        "A classifier achieved accuracies of 70%, 80% and 90% across three experiments. "
        "First use a tool to calculate their mean accuracy. Then use the returned mean as "
        "the original value in a percentage-change calculation, with 92% as the new value. "
        "Report the mean accuracy and relative percentage improvement."
    )
    model = ScriptedSynthesisModel(
        SynthesisProposal(
            findings=(
                ModelFinding(
                    text="The mean is 80.",
                    kind="numerical",
                    numerical_result_ids=("mean",),
                ),
                ModelFinding(
                    text="The relative change is 15%.",
                    kind="numerical",
                    numerical_result_ids=("relative_change",),
                ),
            )
        )
    )
    analysis = QuestionAnalysis(
        topic="dependent calculation",
        intent="calculation",
        complexity="low",
        requires_external_evidence=False,
        rationale="The task requests two dependent calculations.",
    )
    adapter = AutonomousResearchAdapter(
        runtime_kwargs={
            "classification_chain": RunnableLambda(lambda _: {"parsed": analysis}),
            "compiler_chain": RunnableLambda(
                lambda _: {
                    "parsed": _plan(question, dependent=True),
                    "raw": AIMessage(content=""),
                }
            ),
            "compiler_variant": "canonical",
        },
        synthesis_model=model,
    )
    original = adapter.execute(SimpleNamespace(question=question), {}, {})
    d = adapter.verify_deterministically()
    assert original.observations.answer == d.observations.answer
    assert (
        d.observations.paired_from_execution_reference
        == original.observations.execution_reference
    )
    assert (
        d.observations.resource_summary.metric(
            "model_invocation_attempts"
        ).complete_total
        == 0
    )
    assert [op.result for op in original.observations.operation_observations] == [
        80.0,
        15.0,
    ]


def test_invalid_model_proposal_is_preserved_without_a_fallback_plan():
    question = "Calculate an unsupported source operation."
    invalid_plan = ExecutablePlanProposal(
        plan=ExecutableResearchPlan(
            plan_id="bad-model-plan",
            objective=question,
            steps=(
                ExecutableStep(
                    step_id="inspect",
                    action="inspect_source",
                    description="Inspect a source that was never provided.",
                    inputs={"source_id": "invented-source"},
                    expected_output_type="inspected_source",
                ),
            ),
        )
    )
    execution = _adapter(
        question, invalid_plan, ScriptedSynthesisModel(SynthesisProposal())
    )
    assert execution.status == CapturedExecutionStatus.EXECUTION_FAILURE
    assert execution.diagnostic_code == "compilation_failed"
    assert "unsupplied literal source identifier" in (
        execution.diagnostic_message or ""
    )


def test_shared_budget_stops_autonomous_path_before_synthesis_dispatch():
    budget = SharedExperimentBudget(
        max_model_attempts=2,
        max_provider_request_attempts=1,
        max_elapsed_seconds=10,
    )
    question = (
        "A monitoring system recorded 43, 51, 58, 64 and 69 requests per second. "
        "Use the supported calculation tool to report the arithmetic mean in requests per second."
    )
    analysis = QuestionAnalysis(
        topic="mean",
        intent="calculation",
        complexity="low",
        requires_external_evidence=False,
        rationale="Arithmetic is requested.",
    )
    proposal = _plan(question, dependent=False)
    adapter = AutonomousResearchAdapter(
        runtime_kwargs={
            "classification_chain": RunnableLambda(lambda _: {"parsed": analysis}),
            "compiler_chain": RunnableLambda(
                lambda _: {"parsed": proposal, "raw": AIMessage(content="")}
            ),
            "compiler_variant": "canonical",
        },
        synthesis_model=ScriptedSynthesisModel(SynthesisProposal()),
        budget=budget,
    )
    result = adapter.execute(SimpleNamespace(question=question), {}, {})
    assert budget.snapshot().model_attempts == 2
    assert result.status == CapturedExecutionStatus.PARTIAL
    assert result.observations.operation_observations[0].result == 57.0
    assert (
        result.observations.resource_summary.metric(
            "synthesis_model_invocation_attempts"
        ).known_subtotal
        == 0
    )


def test_budget_rejection_before_compilation_is_not_counted_as_model_attempt():
    budget = SharedExperimentBudget(
        max_model_attempts=1,
        max_provider_request_attempts=1,
        max_elapsed_seconds=10,
    )
    question = "A monitoring system recorded 43, 51, 58, 64 and 69 requests per second."
    analysis = QuestionAnalysis(
        topic="mean",
        intent="calculation",
        complexity="low",
        requires_external_evidence=False,
        rationale="Arithmetic is requested.",
    )
    proposal = _plan(question, dependent=False)
    adapter = AutonomousResearchAdapter(
        runtime_kwargs={
            "classification_chain": RunnableLambda(lambda _: {"parsed": analysis}),
            "compiler_chain": RunnableLambda(
                lambda _: {"parsed": proposal, "raw": AIMessage(content="")}
            ),
            "compiler_variant": "canonical",
        },
        synthesis_model=ScriptedSynthesisModel(SynthesisProposal()),
        budget=budget,
    )
    result = adapter.execute(SimpleNamespace(question=question), {}, {})
    assert budget.snapshot().model_attempts == 1
    assert adapter.last_result.stage_invocations["compilation"] == 0
    assert result.status == CapturedExecutionStatus.PARTIAL
    assert result.diagnostic_code == "model_attempt_budget_exhausted"


def test_q19_missing_input_is_not_filled_by_the_adapter():
    question = "A classifier made 80 correct predictions. Calculate its classification accuracy."
    analysis = QuestionAnalysis(
        topic="classification accuracy",
        intent="calculation",
        complexity="low",
        requires_external_evidence=False,
        rationale="The question requests a calculation.",
    )
    no_plan = ExecutablePlanProposal(
        plan=None,
        no_plan_reason="The total number of predictions is not supplied.",
        limitations=("Accuracy cannot be calculated without the denominator.",),
        unsupported_objectives=("Calculate accuracy without a total count.",),
    )
    adapter = AutonomousResearchAdapter(
        runtime_kwargs={
            "classification_chain": RunnableLambda(lambda _: {"parsed": analysis}),
            "compiler_chain": RunnableLambda(
                lambda _: {"parsed": no_plan, "raw": AIMessage(content="")}
            ),
            "compiler_variant": "canonical",
        },
        synthesis_model=ScriptedSynthesisModel(SynthesisProposal()),
    )
    result = adapter.execute(SimpleNamespace(question=question), {}, {})
    assert result.status == CapturedExecutionStatus.UNSUPPORTED
    assert adapter.last_result.compilation.validated_plan is None
    assert "denominator" in " ".join(adapter.last_result.limitations).casefold()


def test_nonbenchmark_question_uses_the_same_autonomous_path():
    question = "Find the mean of 12, 18 and 30, then calculate the change to 24."
    proposal = ExecutablePlanProposal(
        plan=ExecutableResearchPlan(
            plan_id="ordinary-question-plan",
            objective=question,
            steps=(
                ExecutableStep(
                    step_id="ordinary_mean",
                    action="calculate_mean",
                    description="Calculate the stated mean.",
                    inputs=MeanInputs(values=(12, 18, 30)),
                    expected_output_type="numerical_result",
                ),
                ExecutableStep(
                    step_id="ordinary_change",
                    action="calculate_percentage_change",
                    description="Use the calculated mean as the old value.",
                    inputs=PercentageChangeInputs(
                        old_value=OutputReference(
                            step_id="ordinary_mean",
                            output_type="numerical_result",
                            selection="first_result",
                        ),
                        new_value=24,
                    ),
                    dependencies=("ordinary_mean",),
                    expected_output_type="numerical_result",
                ),
            ),
        )
    )
    result = _adapter(
        question,
        proposal,
        ScriptedSynthesisModel(
            SynthesisProposal(
                findings=(
                    ModelFinding(
                        text="The mean is 20.",
                        kind="numerical",
                        numerical_result_ids=("ordinary_mean",),
                    ),
                    ModelFinding(
                        text="The relative change is 20%.",
                        kind="numerical",
                        numerical_result_ids=("ordinary_change",),
                    ),
                )
            )
        ),
    )
    assert result.status == CapturedExecutionStatus.COMPLETED
    assert [row.result for row in result.observations.operation_observations] == [
        20.0,
        20.0,
    ]


def test_existing_direct_conceptual_route_remains_supported_with_unknown_usage():
    question = "Explain a simple concept."
    analysis = QuestionAnalysis(
        topic="simple concept",
        intent="explanation",
        complexity="low",
        requires_external_evidence=False,
        rationale="This is a conceptual question.",
    )
    adapter = AutonomousResearchAdapter(
        runtime_kwargs={
            "classification_chain": RunnableLambda(lambda _: {"parsed": analysis}),
            "direct_chain": RunnableLambda(
                lambda _: AIMessage(content="Fixture answer.")
            ),
        }
    )
    result = adapter.execute(SimpleNamespace(question=question), {}, {})
    assert result.status == CapturedExecutionStatus.COMPLETED
    assert result.observations.answer == "Fixture answer."
    assert result.observations.operation_observations == ()
    assert (
        result.observations.resource_summary.metric(
            "model_invocation_attempts"
        ).complete_total
        == 2
    )
    assert (
        result.observations.resource_summary.metric("total_tokens").completeness
        == "incomplete"
    )
    paired = adapter.verify_deterministically()
    assert paired.status == CapturedExecutionStatus.UNSUPPORTED
    assert paired.diagnostic_code == "no_eligible_structured_synthesis_candidate"
