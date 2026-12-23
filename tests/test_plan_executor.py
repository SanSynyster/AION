from copy import deepcopy

import pytest
from pydantic import ValidationError

from aion.plan_executor import (
    ActionOutcome,
    CandidateSourcesOutput,
    ClaimGenerationOutput,
    ExpectedActionFailure,
    ExtractedDocumentOutput,
    InspectedSourceOutput,
    NumericalResultOutput,
    PlanExecutionBudget,
    ResearchPlanExecutor,
    ReturnedPassagesOutput,
    SectionDescriptor,
    SectionInventoryOutput,
    SourceCandidate,
    StepResourceMeasurements,
    initial_plan_execution_state,
)
from aion.research_plans import (
    ClaimInputs,
    ExecutableResearchPlan,
    ExecutableStep,
    ListSectionInputs,
    MeanInputs,
    OutputReference,
    PercentageChangeInputs,
    ReadSectionInputs,
    SearchInputs,
    SourceInputs,
)
from aion.tools import calculate_mean, calculate_percentage_change


def mkstep(step_id, action, inputs, output, deps=(), *, required=True):
    return ExecutableStep(
        step_id=step_id,
        action=action,
        description=f"Execute {step_id}.",
        inputs=inputs,
        dependencies=deps,
        expected_output_type=output,
        required=required,
    )


def mkplan(*steps, plan_id="plan-test"):
    return ExecutableResearchPlan(
        plan_id=plan_id,
        objective="Test deterministic orchestration.",
        steps=tuple(steps),
    )


ZERO_USAGE = StepResourceMeasurements(
    model_invocations=0,
    tool_requests=0,
    http_requests=0,
    input_tokens=0,
    output_tokens=0,
    elapsed_ms=0,
)


def numerical_mean(step, inputs, context):
    value = calculate_mean.invoke({"values": list(inputs.values)})
    return ActionOutcome(
        output=NumericalResultOutput(output_type="numerical_result", value=value),
        resources=ZERO_USAGE,
    )


def numerical_change(step, inputs, context):
    value = calculate_percentage_change.invoke(
        {"old_value": inputs.old_value, "new_value": inputs.new_value}
    )
    return ActionOutcome(
        output=NumericalResultOutput(output_type="numerical_result", value=value),
        resources=ZERO_USAGE,
    )


def search_handler(step, inputs, context):
    if inputs.query == "empty query fixture":
        candidates = ()
    else:
        candidates = (
            SourceCandidate(
                source_id=f"{step.step_id}:source-1", title="Synthetic source one"
            ),
            SourceCandidate(
                source_id=f"{step.step_id}:source-2", title="Synthetic source two"
            ),
        )
    return ActionOutcome(
        output=CandidateSourcesOutput(
            output_type="candidate_sources", candidates=candidates
        ),
        resources=ZERO_USAGE,
    )


def inspect_handler(step, inputs, context):
    return ActionOutcome(
        output=InspectedSourceOutput(
            output_type="inspected_source", source_id=inputs.source_id
        ),
        resources=ZERO_USAGE,
    )


def retrieve_handler(step, inputs, context):
    return ActionOutcome(
        output=ExtractedDocumentOutput(
            output_type="extracted_document",
            document_id="document:submitted-v1",
            source_id=inputs.source_id,
            version_id="submitted_manuscript",
            detected_format="pdf",
            page_count=2,
            readable_text_available=True,
        ),
        limitations=("Synthetic document; identity not independently verified.",),
        resources=ZERO_USAGE,
    )


def list_handler(step, inputs, context):
    return ActionOutcome(
        output=SectionInventoryOutput(
            output_type="section_inventory",
            source_id=inputs.source_id,
            sections=(
                SectionDescriptor(
                    section_id="pdf-page-1", content_type="document_text", page_number=1
                ),
                SectionDescriptor(
                    section_id="pdf-page-2", content_type="document_text", page_number=2
                ),
            ),
        ),
        resources=ZERO_USAGE,
    )


def read_handler(step, inputs, context):
    return ActionOutcome(
        output=ReturnedPassagesOutput(
            output_type="returned_passages",
            source_id=inputs.source_id,
            passages=tuple(
                {"passage_id": f"passage:{section_id}", "section_id": section_id}
                for section_id in inputs.section_ids
            ),
            registered_evidence_ids=tuple(
                f"evidence:{section_id}" for section_id in inputs.section_ids
            ),
        ),
        resources=ZERO_USAGE,
    )


def claim_handler(step, inputs, context):
    return ActionOutcome(
        output=ClaimGenerationOutput(
            output_type="claim_generation_result",
            claim_ids=(),
            relationship_count=0,
            insufficient_evidence=True,
        ),
        limitations=("Synthetic empty claim proposal.",),
        resources=ZERO_USAGE,
    )


def base_handlers():
    return {
        "search_general_information": search_handler,
        "search_scholarly_literature": search_handler,
        "inspect_source": inspect_handler,
        "retrieve_document": retrieve_handler,
        "list_source_sections": list_handler,
        "read_source_sections": read_handler,
        "calculate_mean": numerical_mean,
        "calculate_percentage_change": numerical_change,
        "generate_structured_claims": claim_handler,
    }


def reference(step_id, output_type, selection="first_result", selected_id=None):
    return OutputReference(
        step_id=step_id,
        output_type=output_type,
        selection=selection,
        selected_id=selected_id,
    )


def test_state_is_fresh_run_scoped_and_plan_immutable():
    first = mkstep(
        "mean", "calculate_mean", MeanInputs(values=(1.0, 3.0)), "numerical_result"
    )
    plan = mkplan(first)
    original = plan.model_dump(mode="python")
    state_a = initial_plan_execution_state(plan, run_id="run-a")
    state_b = initial_plan_execution_state(plan, run_id="run-b")
    assert state_a["run_id"] != state_b["run_id"]
    assert state_a["step_results"] is not state_b["step_results"]
    state_a["step_results"].clear()
    assert "mean" in state_b["step_results"]
    assert plan.model_dump(mode="python") == original


def test_dependent_numerical_execution_resolves_typed_output():
    mean = mkstep(
        "mean",
        "calculate_mean",
        MeanInputs(values=(70.0, 80.0, 90.0)),
        "numerical_result",
    )
    change = mkstep(
        "improvement",
        "calculate_percentage_change",
        PercentageChangeInputs(
            old_value=reference("mean", "numerical_result"), new_value=92.0
        ),
        "numerical_result",
        ("mean",),
    )
    result = ResearchPlanExecutor(base_handlers()).invoke(
        mkplan(mean, change), run_id="num-run"
    )
    assert result.status == "completed"
    assert result.dispatch_order == ("mean", "improvement")
    assert result.resources.handler_dispatches == 2
    assert result.step_results[0].status == "completed"
    assert result.step_results[1].status == "completed"
    assert result.output_summaries[0].numerical_value == 80.0
    assert result.output_summaries[1].numerical_value == 15.0
    # Inspect the serializable graph output state via the handler context in a
    # dedicated assertion: first output 80 is the exact old_value resolved.
    assert result.step_results[1].resources.model_invocations == 0


def test_reference_resolution_delivers_exact_mean_to_handler():
    observed = []

    def capture_change(step, inputs, context):
        observed.append(inputs.old_value)
        return numerical_change(step, inputs, context)

    mean = mkstep(
        "mean",
        "calculate_mean",
        MeanInputs(values=(70.0, 80.0, 90.0)),
        "numerical_result",
    )
    change = mkstep(
        "improvement",
        "calculate_percentage_change",
        PercentageChangeInputs(
            old_value=reference("mean", "numerical_result"), new_value=92.0
        ),
        "numerical_result",
        ("mean",),
    )
    result = ResearchPlanExecutor(
        {**base_handlers(), "calculate_percentage_change": capture_change}
    ).invoke(mkplan(mean, change))
    assert observed == [80.0]
    assert result.step_results[1].status == "completed"
    assert result.resolved_reference_uses[0].resolved_input_value == 80.0


def scholarly_plan():
    search = mkstep(
        "s",
        "search_scholarly_literature",
        SearchInputs(query="synthetic topic"),
        "candidate_sources",
    )
    inspect = mkstep(
        "i",
        "inspect_source",
        SourceInputs(source_id=reference("s", "candidate_sources")),
        "inspected_source",
        ("s",),
    )
    fetch = mkstep(
        "f",
        "retrieve_document",
        SourceInputs(source_id=reference("i", "inspected_source")),
        "extracted_document",
        ("i",),
    )
    inventory = mkstep(
        "l",
        "list_source_sections",
        ListSectionInputs(source_id=reference("f", "extracted_document")),
        "section_inventory",
        ("f",),
    )
    read = mkstep(
        "r",
        "read_source_sections",
        ReadSectionInputs(
            source_id=reference("f", "extracted_document"),
            section_ids=reference(
                "l", "section_inventory", "explicit_id", "pdf-page-1"
            ),
        ),
        "returned_passages",
        ("f", "l"),
    )
    claims = mkstep(
        "c",
        "generate_structured_claims",
        ClaimInputs(
            research_question="What is described?",
            evidence_ids=reference("r", "registered_evidence_ids"),
        ),
        "claim_generation_result",
        ("r",),
    )
    return mkplan(search, inspect, fetch, inventory, read, claims)


def test_linear_scholarly_workflow_keeps_extraction_and_page_read_separate():
    result = ResearchPlanExecutor(base_handlers()).invoke(scholarly_plan())
    assert result.status == "completed"
    assert result.dispatch_order == ("s", "i", "f", "l", "r", "c")
    assert result.step_results[2].output_type == "extracted_document"
    assert result.step_results[2].output_count == 1
    assert result.step_results[4].output_type == "returned_passages"
    assert result.step_results[4].output_references == (
        "passage:pdf-page-1",
        "evidence:pdf-page-1",
    )
    assert result.resources.model_invocations == 0


def test_extraction_without_page_read_is_not_a_read_completion():
    search = mkstep(
        "s",
        "search_scholarly_literature",
        SearchInputs(query="synthetic"),
        "candidate_sources",
    )
    inspect = mkstep(
        "i",
        "inspect_source",
        SourceInputs(source_id=reference("s", "candidate_sources")),
        "inspected_source",
        ("s",),
    )
    fetch = mkstep(
        "f",
        "retrieve_document",
        SourceInputs(source_id=reference("i", "inspected_source")),
        "extracted_document",
        ("i",),
    )
    plan = mkplan(search, inspect, fetch)
    result = ResearchPlanExecutor(base_handlers()).invoke(plan)
    assert result.status == "completed"
    assert all(step.status == "completed" for step in result.step_results)
    assert "read_source_sections" not in [step.action for step in result.step_results]


def test_branching_and_convergence_execute_stably_after_both_branches():
    general = mkstep(
        "general",
        "search_general_information",
        SearchInputs(query="general"),
        "candidate_sources",
    )
    scholarly = mkstep(
        "scholarly",
        "search_scholarly_literature",
        SearchInputs(query="scholarly"),
        "candidate_sources",
    )
    inspect = mkstep(
        "converge",
        "inspect_source",
        SourceInputs(source_id=reference("scholarly", "candidate_sources")),
        "inspected_source",
        ("general", "scholarly"),
    )
    result = ResearchPlanExecutor(base_handlers()).invoke(
        mkplan(general, scholarly, inspect)
    )
    assert result.dispatch_order == ("general", "scholarly", "converge")
    assert result.status == "completed"
    assert result.resolved_reference_uses[0].selected_output_id == "scholarly:source-1"
    assert result.resolved_reference_uses[0].requested_selection == "first_result"


def test_expected_failure_blocks_dependent_branch_and_independent_branch_continues():
    s1 = mkstep(
        "s1",
        "search_general_information",
        SearchInputs(query="root"),
        "candidate_sources",
    )
    s2 = mkstep(
        "s2",
        "search_scholarly_literature",
        SearchInputs(query="fail"),
        "candidate_sources",
    )
    s3 = mkstep(
        "s3",
        "search_general_information",
        SearchInputs(query="independent"),
        "candidate_sources",
    )
    s4 = mkstep(
        "s4",
        "inspect_source",
        SourceInputs(source_id=reference("s2", "candidate_sources")),
        "inspected_source",
        ("s2",),
    )
    s5 = mkstep(
        "s5",
        "inspect_source",
        SourceInputs(source_id=reference("s3", "candidate_sources")),
        "inspected_source",
        ("s3", "s4"),
    )

    def fail(step, inputs, context):
        raise ExpectedActionFailure(
            "provider_unavailable", "synthetic expected failure", resources=ZERO_USAGE
        )

    handlers = {**base_handlers(), "search_scholarly_literature": fail}
    result = ResearchPlanExecutor(handlers).invoke(mkplan(s1, s2, s3, s4, s5))
    assert result.dispatch_order == ("s1", "s2", "s3")
    assert result.step_results[1].status == "failed"
    assert result.step_results[1].failure_category == "provider_unavailable"
    assert result.step_results[3].status == "blocked"
    assert result.step_results[4].status == "blocked"
    assert result.status == "failed"
    assert result.resources.handler_dispatches == 3


def test_empty_search_completes_but_blocks_reference_consumer():
    search = mkstep(
        "s",
        "search_general_information",
        SearchInputs(query="empty query fixture"),
        "candidate_sources",
    )
    inspect = mkstep(
        "i",
        "inspect_source",
        SourceInputs(source_id=reference("s", "candidate_sources")),
        "inspected_source",
        ("s",),
    )
    result = ResearchPlanExecutor(base_handlers()).invoke(mkplan(search, inspect))
    assert result.step_results[0].status == "completed"
    assert result.step_results[0].output_count == 0
    assert result.step_results[1].status == "blocked"
    assert "empty candidate_sources" in result.step_results[1].limitations[0]
    assert result.resources.handler_dispatches == 1


def test_unresolved_and_missing_explicit_selection_are_blocked_without_dispatch():
    search = mkstep(
        "s",
        "search_general_information",
        SearchInputs(query="two"),
        "candidate_sources",
    )
    unresolved = mkstep(
        "i",
        "inspect_source",
        SourceInputs(source_id=reference("s", "candidate_sources", "unresolved")),
        "inspected_source",
        ("s",),
    )
    result = ResearchPlanExecutor(base_handlers()).invoke(mkplan(search, unresolved))
    assert result.step_results[1].status == "blocked"
    assert result.unresolved_selections[0].consumer_step_id == "i"
    assert result.resources.handler_dispatches == 1

    absent = mkstep(
        "i",
        "inspect_source",
        SourceInputs(
            source_id=reference("s", "candidate_sources", "explicit_id", "missing")
        ),
        "inspected_source",
        ("s",),
    )
    result = ResearchPlanExecutor(base_handlers()).invoke(mkplan(search, absent))
    assert result.step_results[1].status == "blocked"
    assert "not present" in result.step_results[1].limitations[0]
    assert result.resources.handler_dispatches == 1


def test_document_identity_and_version_are_preserved_in_reference_context():
    observed = []
    handlers = base_handlers()

    def list_with_context(step, inputs, context):
        observed.extend(context.resolved_references)
        return list_handler(step, inputs, context)

    handlers["list_source_sections"] = list_with_context
    search = mkstep(
        "s",
        "search_scholarly_literature",
        SearchInputs(query="work"),
        "candidate_sources",
    )
    inspect = mkstep(
        "i",
        "inspect_source",
        SourceInputs(source_id=reference("s", "candidate_sources")),
        "inspected_source",
        ("s",),
    )
    fetch = mkstep(
        "f",
        "retrieve_document",
        SourceInputs(source_id=reference("i", "inspected_source")),
        "extracted_document",
        ("i",),
    )
    listing = mkstep(
        "l",
        "list_source_sections",
        ListSectionInputs(source_id=reference("f", "extracted_document")),
        "section_inventory",
        ("f",),
    )
    result = ResearchPlanExecutor(handlers).invoke(
        mkplan(search, inspect, fetch, listing)
    )
    assert result.status == "completed"
    assert observed[0].selected_output_id == "document:submitted-v1"
    assert observed[0].source_id == "s:source-1"
    assert observed[0].document_version_id == "submitted_manuscript"


def test_invalid_handler_output_fails_step_and_blocks_downstream():
    search = mkstep(
        "s", "search_general_information", SearchInputs(query="q"), "candidate_sources"
    )
    inspect = mkstep(
        "i",
        "inspect_source",
        SourceInputs(source_id=reference("s", "candidate_sources")),
        "inspected_source",
        ("s",),
    )

    def invalid(step, inputs, context):
        return ActionOutcome(
            output=CandidateSourcesOutput(
                output_type="candidate_sources", candidates=()
            )
        )

    result = ResearchPlanExecutor(
        {**base_handlers(), "inspect_source": invalid}
    ).invoke(mkplan(search, inspect))
    assert result.step_results[1].status == "failed"
    assert result.step_results[1].failure_category == "invalid_handler_output"
    assert result.step_results[1].output_type is None
    assert result.step_results[1].resources.model_invocations is None
    assert result.status == "failed"


def test_missing_handler_required_fails_without_counting_dispatch_optional_skips():
    search = mkstep(
        "s", "search_general_information", SearchInputs(query="q"), "candidate_sources"
    )
    optional = mkstep(
        "i",
        "inspect_source",
        SourceInputs(source_id="wiki:1"),
        "inspected_source",
        required=False,
    )
    result = ResearchPlanExecutor(
        {"search_general_information": search_handler}
    ).invoke(mkplan(search, optional))
    assert result.step_results[1].status == "skipped"
    assert result.resources.handler_dispatches == 1
    assert result.status == "partially_completed"

    required = mkstep(
        "i", "inspect_source", SourceInputs(source_id="wiki:1"), "inspected_source"
    )
    result = ResearchPlanExecutor(
        {"search_general_information": search_handler}
    ).invoke(mkplan(search, required))
    assert result.step_results[1].failure_category == "missing_handler"
    assert result.resources.handler_dispatches == 1
    assert result.status == "failed"


def test_optional_failure_does_not_fail_otherwise_completed_required_plan():
    required = mkstep(
        "required",
        "search_general_information",
        SearchInputs(query="ok"),
        "candidate_sources",
    )
    optional = mkstep(
        "optional",
        "search_scholarly_literature",
        SearchInputs(query="optional"),
        "candidate_sources",
        required=False,
    )

    def fail(step, inputs, context):
        raise ExpectedActionFailure(
            "optional_failure", "optional synthetic failure", resources=ZERO_USAGE
        )

    result = ResearchPlanExecutor(
        {
            "search_general_information": search_handler,
            "search_scholarly_literature": fail,
        }
    ).invoke(mkplan(required, optional))
    assert result.step_results[0].status == "completed"
    assert result.step_results[1].status == "failed"
    assert result.status == "partially_completed"


def test_failed_optional_dependency_does_not_satisfy_required_output_reference():
    optional = mkstep(
        "optional-search",
        "search_scholarly_literature",
        SearchInputs(query="optional"),
        "candidate_sources",
        required=False,
    )
    required_inspection = mkstep(
        "inspect",
        "inspect_source",
        SourceInputs(source_id=reference("optional-search", "candidate_sources")),
        "inspected_source",
        ("optional-search",),
    )

    def fail(step, inputs, context):
        raise ExpectedActionFailure(
            "optional_failure", "optional branch failed", resources=ZERO_USAGE
        )

    result = ResearchPlanExecutor(
        {"search_scholarly_literature": fail, "inspect_source": inspect_handler}
    ).invoke(mkplan(optional, required_inspection))
    assert result.step_results[0].status == "failed"
    assert result.step_results[1].status == "blocked"
    assert result.status == "blocked"
    assert result.resources.handler_dispatches == 1


def test_successful_empty_inventory_blocks_read_but_not_inventory_step():
    search = mkstep(
        "s", "search_scholarly_literature", SearchInputs(query="q"), "candidate_sources"
    )
    inspect = mkstep(
        "i",
        "inspect_source",
        SourceInputs(source_id=reference("s", "candidate_sources")),
        "inspected_source",
        ("s",),
    )
    listing = mkstep(
        "l",
        "list_source_sections",
        ListSectionInputs(source_id=reference("i", "inspected_source")),
        "section_inventory",
        ("i",),
    )
    read = mkstep(
        "r",
        "read_source_sections",
        ReadSectionInputs(
            source_id=reference("i", "inspected_source"),
            section_ids=reference("l", "section_inventory"),
        ),
        "returned_passages",
        ("i", "l"),
    )

    def empty_list(step, inputs, context):
        return ActionOutcome(
            output=SectionInventoryOutput(
                output_type="section_inventory", source_id=inputs.source_id, sections=()
            ),
            resources=ZERO_USAGE,
        )

    result = ResearchPlanExecutor(
        {**base_handlers(), "list_source_sections": empty_list}
    ).invoke(mkplan(search, inspect, listing, read))
    assert result.step_results[2].status == "completed"
    assert result.step_results[2].output_count == 0
    assert result.step_results[3].status == "blocked"
    assert result.resources.handler_dispatches == 3


def test_known_resource_aggregation_and_unknown_preservation():
    first = mkstep(
        "one",
        "search_general_information",
        SearchInputs(query="one"),
        "candidate_sources",
    )
    second = mkstep(
        "two",
        "search_general_information",
        SearchInputs(query="two"),
        "candidate_sources",
    )

    def measured(step, inputs, context):
        return ActionOutcome(
            output=CandidateSourcesOutput(
                output_type="candidate_sources", candidates=()
            ),
            resources=StepResourceMeasurements(
                model_invocations=0,
                tool_requests=0,
                http_requests=0,
                input_tokens=7,
                output_tokens=3,
                elapsed_ms=0,
            ),
        )

    measured_result = ResearchPlanExecutor(
        {"search_general_information": measured}
    ).invoke(mkplan(first, second))
    assert measured_result.resources.input_tokens == 14
    assert measured_result.resources.output_tokens == 6
    assert measured_result.resources.model_invocations == 0

    def unknown(step, inputs, context):
        return ActionOutcome(
            output=CandidateSourcesOutput(
                output_type="candidate_sources", candidates=()
            ),
            resources=StepResourceMeasurements(
                model_invocations=0, input_tokens=None, output_tokens=None
            ),
        )

    unknown_result = ResearchPlanExecutor(
        {"search_general_information": unknown}
    ).invoke(mkplan(first))
    assert unknown_result.resources.model_invocations == 0
    assert unknown_result.resources.input_tokens is None
    assert unknown_result.resources.output_tokens is None


def test_unassessed_relationships_and_technical_completion_are_explicit():
    claim = mkstep(
        "claims",
        "generate_structured_claims",
        ClaimInputs(research_question="q", evidence_ids=("ev:1",)),
        "claim_generation_result",
    )
    result = ResearchPlanExecutor({"generate_structured_claims": claim_handler}).invoke(
        mkplan(claim)
    )
    assert result.status == "completed"
    assert result.scientific_validity == "not_assessed"
    # A completed call with zero claims remains distinguishable from failure.
    assert result.step_results[0].output_count == 0
    assert result.output_summaries[0].output_type == "claim_generation_result"


def test_registry_rejects_unknown_or_noncallable_handlers():
    with pytest.raises(ValueError, match="unknown action handler keys"):
        ResearchPlanExecutor({"not_an_action": search_handler})
    with pytest.raises(TypeError, match="must be callable"):
        ResearchPlanExecutor({"search_general_information": object()})


def test_budget_counts_dispatched_failures_but_not_blocked_and_preserves_pending():
    a = mkstep(
        "a", "search_general_information", SearchInputs(query="a"), "candidate_sources"
    )
    b = mkstep(
        "b", "search_general_information", SearchInputs(query="b"), "candidate_sources"
    )
    c = mkstep(
        "c", "search_general_information", SearchInputs(query="c"), "candidate_sources"
    )
    result = ResearchPlanExecutor(
        base_handlers(), budget=PlanExecutionBudget(max_attempted_actions=2)
    ).invoke(mkplan(a, b, c))
    assert result.dispatch_order == ("a", "b")
    assert result.resources.handler_dispatches == 2
    assert result.status == "budget_exhausted"
    assert result.budget_stopped_step_ids == ("c",)
    assert result.step_results[2].status == "pending"
    with pytest.raises(ValidationError):
        PlanExecutionBudget(max_attempted_actions=True)
    with pytest.raises(ValidationError):
        PlanExecutionBudget(max_attempted_actions=0)


def test_expected_failure_consumes_budget_and_missing_usage_remains_unknown():
    a = mkstep(
        "a", "search_general_information", SearchInputs(query="a"), "candidate_sources"
    )
    b = mkstep(
        "b", "search_general_information", SearchInputs(query="b"), "candidate_sources"
    )

    def fail(step, inputs, context):
        raise ExpectedActionFailure("synthetic", "expected")

    result = ResearchPlanExecutor(
        {"search_general_information": fail},
        budget=PlanExecutionBudget(max_attempted_actions=1),
    ).invoke(mkplan(a, b))
    assert result.resources.handler_dispatches == 1
    assert result.step_results[0].status == "failed"
    assert (
        result.status == "budget_exhausted"
    )  # budget stop takes precedence when work remains
    assert result.resources.input_tokens is None
    assert result.step_results[1].status == "pending"


def test_unexpected_programming_error_propagates():
    step = mkstep(
        "s", "search_general_information", SearchInputs(query="q"), "candidate_sources"
    )

    def broken(step, inputs, context):
        raise RuntimeError("programming defect")

    with pytest.raises(RuntimeError, match="programming defect"):
        ResearchPlanExecutor({"search_general_information": broken}).invoke(
            mkplan(step)
        )


def test_result_serialization_empty_claims_and_per_run_isolation():
    claim = mkstep(
        "claims",
        "generate_structured_claims",
        ClaimInputs(research_question="question", evidence_ids=("evidence:1",)),
        "claim_generation_result",
    )
    plan = mkplan(claim)
    executor = ResearchPlanExecutor({"generate_structured_claims": claim_handler})
    before = deepcopy(plan.model_dump(mode="python"))
    one = executor.invoke(plan, run_id="run-one")
    two = executor.invoke(plan, run_id="run-two")
    assert one.step_results[0].status == "completed"
    assert one.step_results[0].output_count == 0
    assert one.status == "completed"  # technical completion is not scientific validity
    assert one.run_id != two.run_id
    assert one.resources.handler_dispatches == two.resources.handler_dispatches == 1
    assert plan.model_dump(mode="python") == before
    assert type(one).model_validate_json(one.model_dump_json()) == one


def test_streaming_exposes_selection_resolution_dispatch_and_final_status():
    search = mkstep(
        "s", "search_general_information", SearchInputs(query="q"), "candidate_sources"
    )
    inspect = mkstep(
        "i",
        "inspect_source",
        SourceInputs(source_id=reference("s", "candidate_sources")),
        "inspected_source",
        ("s",),
    )
    chunks = list(
        ResearchPlanExecutor(base_handlers()).stream(
            mkplan(search, inspect), run_id="stream-run"
        )
    )
    node_names = [next(iter(chunk)) for chunk in chunks]
    assert "select_step" in node_names
    assert "resolve_inputs" in node_names
    assert "admit_action" in node_names
    assert "dispatch_action" in node_names
    assert "finalise" in node_names
    details = [
        event.detail
        for chunk in chunks
        for update in chunk.values()
        for event in update.get("history", [])
        if hasattr(event, "detail")
    ]
    assert any("Selected first ready" in (detail or "") for detail in details)
