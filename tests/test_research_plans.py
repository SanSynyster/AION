import pytest
from pydantic import ValidationError

from aion.research_plans import (
    AccuracyInputs,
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
    StepExecutionResult,
    StepResourceMeasurements,
    assess_high_level_plan,
)
from aion.schemas import ResearchPlan, ResearchStep


def step(step_id, action, inputs, output, dependencies=(), **kwargs):
    return ExecutableStep(
        step_id=step_id,
        action=action,
        description=f"Perform {action}.",
        inputs=inputs,
        expected_output_type=output,
        dependencies=dependencies,
        **kwargs,
    )


def plan(*steps, **kwargs):
    return ExecutableResearchPlan(
        plan_id="plan-1",
        objective="Investigate a question.",
        steps=tuple(steps),
        **kwargs,
    )


def test_valid_linear_plan_and_explicit_typed_output_reference():
    mean = step(
        "mean", "calculate_mean", MeanInputs(values=(10.0, 20.0)), "numerical_result"
    )
    change = step(
        "change",
        "calculate_percentage_change",
        PercentageChangeInputs(
            old_value=OutputReference(
                step_id="mean", output_type="numerical_result", selection="first_result"
            ),
            new_value=30.0,
        ),
        "numerical_result",
        ("mean",),
    )
    executable = plan(change, mean)
    assert executable.execution_order() == ("mean", "change")
    assert executable.root_steps() == ("mean",)
    assert executable.ready_steps(set()) == ("mean",)
    assert executable.ready_steps({"mean"}) == ("change",)
    assert executable.dependencies_of("change") == ("mean",)


def test_branching_and_convergent_dependencies_have_stable_order():
    general = step(
        "general",
        "search_general_information",
        SearchInputs(query="topic"),
        "candidate_sources",
    )
    scholarly = step(
        "papers",
        "search_scholarly_literature",
        SearchInputs(query="topic study"),
        "candidate_sources",
    )
    inspect = step(
        "inspect",
        "inspect_source",
        SourceInputs(
            source_id=OutputReference(
                step_id="papers",
                output_type="candidate_sources",
                selection="first_result",
            )
        ),
        "inspected_source",
        ("papers", "general"),
    )
    listings = step(
        "list",
        "list_source_sections",
        ListSectionInputs(
            source_id=OutputReference(
                step_id="inspect",
                output_type="inspected_source",
                selection="first_result",
            )
        ),
        "section_inventory",
        ("inspect",),
    )
    executable = plan(general, scholarly, inspect, listings)
    assert executable.root_steps() == ("general", "papers")
    assert executable.execution_order() == ("general", "papers", "inspect", "list")
    assert executable.ready_steps(set()) == ("general", "papers")
    assert executable.ready_steps({"general", "papers"}) == ("inspect",)


def test_reference_selection_requires_explicit_id_only_for_explicit_mode():
    with pytest.raises(ValidationError, match="explicit_id selection"):
        OutputReference(
            step_id="s", output_type="candidate_sources", selection="explicit_id"
        )
    reference = OutputReference(
        step_id="s",
        output_type="candidate_sources",
        selection="explicit_id",
        selected_id="wiki:1",
    )
    assert reference.selected_id == "wiki:1"
    assert (
        OutputReference(
            step_id="s", output_type="candidate_sources", selection="unresolved"
        ).selection
        == "unresolved"
    )


@pytest.mark.parametrize(
    ("steps", "message"),
    [
        (
            (
                step(
                    "same",
                    "calculate_mean",
                    MeanInputs(values=(1.0,)),
                    "numerical_result",
                ),
            )
            * 2,
            "duplicate step identifier",
        ),
        (
            (
                step(
                    "a",
                    "calculate_mean",
                    MeanInputs(values=(1.0,)),
                    "numerical_result",
                    ("missing",),
                ),
            ),
            "unknown dependency",
        ),
        (
            (
                step(
                    "a",
                    "calculate_mean",
                    MeanInputs(values=(1.0,)),
                    "numerical_result",
                    ("a",),
                ),
            ),
            "depends on itself",
        ),
    ],
)
def test_invalid_step_identity_or_dependencies_rejected(steps, message):
    with pytest.raises(ValidationError, match=message):
        plan(*steps)


def test_cycle_rejected():
    one = step(
        "one",
        "calculate_percentage_change",
        PercentageChangeInputs(
            old_value=OutputReference(
                step_id="two", output_type="numerical_result", selection="first_result"
            ),
            new_value=1.0,
        ),
        "numerical_result",
        ("two",),
    )
    two = step(
        "two",
        "calculate_percentage_change",
        PercentageChangeInputs(
            old_value=OutputReference(
                step_id="one", output_type="numerical_result", selection="first_result"
            ),
            new_value=2.0,
        ),
        "numerical_result",
        ("one",),
    )
    with pytest.raises(ValidationError, match="circular step dependencies"):
        plan(one, two)


def test_reference_must_be_declared_and_output_input_compatible():
    search = step(
        "search",
        "search_scholarly_literature",
        SearchInputs(query="q"),
        "candidate_sources",
    )
    inspect = step(
        "inspect",
        "inspect_source",
        SourceInputs(
            source_id=OutputReference(
                step_id="search",
                output_type="candidate_sources",
                selection="first_result",
            )
        ),
        "inspected_source",
    )
    with pytest.raises(ValidationError, match="declared as a dependency"):
        plan(search, inspect)

    incompatible = step(
        "inspect",
        "inspect_source",
        SourceInputs(
            source_id=OutputReference(
                step_id="search",
                output_type="numerical_result",
                selection="first_result",
            )
        ),
        "inspected_source",
        ("search",),
    )
    with pytest.raises(ValidationError, match="cannot provide"):
        plan(search, incompatible)

    numerical = step(
        "mean", "calculate_mean", MeanInputs(values=(1.0,)), "numerical_result"
    )
    invalid_consumer = step(
        "read",
        "read_source_sections",
        ReadSectionInputs(
            source_id="wikipedia:1",
            section_ids=OutputReference(
                step_id="mean", output_type="numerical_result", selection="first_result"
            ),
        ),
        "returned_passages",
        ("mean",),
    )
    with pytest.raises(ValidationError, match="incompatible"):
        plan(numerical, invalid_consumer)


def test_read_and_claim_reference_types_cover_runtime_outputs():
    search = step(
        "s", "search_scholarly_literature", SearchInputs(query="q"), "candidate_sources"
    )
    inspect = step(
        "i",
        "inspect_source",
        SourceInputs(
            source_id=OutputReference(
                step_id="s", output_type="candidate_sources", selection="first_result"
            )
        ),
        "inspected_source",
        ("s",),
    )
    listing = step(
        "l",
        "list_source_sections",
        ListSectionInputs(
            source_id=OutputReference(
                step_id="i", output_type="inspected_source", selection="first_result"
            )
        ),
        "section_inventory",
        ("i",),
    )
    read = step(
        "r",
        "read_source_sections",
        ReadSectionInputs(
            source_id=OutputReference(
                step_id="i", output_type="inspected_source", selection="first_result"
            ),
            section_ids=OutputReference(
                step_id="l", output_type="section_inventory", selection="first_result"
            ),
        ),
        "returned_passages",
        ("i", "l"),
    )
    claims = step(
        "c",
        "generate_structured_claims",
        ClaimInputs(
            research_question="What does the source report?",
            evidence_ids=OutputReference(
                step_id="r",
                output_type="registered_evidence_ids",
                selection="first_result",
            ),
        ),
        "claim_generation_result",
        ("r",),
    )
    assert plan(search, inspect, listing, read, claims).execution_order() == (
        "s",
        "i",
        "l",
        "r",
        "c",
    )


def test_invalid_action_inputs_limits_and_expected_outputs_rejected():
    with pytest.raises(ValidationError):
        SearchInputs(query=" ")
    with pytest.raises(ValidationError):
        SearchInputs(query="q", limit=6)
    with pytest.raises(ValidationError):
        AccuracyInputs(correct_predictions=5, total_predictions=4)
    with pytest.raises(ValidationError):
        ReadSectionInputs(source_id="wiki:1", section_ids=())
    with pytest.raises(ValidationError):
        step("x", "calculate_mean", MeanInputs(values=(1.0,)), "candidate_sources")
    with pytest.raises(ValidationError):
        ExecutableStep.model_validate(
            {
                "step_id": "x",
                "action": "verify",
                "description": "Verify facts.",
                "inputs": {},
                "expected_output_type": "claim_generation_result",
            }
        )


def test_plan_bounds_and_serialization_identity_is_not_run_identity():
    one = step(
        "one", "calculate_mean", MeanInputs(values=(2.0, 4.0)), "numerical_result"
    )
    executable = plan(one, limitations=("Synthetic contract example.",))
    decoded = ExecutableResearchPlan.model_validate_json(executable.model_dump_json())
    assert decoded == executable
    assert decoded.plan_id == "plan-1"
    assert not hasattr(decoded, "run_id")
    with pytest.raises(ValidationError):
        ExecutableResearchPlan(plan_id="p", objective="q", steps=())
    with pytest.raises(ValidationError):
        ExecutableResearchPlan(
            plan_id="p",
            objective="q",
            steps=tuple(
                step(
                    f"s{i}",
                    "calculate_mean",
                    MeanInputs(values=(1.0,)),
                    "numerical_result",
                )
                for i in range(13)
            ),
        )


def test_execution_result_represents_empty_output_and_separates_failures():
    empty_search = StepExecutionResult(
        step_id="search",
        action="search_general_information",
        status="completed",
        output_type="candidate_sources",
        output_count=0,
        limitations=("Search completed successfully with no candidates.",),
        run_id="run-1",
    )
    assert empty_search.output_count == 0
    assert "no candidates" in empty_search.limitations[0]
    failed = StepExecutionResult(
        step_id="read",
        action="read_source_sections",
        status="failed",
        failure_category="unknown_section",
    )
    blocked = StepExecutionResult(
        step_id="claims", action="generate_structured_claims", status="blocked"
    )
    assert failed.status == "failed" and blocked.status == "blocked"
    with pytest.raises(ValidationError):
        StepExecutionResult(step_id="x", action="inspect_source", status="failed")
    with pytest.raises(ValidationError):
        StepExecutionResult(
            step_id="x",
            action="inspect_source",
            status="completed",
            output_type="inspected_source",
            failure_category="failure",
        )
    assert StepResourceMeasurements(input_tokens=None).input_tokens is None


def test_high_level_planning_contract_remains_unchanged_and_assessment_is_cautious():
    old = ResearchPlan(
        objective="Investigate the topic.",
        research_questions=("What is known?",),
        steps=(
            ResearchStep(
                action="retrieve",
                description="Find material.",
                expected_output="Sources.",
            ),
            ResearchStep(
                action="verify",
                description="Check claims.",
                expected_output="Assessment.",
            ),
            ResearchStep(
                action="synthesise", description="Summarise.", expected_output="Report."
            ),
        ),
        evidence_requirements=(),
        limitations=(),
    )
    assessment = assess_high_level_plan(old)
    assert [x.assessment for x in assessment.capabilities] == [
        "requires_decomposition",
        "unsupported",
        "unsupported",
    ]
    restored = ResearchPlan.model_validate_json(old.model_dump_json())
    assert restored == old
