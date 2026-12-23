import json

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import RunnableLambda

from aion.plan_compilation import (
    CompactExecutablePlanProposal,
    CompactPlanStep,
    ExecutablePlanProposal,
    ObjectiveCoverage,
    compile_compact_executable_plan,
    compile_executable_plan,
    compiler_context,
    create_compact_plan_compilation_chain,
    translate_compact_proposal,
    validate_proposal,
)
from aion.planned_research import PlannedResearchRuntime
from aion.research_plans import (
    ExecutableResearchPlan,
    ExecutableStep,
    MeanInputs,
    OutputReference,
    PercentageChangeInputs,
)
from aion.retrieval.documents import SourceReference
from aion.schemas import QuestionAnalysis


def analysis(intent="investigation", evidence=True):
    return QuestionAnalysis(
        topic="synthetic topic",
        intent=intent,
        complexity="low",
        requires_external_evidence=evidence,
        rationale="Scripted fixture.",
    )


def step(step_id, action, inputs, output, dependencies=()):
    return ExecutableStep(
        step_id=step_id,
        action=action,
        description=f"Synthetic {action}",
        inputs=inputs,
        expected_output_type=output,
        dependencies=dependencies,
    )


def numeric_plan():
    return ExecutableResearchPlan(
        plan_id="compiled-numeric",
        objective="Calculate mean and percentage change.",
        steps=(
            step(
                "mean",
                "calculate_mean",
                MeanInputs(values=(70, 80, 90)),
                "numerical_result",
            ),
            step(
                "change",
                "calculate_percentage_change",
                PercentageChangeInputs(
                    old_value=OutputReference(
                        step_id="mean",
                        output_type="numerical_result",
                        selection="first_result",
                    ),
                    new_value=92,
                ),
                "numerical_result",
                ("mean",),
            ),
        ),
    )


def test_compiler_validates_canonical_dependency_plan():
    plan = numeric_plan()
    proposal = ExecutablePlanProposal(
        plan=plan,
        coverage=(
            ObjectiveCoverage(
                objective="Calculate mean then change",
                status="proposed",
                step_ids=("mean", "change"),
            ),
        ),
    )
    validated, diagnostics, status = validate_proposal(
        proposal, question="Calculate values"
    )
    assert validated == plan
    assert diagnostics == ()
    assert status == "valid"
    assert validated.execution_order() == ("mean", "change")


def test_compiler_rejects_invented_literal_source_identifier():
    from aion.research_plans import SourceInputs

    plan = ExecutableResearchPlan(
        plan_id="invented-source",
        objective="Inspect source",
        steps=(
            step(
                "inspect",
                "inspect_source",
                SourceInputs(source_id="openalex:W999"),
                "inspected_source",
            ),
        ),
    )
    validated, diagnostics, status = validate_proposal(
        ExecutablePlanProposal(plan=plan), question="Inspect source"
    )
    assert validated is None
    assert status == "invalid"
    assert "unsupplied literal" in diagnostics[0]


def test_compiler_preserves_unsupported_objective_in_partial_plan():
    proposal = ExecutablePlanProposal(
        plan=numeric_plan(),
        unsupported_objectives=("Perform a meta-analysis",),
        limitations=("No meta-analysis capability is available.",),
    )
    plan, _, status = validate_proposal(proposal, question="Calculate and meta-analyse")
    assert plan is not None
    assert status == "partial"


def test_compiler_chain_receives_explicit_capability_and_source_context():
    seen = {}

    def compile_input(payload):
        seen.update(payload)
        return {"parsed": ExecutablePlanProposal(no_plan_reason="Unsupported fixture.")}

    result = compile_executable_plan(
        RunnableLambda(compile_input),
        question="Need unsupported computation",
        classification=analysis(),
    )
    assert result.status == "unsupported"
    assert "context" in seen
    assert "statistical_meta_analysis" in seen["context"]


def test_json_aware_boundary_accepts_array_backed_canonical_numeric_plan():
    """JSON arrays validate as tuples only through Pydantic's JSON path."""
    proposal = ExecutablePlanProposal(plan=numeric_plan())
    visible_json = proposal.model_dump_json()
    with pytest.raises(OutputParserException) as parser_failure:
        PydanticOutputParser(pydantic_object=ExecutablePlanProposal).parse(visible_json)
    response = {
        "raw": AIMessage(
            content=visible_json,
            response_metadata={
                "done_reason": "stop",
                "eval_count": 17,
                "authorization": "must-not-be-captured",
            },
        ),
        "parsed": None,
        "parsing_error": parser_failure.value,
    }
    result = compile_executable_plan(
        RunnableLambda(lambda _: response),
        question="Calculate mean then percentage change",
        classification=analysis("calculation", False),
    )
    assert result.status == "valid"
    assert result.validated_plan.execution_order() == ("mean", "change")
    assert result.diagnostics == (
        "Parsed from visible JSON using JSON-aware Pydantic validation.",
    )
    assert result.completion_metadata == {"done_reason": "stop", "eval_count": 17}
    assert result.visible_output_truncated is False


def test_json_aware_boundary_accepts_array_backed_research_plan():
    from aion.research_plans import SearchInputs, SourceInputs

    plan = ExecutableResearchPlan(
        plan_id="array-research",
        objective="Find then inspect a scholarly source.",
        steps=(
            step(
                "search",
                "search_scholarly_literature",
                SearchInputs(query="synthetic topic"),
                "candidate_sources",
            ),
            step(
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
                ("search",),
            ),
        ),
    )
    proposal = ExecutablePlanProposal(plan=plan)
    result = compile_executable_plan(
        RunnableLambda(
            lambda _: {
                "raw": AIMessage(content=proposal.model_dump_json()),
                "parsed": None,
                "parsing_error": ValueError("tuple conversion failure"),
            }
        ),
        question="Search and inspect a scholarly source",
        classification=analysis(),
    )
    assert result.status == "valid"
    assert result.validated_plan.execution_order() == ("search", "inspect")


def test_json_aware_boundary_keeps_invalid_dependency_rejected():
    proposal = ExecutablePlanProposal(plan=numeric_plan()).model_dump(mode="json")
    proposal["plan"]["steps"][1]["dependencies"] = ["missing"]
    response = {
        "raw": AIMessage(content=json.dumps(proposal)),
        "parsed": None,
        "parsing_error": ValueError("tuple conversion failure"),
    }
    result = compile_executable_plan(
        RunnableLambda(lambda _: response),
        question="Calculate values",
        classification=analysis("calculation", False),
    )
    assert result.status == "model_schema_invalid"
    assert result.validated_plan is None


def test_json_aware_boundary_still_rejects_invented_source_and_bad_arguments():
    from aion.research_plans import SourceInputs

    invented = ExecutablePlanProposal(
        plan=ExecutableResearchPlan(
            plan_id="invented-source-json",
            objective="Inspect a source.",
            steps=(
                step(
                    "inspect",
                    "inspect_source",
                    SourceInputs(source_id="openalex:W999"),
                    "inspected_source",
                ),
            ),
        )
    )
    raw_response = lambda text: {
        "raw": AIMessage(content=text),
        "parsed": None,
        "parsing_error": ValueError("tuple conversion failure"),
    }
    result = compile_executable_plan(
        RunnableLambda(lambda _: raw_response(invented.model_dump_json())),
        question="Inspect source",
        classification=analysis(),
    )
    assert result.status == "canonical_validation_failed"
    assert any("unsupplied literal" in item for item in result.diagnostics)

    invalid_args = ExecutablePlanProposal(plan=numeric_plan()).model_dump(mode="json")
    invalid_args["plan"]["steps"][0]["inputs"]["values"] = "not-a-list"
    malformed = compile_executable_plan(
        RunnableLambda(lambda _: raw_response(json.dumps(invalid_args))),
        question="Calculate values",
        classification=analysis("calculation", False),
    )
    assert malformed.status == "model_schema_invalid"
    assert malformed.validated_plan is None


def test_json_aware_boundary_rejects_unsupported_action():
    from aion.research_plans import SearchInputs

    proposal = ExecutablePlanProposal(
        plan=ExecutableResearchPlan(
            plan_id="unsupported-action-json",
            objective="Unsupported action must not execute.",
            steps=(
                step(
                    "search",
                    "search_general_information",
                    SearchInputs(query="synthetic"),
                    "candidate_sources",
                ),
            ),
        )
    ).model_dump(mode="json")
    proposal["plan"]["steps"][0]["action"] = "statistical_meta_analysis"
    response = {
        "raw": AIMessage(content=json.dumps(proposal)),
        "parsed": None,
        "parsing_error": ValueError("tuple conversion failure"),
    }
    result = compile_executable_plan(
        RunnableLambda(lambda _: response),
        question="Perform a meta-analysis",
        classification=analysis(),
    )
    assert result.status == "model_schema_invalid"
    assert result.validated_plan is None


def test_direct_route_skips_planning_and_compilation():
    calls = []
    classification = RunnableLambda(
        lambda _: {"parsed": analysis("explanation", False)}
    )
    direct = RunnableLambda(
        lambda _: AIMessage(
            content="Overfitting is fitting noise; it generalizes poorly."
        )
    )
    planning = RunnableLambda(lambda _: calls.append("planning"))
    compiler = RunnableLambda(lambda _: calls.append("compiler"))
    with PlannedResearchRuntime(
        classification_chain=classification,
        direct_chain=direct,
        planning_chain=planning,
        compiler_chain=compiler,
        run_id="direct-test",
    ) as workflow:
        result = workflow.invoke("Explain overfitting")
    assert result.status == "direct_completed"
    assert result.route == "direct"
    assert result.direct_answer.startswith("Overfitting")
    assert result.stage_invocations["classification"] == 1
    assert result.stage_invocations["direct_answer"] == 1
    assert result.stage_invocations["compilation"] == 0
    assert result.stage_invocations["high_level_planning"] == 0
    assert not result.evidence_ledger.evidence
    assert result.source_workspace_summary["run_id"] == result.run_id
    assert calls == []


def test_explicit_search_requirement_overrides_false_direct_classification():
    from aion.schemas import ResearchPlan, ResearchStep

    captured = {}
    classification = RunnableLambda(
        lambda _: {
            "parsed": analysis("explanation", False).model_copy(
                update={"intent": "explanation"}
            )
        }
    )
    plan = ResearchPlan(
        objective="Find information.",
        research_questions=["What sources are available?"],
        steps=[
            ResearchStep(
                action="retrieve",
                description="Search for sources",
                expected_output="Sources",
            )
        ],
        evidence_requirements=[],
        limitations=[],
    )

    def compile_plan(payload):
        captured["compiler"] = payload
        return {
            "parsed": ExecutablePlanProposal(
                no_plan_reason="Scripted test stops before execution."
            )
        }

    # The planning runnable returns a parsed plan while also recording inputs.
    planning = RunnableLambda(
        lambda payload: (
            captured.setdefault("planning", payload),
            {"parsed": plan},
        )[1]
    )
    with PlannedResearchRuntime(
        classification_chain=classification,
        planning_chain=planning,
        compiler_chain=RunnableLambda(compile_plan),
        run_id="routing-guard-test",
    ) as workflow:
        result = workflow.invoke(
            "Search Wikipedia and scholarly literature for sources about reinforcement learning."
        )
    assert result.classification.requires_external_evidence is False
    assert result.route == "research"
    assert result.status == "unsupported"
    assert result.routing_override is not None
    assert '"requires_external_evidence":true' in captured["compiler"]["context"]


def test_explicit_source_inspection_requirement_is_detected_narrowly():
    from aion.planned_research import _has_explicit_research_requirement

    assert _has_explicit_research_requirement("Inspect the supplied publication.")
    assert _has_explicit_research_requirement("Read the PDF page and cite it.")
    assert not _has_explicit_research_requirement("Explain reinforcement learning.")


def test_numerical_route_executes_model_compiled_dependency_plan():
    plan = numeric_plan()
    classification = RunnableLambda(
        lambda _: {"parsed": analysis("calculation", False)}
    )
    compiler = RunnableLambda(lambda _: {"parsed": ExecutablePlanProposal(plan=plan)})
    with PlannedResearchRuntime(
        classification_chain=classification,
        compiler_chain=compiler,
        run_id="numeric-workflow-test",
    ) as workflow:
        result = workflow.invoke("Calculate mean then percent change")
    assert result.status == "executed"
    assert result.execution.execution.dispatch_order == ("mean", "change")
    assert result.execution.execution.output_summaries[0].numerical_value == 80
    assert result.execution.execution.output_summaries[1].numerical_value == 15
    assert result.stage_invocations["classification"] == 1
    assert result.stage_invocations["compilation"] == 1


def test_unsupported_research_route_skips_execution():
    classification = RunnableLambda(lambda _: {"parsed": analysis()})
    planning = RunnableLambda(lambda _: {"parsed": None})
    compiler = RunnableLambda(
        lambda _: {
            "parsed": ExecutablePlanProposal(no_plan_reason="No supported action.")
        }
    )
    with PlannedResearchRuntime(
        classification_chain=classification,
        planning_chain=planning,
        compiler_chain=compiler,
        run_id="unsupported-test",
    ) as workflow:
        result = workflow.invoke("Do unsupported task")
    assert result.status == "unsupported"
    assert result.execution is None


def compact_step(step_id, action, args, description=None):
    return CompactPlanStep(
        step_id=step_id,
        action=action,
        description=description or f"Perform {action}",
        args=args,
    )


def test_compact_numeric_translation_derives_typed_dependency():
    proposal = CompactExecutablePlanProposal(
        status="executable",
        objective="Calculate mean then relative change.",
        steps=(
            compact_step("mean", "calculate_mean", {"values": [70, 80, 90]}),
            compact_step(
                "change",
                "calculate_percentage_change",
                {"old_value": {"$ref": "mean.first"}, "new_value": 92},
            ),
        ),
    )
    plan, diagnostics, status = translate_compact_proposal(
        proposal, question="Calculate"
    )
    assert status == "valid"
    assert diagnostics == ()
    assert plan is not None
    assert plan.execution_order() == ("mean", "change")
    assert plan.steps[1].dependencies == ("mean",)
    assert plan.steps[1].inputs.old_value.output_type == "numerical_result"


def test_compact_json_arrays_translate_into_canonical_tuple_inputs():
    compact_json = json.dumps(
        {
            "status": "executable",
            "objective": "Calculate a synthetic mean.",
            "steps": [
                {
                    "step_id": "mean",
                    "action": "calculate_mean",
                    "description": "Calculate the mean.",
                    "args": {"values": [70, 80, 90]},
                }
            ],
        }
    )
    compact = CompactExecutablePlanProposal.model_validate_json(compact_json)
    plan, diagnostics, status = translate_compact_proposal(
        compact,
        question="Calculate a mean",
    )
    assert status == "valid"
    assert diagnostics == ()
    assert plan is not None
    assert plan.steps[0].inputs.values == (70, 80, 90)


def test_compact_pdf_plan_preserves_distinct_acquire_inventory_and_page_read():
    proposal = CompactExecutablePlanProposal(
        status="executable",
        steps=(
            compact_step(
                "inspect", "inspect_source", {"source_id": "openalex:W3013550390"}
            ),
            compact_step(
                "pdf", "retrieve_document", {"source_id": {"$ref": "inspect.first"}}
            ),
            compact_step(
                "pages",
                "list_source_sections",
                {"source_id": {"$ref": "pdf.first"}, "offset": 1},
            ),
            compact_step(
                "read",
                "read_source_sections",
                {
                    "source_id": {"$ref": "pdf.first"},
                    "section_ids": {"$ref": "pages.first"},
                },
            ),
        ),
    )
    source = SourceReference(
        provider="openalex",
        provider_source_id="W3013550390",
        title="Synthetic",
        canonical_url="https://openalex.org/W3013550390",
    )
    plan, _, status = translate_compact_proposal(
        proposal, question="Read a PDF page", known_sources=(source,)
    )
    assert status == "valid"
    assert plan is not None
    assert [step.action for step in plan.steps] == [
        "inspect_source",
        "retrieve_document",
        "list_source_sections",
        "read_source_sections",
    ]
    assert plan.steps[-1].inputs.section_ids.output_type == "section_inventory"
    assert plan.steps[-1].dependencies == ("pdf", "pages")


def test_compact_branching_claim_plan_preserves_all_evidence_references():
    proposal = CompactExecutablePlanProposal(
        status="executable",
        steps=(
            compact_step("s1", "search_general_information", {"query": "topic"}),
            compact_step("i1", "inspect_source", {"source_id": {"$ref": "s1.first"}}),
            compact_step(
                "l1", "list_source_sections", {"source_id": {"$ref": "i1.first"}}
            ),
            compact_step(
                "r1",
                "read_source_sections",
                {
                    "source_id": {"$ref": "i1.first"},
                    "section_ids": {"$ref": "l1.first"},
                },
            ),
            compact_step("s2", "search_scholarly_literature", {"query": "study"}),
            compact_step("i2", "inspect_source", {"source_id": {"$ref": "s2.first"}}),
            compact_step(
                "l2", "list_source_sections", {"source_id": {"$ref": "i2.first"}}
            ),
            compact_step(
                "r2",
                "read_source_sections",
                {
                    "source_id": {"$ref": "i2.first"},
                    "section_ids": {"$ref": "l2.first"},
                },
            ),
            compact_step(
                "claims",
                "generate_structured_claims",
                {
                    "research_question": "topic",
                    "evidence_ids": [{"$ref": "r1.all"}, {"$ref": "r2.all"}],
                },
            ),
        ),
    )
    plan, diagnostics, status = translate_compact_proposal(proposal, question="topic")
    assert status == "valid", diagnostics
    assert plan is not None
    assert plan.steps[-1].dependencies == ("r1", "r2")
    assert (
        plan.steps[-1].inputs.evidence_ids[0].output_type == "registered_evidence_ids"
    )


def test_compact_translator_rejects_unknown_refs_literals_cycles_and_bad_args():
    bad_source = CompactExecutablePlanProposal(
        status="executable",
        steps=(
            compact_step(
                "inspect", "inspect_source", {"source_id": "openalex:made-up"}
            ),
        ),
    )
    plan, diagnostics, status = translate_compact_proposal(
        bad_source, question="Inspect"
    )
    assert plan is None and status == "canonical_validation_failed"
    assert "unsupplied literal" in diagnostics[0]

    unknown_ref = CompactExecutablePlanProposal(
        status="executable",
        steps=(
            compact_step(
                "inspect", "inspect_source", {"source_id": {"$ref": "missing.first"}}
            ),
        ),
    )
    assert (
        translate_compact_proposal(unknown_ref, question="Inspect")[2]
        == "translation_failed"
    )

    bad_selection = CompactExecutablePlanProposal(
        status="executable",
        steps=(
            compact_step(
                "inspect", "inspect_source", {"source_id": {"$ref": "s.unsupported"}}
            ),
            compact_step("s", "search_general_information", {"query": "x"}),
        ),
    )
    assert (
        translate_compact_proposal(bad_selection, question="Inspect")[2]
        == "translation_failed"
    )

    missing_args = CompactExecutablePlanProposal(
        status="executable",
        steps=(compact_step("search", "search_general_information", {}),),
    )
    assert (
        translate_compact_proposal(missing_args, question="Search")[2]
        == "translation_failed"
    )

    cycle = CompactExecutablePlanProposal(
        status="executable",
        steps=(
            compact_step(
                "a",
                "calculate_percentage_change",
                {"old_value": {"$ref": "b.first"}, "new_value": 1},
            ),
            compact_step(
                "b",
                "calculate_percentage_change",
                {"old_value": {"$ref": "a.first"}, "new_value": 2},
            ),
        ),
    )
    assert (
        translate_compact_proposal(cycle, question="Cycle")[2] == "translation_failed"
    )


def test_compact_compile_captures_visible_output_and_schema_sizes():
    payload = CompactExecutablePlanProposal(
        status="executable",
        steps=(compact_step("mean", "calculate_mean", {"values": [1, 2]}),),
    )
    raw = AIMessage(
        content=payload.model_dump_json(),
        usage_metadata={"input_tokens": 9, "output_tokens": 12, "total_tokens": 21},
    )
    response = {"raw": raw, "parsed": payload, "parsing_error": None}
    model = type(
        "ScriptedStructuredModel",
        (),
        {
            "with_structured_output": lambda self, *_args, **_kwargs: RunnableLambda(
                lambda _: response
            )
        },
    )()
    chain = create_compact_plan_compilation_chain(model)
    result = compile_compact_executable_plan(
        chain, question="Compute mean", classification=analysis("calculation", False)
    )
    assert result.status == "valid"
    assert result.model_visible_output == payload.model_dump_json()
    assert result.prompt_characters and result.schema_characters
    assert result.input_tokens == 9 and result.output_tokens == 12


def test_compact_invalid_workflow_does_not_dispatch_actions():
    proposal = CompactExecutablePlanProposal(
        status="executable",
        steps=(
            compact_step(
                "inspect", "inspect_source", {"source_id": "wikipedia:invented"}
            ),
        ),
    )
    classification = RunnableLambda(lambda _: {"parsed": analysis()})
    planning = RunnableLambda(lambda _: {"parsed": None})
    compiler = RunnableLambda(lambda _: {"parsed": proposal})
    with PlannedResearchRuntime(
        classification_chain=classification,
        planning_chain=planning,
        compiler_chain=compiler,
        compiler_variant="compact",
        run_id="invalid-compact-test",
    ) as workflow:
        result = workflow.invoke("Inspect an invented source")
    assert result.status == "compilation_failed"
    assert result.execution is None
    assert result.compilation.status == "canonical_validation_failed"
    assert result.source_workspace_summary["counters"]["sources"] == 0


def test_compact_capability_context_is_smaller_than_canonical_schema_dump():
    from aion.plan_compilation import PlanCompilationLimits

    full = compiler_context("Question", analysis(), None, (), PlanCompilationLimits())
    compact = compiler_context(
        "Question", analysis(), None, (), PlanCompilationLimits(), compact=True
    )
    assert len(compact) < len(full)
    assert "calculate_percentage_change" in compact
    assert "registered_evidence_ids" in compact


def test_compile_failure_diagnostics_distinguish_missing_json_and_schema():
    from aion.plan_compilation import _failure_kind

    assert (
        _failure_kind(AIMessage(content=""), ValueError())[0]
        == "missing_visible_output"
    )
    assert (
        _failure_kind(AIMessage(content='{"broken":'), ValueError())[0]
        == "json_parse_failed"
    )
    assert (
        _failure_kind(AIMessage(content='{"valid":true}'), ValueError())[0]
        == "model_schema_invalid"
    )
