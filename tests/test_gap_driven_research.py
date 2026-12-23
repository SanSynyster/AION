import threading
import time

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from aion.gap_driven_research import (
    ApplicationResearchState,
    BudgetObservation,
    FollowupGap,
    FollowupProposal,
    FollowupProposalError,
    OperationObservation,
    ReadObservation,
    ResearchObjective,
    SearchObservation,
    SectionObservation,
    SourceObservation,
    UnresolvedRequirementObservation,
    _call_chain,
    build_followup_context,
    build_gap_inventory,
    create_gap_decision_chain,
    derive_application_gaps,
    invoke_gap_decision,
    validate_followup_proposal,
)


def objective(oid="o1", *, unsupported=False):
    return ResearchObjective(
        objective_id=oid,
        description=f"Investigate {oid}.",
        requested_dimensions=("accuracy", "efficiency"),
        unsupported=unsupported,
        unsupported_reason="Not implemented." if unsupported else None,
        provenance="explicit_user",
    )


def gap(
    oid="o1",
    category="missing_dimension",
    reason="Efficiency is missing.",
    *,
    provenance="model_assessed",
):
    return FollowupGap(
        gap_id=f"g-{category}-{oid}",
        objective_id=oid,
        category=category,
        reason=reason,
        priority="high",
        provenance=provenance,
    )


def state(**kwargs):
    defaults = {
        "research_question": "Compare accuracy and efficiency.",
        "objectives": (objective(),),
    }
    defaults.update(kwargs)
    return ApplicationResearchState(**defaults)


def context(current=None, *, gaps=None):
    current = current or state()
    inventory = build_gap_inventory(
        current,
        assessment_status="unavailable",
        assessment_limitation="No valid 60A assessment was supplied.",
    )
    if gaps:
        inventory = inventory.model_copy(
            update={
                "gaps": tuple(gaps),
                "assessment_status": "valid",
                "assessment_limitation": None,
            }
        )
    return build_followup_context(current, inventory)


def common(gaps, objective_ids=("o1",)):
    return {
        "objective_ids": list(objective_ids),
        "gap_ids": [item.gap_id for item in gaps],
        "rationale": "This action addresses the recorded evidence gap.",
        "expected_information_contribution": "May locate a reported efficiency measure.",
        "limitations": ["Search results do not establish scientific quality."],
    }


def test_application_observed_gaps_only_use_explicit_execution_facts():
    current = state(
        operations=(
            OperationObservation(
                operation="calculate_percentage_change",
                objective_id="o1",
                origin="explicit",
                supported=True,
                executed=False,
            ),
        ),
        searches=(
            SearchObservation(
                provider="openalex",
                query="x",
                result_count=0,
                succeeded=True,
                objective_id="o1",
            ),
        ),
        unresolved_requirements=(
            UnresolvedRequirementObservation(
                objective_id="o1", description="Required read operation is incomplete."
            ),
        ),
    )
    gaps = derive_application_gaps(current)
    assert {item.category for item in gaps} == {
        "operation_not_executed",
        "search_no_results",
        "requirement_unresolved",
    }
    assert all(item.provenance == "application_observed" for item in gaps)


def test_failed_search_and_failed_document_are_application_observed():
    current = state(
        searches=(
            SearchObservation(
                provider="wikipedia",
                query="x",
                result_count=0,
                succeeded=False,
                objective_id="o1",
            ),
        ),
        sources=(
            SourceObservation(
                source_alias="S1",
                source_id="wikipedia:1",
                provider="wikipedia",
                title="Fixture",
                objective_id="o1",
                inspected=True,
                document_required=True,
                document_failure="HTTP 404",
            ),
        ),
    )
    assert {item.category for item in derive_application_gaps(current)} == {
        "search_failed",
        "document_unavailable",
    }


def test_source_page_and_unregistered_evidence_gaps_are_explicit():
    source = SourceObservation(
        source_alias="S1",
        source_id="openalex:W1",
        provider="openalex",
        title="Fixture",
        objective_id="o1",
        inspected=True,
        document_retrieved=True,
        page_read_required=True,
        sections=(
            SectionObservation(
                section_alias="P1",
                section_id="page-1",
                content_type="document_text",
                page_number=1,
                read=False,
            ),
        ),
    )
    current = state(
        sources=(source,),
        evidence_required=True,
        evidence_required_objective_ids=("o1",),
    )
    assert {item.category for item in derive_application_gaps(current)} == {
        "required_page_not_read",
        "no_registered_passage",
    }


def test_invalid_assessment_keeps_observed_gaps_without_promoting_proposal():
    current = state(
        operations=(
            OperationObservation(
                operation="calculate_mean",
                objective_id="o1",
                origin="explicit",
                supported=True,
                executed=False,
            ),
        )
    )
    inventory = build_gap_inventory(
        current, assessment=None, assessment_status="invalid"
    )
    assert inventory.assessment_status == "invalid"
    assert "Semantic assessment is invalid" in inventory.assessment_limitation
    assert (
        len(inventory.gaps) == 1
        and inventory.gaps[0].provenance == "application_observed"
    )


def test_model_assessed_gap_is_retained_only_from_valid_assessment():
    current = state()
    inventory = build_gap_inventory(current, assessment_status="unavailable")
    inventory = inventory.model_copy(
        update={
            "gaps": (gap(),),
            "assessment_status": "valid",
            "assessment_limitation": None,
        }
    )
    context_value = build_followup_context(current, inventory)
    assert context_value.gaps[0].provenance == "model_assessed"


def test_cancelled_or_unavailable_assessment_is_not_promoted():
    current = state(
        unresolved_requirements=(
            UnresolvedRequirementObservation(
                objective_id="o1", description="Search operation did not run."
            ),
        )
    )
    for status in ("cancelled", "unavailable"):
        inventory = build_gap_inventory(current, assessment_status=status)
        assert all(item.provenance == "application_observed" for item in inventory.gaps)


def test_existing_potentially_relevant_section_suppresses_search_options():
    current = state(
        sources=(
            SourceObservation(
                source_alias="S1",
                source_id="openalex:W1",
                provider="openalex",
                title="Fixture",
                objective_id="o1",
                inspected=True,
                sections=(
                    SectionObservation(
                        section_alias="P2",
                        section_id="methods",
                        content_type="article_section",
                        read=False,
                        potentially_relevant=True,
                    ),
                ),
            ),
        )
    )
    ctx = context(current, gaps=(gap(category="methodological_information"),))
    assert ctx.available_actions == ("read_source_sections", "no_useful_action")


def test_grounded_read_section_proposal_resolves_actual_source_and_section():
    source = SourceObservation(
        source_alias="S1",
        source_id="openalex:W1",
        provider="openalex",
        title="Fixture",
        objective_id="o1",
        inspected=True,
        sections=(
            SectionObservation(
                section_alias="P2",
                section_id="methods",
                content_type="document_text",
                page_number=3,
                potentially_relevant=True,
            ),
        ),
    )
    current = state(sources=(source,))
    gaps = (gap(category="missing_dimension"),)
    ctx = context(current, gaps=gaps)
    proposal = FollowupProposal(
        action="read_source_sections",
        arguments={
            **common(gaps),
            "source_alias": "S1",
            "section_alias": "P2",
            "start_offset": 0,
            "max_characters": 1200,
        },
    )
    result = validate_followup_proposal(proposal, ctx, current)
    assert result.canonical_references == {
        "source_id": "openalex:W1",
        "section_id": "methods",
    }


def test_existing_uninspected_source_exposes_inspect_action():
    current = state(
        sources=(
            SourceObservation(
                source_alias="S1",
                source_id="wikipedia:1",
                provider="wikipedia",
                title="Fixture",
                objective_id="o1",
                inspected=False,
                inspection_required=True,
            ),
        )
    )
    ctx = context(
        current,
        gaps=(gap(category="source_not_inspected", provenance="application_observed"),),
    )
    assert "inspect_source" in ctx.available_actions
    assert "search_general_information" not in ctx.available_actions


def test_inspection_and_document_retrieval_require_actual_available_source_state():
    uninspected = SourceObservation(
        source_alias="S1",
        source_id="wikipedia:1",
        provider="wikipedia",
        title="Synthetic article",
        objective_id="o1",
        inspected=False,
        inspection_required=True,
    )
    inspect_state = state(sources=(uninspected,))
    inspect_gaps = derive_application_gaps(inspect_state)
    inspect_ctx = context(inspect_state, gaps=inspect_gaps)
    inspect = FollowupProposal(
        action="inspect_source",
        arguments={
            **common(inspect_gaps),
            "source_alias": "S1",
        },
    )
    assert (
        validate_followup_proposal(
            inspect, inspect_ctx, inspect_state
        ).canonical_references["source_id"]
        == "wikipedia:1"
    )

    available_document = uninspected.model_copy(
        update={
            "inspected": True,
            "inspection_required": False,
            "document_retrievable": True,
            "document_required": True,
        }
    )
    doc_state = state(sources=(available_document,))
    doc_gaps = derive_application_gaps(doc_state)
    doc_ctx = context(doc_state, gaps=doc_gaps)
    retrieval = FollowupProposal(
        action="retrieve_document",
        arguments={
            **common(doc_gaps),
            "source_alias": "S1",
        },
    )
    assert (
        validate_followup_proposal(retrieval, doc_ctx, doc_state).action
        == "retrieve_document"
    )


def test_general_search_query_is_required_and_provider_scoped():
    current = state()
    gaps = (gap(),)
    ctx = context(current, gaps=gaps)
    proposal = FollowupProposal(
        action="search_general_information",
        arguments={
            **common(gaps),
            "query": "process mining efficiency measurements",
        },
    )
    assert validate_followup_proposal(proposal, ctx, current).status == "proposed"


def test_calculate_mean_values_must_be_application_grounded():
    current = state(
        operations=(
            OperationObservation(
                operation="calculate_mean",
                objective_id="o1",
                origin="explicit",
                supported=True,
                executed=False,
            ),
        ),
        authorized_numeric_inputs=(2.0, 4.0, 6.0),
    )
    gaps = derive_application_gaps(current)
    ctx = context(current, gaps=gaps)
    proposal = FollowupProposal(
        action="calculate_mean",
        arguments={
            **common(gaps),
            "values": [2.0, 4.0, 6.0],
        },
    )
    assert validate_followup_proposal(proposal, ctx, current).action == "calculate_mean"
    fabricated = proposal.model_copy(
        update={"arguments": {**proposal.arguments, "values": [2.0, 4.0, 99.0]}}
    )
    with pytest.raises(FollowupProposalError, match="application-authorized"):
        validate_followup_proposal(fabricated, ctx, current)


def test_actual_numeric_dependency_is_required_for_percentage_change():
    current = state(
        operations=(
            OperationObservation(
                operation="calculate_percentage_change",
                objective_id="o1",
                origin="explicit",
                supported=True,
                executed=False,
            ),
        ),
        numeric_results={"N1": 80.0},
    )
    gaps = derive_application_gaps(current)
    ctx = context(current, gaps=gaps)
    proposal = FollowupProposal(
        action="calculate_percentage_change",
        arguments={
            **common(gaps),
            "old_value_alias": "N1",
            "new_value": 92.0,
        },
    )
    validated = validate_followup_proposal(proposal, ctx, current)
    assert validated.canonical_references["old_value"] == "80.0"
    fabricated = proposal.model_copy(
        update={"arguments": {**proposal.arguments, "old_value_alias": "N999"}}
    )
    with pytest.raises(FollowupProposalError, match="numerical dependency"):
        validate_followup_proposal(fabricated, ctx, current)


def test_invented_source_or_gap_reference_is_rejected():
    current = state()
    gaps = (gap(),)
    ctx = context(current, gaps=gaps)
    proposal = FollowupProposal(
        action="search_scholarly_literature",
        arguments={
            **common(gaps),
            "gap_ids": ["invented"],
            "query": "efficiency measurements",
        },
    )
    with pytest.raises(FollowupProposalError, match="unknown gap IDs"):
        validate_followup_proposal(proposal, ctx, current)


def test_missing_required_query_argument_is_rejected():
    current = state()
    gaps = (gap(),)
    ctx = context(current, gaps=gaps)
    proposal = FollowupProposal(
        action="search_scholarly_literature", arguments=common(gaps)
    )
    with pytest.raises(FollowupProposalError, match="required action arguments"):
        validate_followup_proposal(proposal, ctx, current)


def test_repeated_normalised_provider_query_is_redundant():
    current = state(
        searches=(
            SearchObservation(
                provider="openalex",
                query="Efficiency: Measurements",
                result_count=4,
                succeeded=True,
                objective_id="o1",
            ),
        )
    )
    gaps = (gap(),)
    ctx = context(current, gaps=gaps)
    proposal = FollowupProposal(
        action="search_scholarly_literature",
        arguments={
            **common(gaps),
            "query": " efficiency measurements! ",
        },
    )
    with pytest.raises(FollowupProposalError) as exc:
        validate_followup_proposal(proposal, ctx, current)
    assert exc.value.category == "redundant_action"


def test_distinct_targeted_query_is_allowed_after_broad_query():
    current = state(
        searches=(
            SearchObservation(
                provider="openalex",
                query="multi-agent systems",
                result_count=4,
                succeeded=True,
                objective_id="o1",
            ),
        )
    )
    gaps = (gap(),)
    ctx = context(current, gaps=gaps)
    proposal = FollowupProposal(
        action="search_scholarly_literature",
        arguments={
            **common(gaps),
            "query": "multi-agent versus single-agent computational efficiency measurements",
        },
    )
    assert validate_followup_proposal(proposal, ctx, current).status == "proposed"


def test_repeated_identical_passage_range_is_rejected_but_new_range_is_allowed():
    section = SectionObservation(
        section_alias="P1",
        section_id="methods",
        content_type="article_section",
        read=False,
        version_id="v1",
        character_count=1200,
        potentially_relevant=True,
    )
    source = SourceObservation(
        source_alias="S1",
        source_id="wikipedia:1",
        provider="wikipedia",
        title="Fixture",
        objective_id="o1",
        inspected=True,
        revision_id="v1",
        sections=(section,),
    )
    current = state(
        sources=(source,),
        read_history=(
            ReadObservation(
                source_id="wikipedia:1",
                section_id="methods",
                version_id="v1",
                start_offset=0,
                end_offset=500,
                succeeded=True,
            ),
        ),
    )
    gaps = (gap(),)
    ctx = context(current, gaps=gaps)
    args = {
        **common(gaps),
        "source_alias": "S1",
        "section_alias": "P1",
        "start_offset": 0,
        "max_characters": 500,
    }
    proposal = FollowupProposal(action="read_source_sections", arguments=args)
    with pytest.raises(FollowupProposalError, match="identical passage"):
        validate_followup_proposal(proposal, ctx, current)
    args["start_offset"] = 500
    proposal = FollowupProposal(action="read_source_sections", arguments=args)
    assert validate_followup_proposal(proposal, ctx, current).status == "proposed"


def test_repeated_successful_inspection_and_retrieval_are_rejected():
    source = SourceObservation(
        source_alias="S1",
        source_id="openalex:W1",
        provider="openalex",
        title="Fixture",
        objective_id="o1",
        inspected=True,
        document_retrievable=True,
        document_retrieved=True,
        document_version_id="v1",
    )
    current = state(sources=(source,))
    gaps = (gap(),)
    ctx = context(current, gaps=gaps)
    ctx = ctx.model_copy(
        update={
            "available_actions": (
                "inspect_source",
                "retrieve_document",
                *ctx.available_actions,
            )
        }
    )
    inspect = FollowupProposal(
        action="inspect_source", arguments={**common(gaps), "source_alias": "S1"}
    )
    with pytest.raises(FollowupProposalError, match="already inspected"):
        validate_followup_proposal(inspect, ctx, current)
    retrieval = FollowupProposal(
        action="retrieve_document", arguments={**common(gaps), "source_alias": "S1"}
    )
    with pytest.raises(FollowupProposalError, match="reusable document"):
        validate_followup_proposal(retrieval, ctx, current)


@pytest.mark.parametrize(
    "field", ["model_invocations_remaining", "action_dispatches_remaining"]
)
def test_budget_exhaustion_rejects_executable_proposal(field):
    values = {field: 0}
    current = state(
        budget=BudgetObservation(
            model_invocations_remaining=values.get("model_invocations_remaining", 2),
            action_dispatches_remaining=values.get("action_dispatches_remaining", 2),
            document_attempts_remaining=1,
        )
    )
    gaps = (gap(),)
    ctx = context(current, gaps=gaps)
    proposal = FollowupProposal(
        action="search_scholarly_literature",
        arguments={**common(gaps), "query": "efficiency measures"},
    )
    with pytest.raises(FollowupProposalError, match="budget"):
        validate_followup_proposal(proposal, ctx, current)


def test_unsupported_objective_cannot_be_executed_and_can_be_left_unresolved():
    current = state(
        objectives=(objective(unsupported=True),),
        operations=(
            OperationObservation(
                operation="statistical_meta_analysis",
                objective_id="o1",
                origin="unsupported",
                supported=False,
                executed=False,
            ),
        ),
    )
    gaps = derive_application_gaps(current)
    ctx = context(current, gaps=gaps)
    leave = FollowupProposal(
        action="leave_unsupported_unresolved",
        arguments={
            "objective_id": "o1",
            "gap_ids": [gaps[0].gap_id],
            "rationale": "The statistical procedure is not implemented.",
            "limitations": ["No meta-analysis result will be produced."],
        },
    )
    assert validate_followup_proposal(leave, ctx, current).status == "proposed"
    bad = FollowupProposal(
        action="search_scholarly_literature",
        arguments={**common(gaps), "query": "meta-analysis"},
    )
    with pytest.raises(FollowupProposalError, match="unsupported objective"):
        validate_followup_proposal(bad, ctx, current)


def test_no_useful_action_is_serializable():
    current = state(
        budget=BudgetObservation(
            model_invocations_remaining=2,
            action_dispatches_remaining=0,
            document_attempts_remaining=0,
        )
    )
    ctx = build_followup_context(current, build_gap_inventory(current))
    proposal = FollowupProposal(
        action="no_useful_action",
        arguments={
            "rationale": "No currently supported action can reduce the stated gap.",
            "limitations": [
                "Further work would require a capability not currently available."
            ],
        },
    )
    result = validate_followup_proposal(proposal, ctx, current)
    assert result.status == "no_useful_action"
    assert result.model_dump(mode="json")["action"] == "no_useful_action"


class BoundModel:
    def __init__(self, message=None, delay=0, failure=None):
        self.message = message
        self.delay = delay
        self.failure = failure
        self.tools = None

    def bind_tools(self, tools):
        self.tools = tools

        def invoke(_messages):
            self.messages = _messages
            if self.delay:
                time.sleep(self.delay)
            if self.failure:
                raise self.failure
            return self.message

        return RunnableLambda(invoke)


def test_action_specific_chain_exposes_only_current_actions_and_requires_query():
    current = state()
    gaps = (gap(),)
    ctx = context(current, gaps=gaps)
    message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_scholarly_literature",
                "args": {**common(gaps), "query": "runtime efficiency results"},
                "id": "t1",
                "type": "tool_call",
            }
        ],
    )
    model = BoundModel(message)
    result = create_gap_decision_chain(model, ctx).invoke({"context": "synthetic"})
    assert result["parsed"].action == "search_scholarly_literature"
    schema = next(
        t.args_schema.model_json_schema()
        for t in model.tools
        if t.name == "search_scholarly_literature"
    )
    assert "query" in schema["required"]


def test_model_context_uses_aliases_and_hides_canonical_evidence_and_source_ids():
    source = SourceObservation(
        source_alias="S1",
        source_id="openalex:private-work-id",
        provider="openalex",
        title="Synthetic fixture",
        objective_id="o1",
        inspected=True,
    )
    current = state(sources=(source,))
    model_gap = gap(reason="The synthetic result is incomplete.")
    model_gap = model_gap.model_copy(
        update={"evidence_ids": ("ev:private-fingerprint",)}
    )
    ctx = context(current, gaps=(model_gap,)).model_copy(
        update={
            "evidence_aliases": {"E1": "ev:private-fingerprint"},
            "existing_evidence_context": "E1: synthetic passage text",
        }
    )
    message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "no_useful_action",
                "args": {
                    "rationale": "No useful follow-up is available.",
                    "limitations": ["Synthetic fixture only."],
                },
                "id": "n1",
                "type": "tool_call",
            }
        ],
    )
    model = BoundModel(message)
    _call_chain(model, ctx)
    content = str(model.messages)
    assert "E1" in content
    assert "ev:private-fingerprint" not in content
    assert "openalex:private-work-id" not in content


def test_missing_arguments_from_model_are_invalid_without_repair():
    ctx = context(state(), gaps=(gap(),))
    message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_scholarly_literature",
                "args": common((gap(),)),
                "id": "t1",
                "type": "tool_call",
            }
        ],
    )
    result = create_gap_decision_chain(BoundModel(message), ctx).invoke(
        {"context": "synthetic"}
    )
    assert result["parsed"] is None
    assert result["parse_error"] == "ValidationError"


def test_model_invocation_deadline_returns_timeout_unknown_server_state():
    ctx = context(state(), gaps=(gap(),))
    outcome = invoke_gap_decision(
        BoundModel(delay=0.1, message=AIMessage(content="")), ctx, timeout_seconds=0.01
    )
    assert outcome.status == "timeout"
    assert outcome.model_invocations == 1
    assert outcome.input_tokens is outcome.output_tokens is None
    assert outcome.latency_ms is None
    assert outcome.caller_wait_ms is not None
    assert outcome.server_execution_duration_ms is None
    assert outcome.server_generation_status == "unknown"


def test_caller_cancellation_is_distinct_from_timeout():
    ctx = context(state(), gaps=(gap(),))
    cancel = threading.Event()
    timer = threading.Timer(0.01, cancel.set)
    timer.start()
    outcome = invoke_gap_decision(
        BoundModel(delay=0.1, message=AIMessage(content="")),
        ctx,
        timeout_seconds=1,
        cancel_event=cancel,
    )
    timer.cancel()
    assert outcome.status == "cancelled"
    assert outcome.server_generation_status == "unknown"


def test_transport_failure_is_reported_explicitly():
    ctx = context(state(), gaps=(gap(),))
    outcome = invoke_gap_decision(
        BoundModel(failure=ConnectionError("offline")), ctx, timeout_seconds=1
    )
    assert outcome.status == "transport_failure"
    assert outcome.error_type == "ConnectionError"


def test_model_budget_prevents_invocation():
    current = state(
        budget=BudgetObservation(
            model_invocations_remaining=0,
            action_dispatches_remaining=3,
            document_attempts_remaining=1,
        )
    )
    ctx = build_followup_context(current, build_gap_inventory(current))
    model = BoundModel(message=AIMessage(content=""))
    outcome = invoke_gap_decision(model, ctx, timeout_seconds=1)
    assert outcome.status == "budget_exhausted"
    assert outcome.model_invocations == 0
    assert model.tools is None
