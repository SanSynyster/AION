from __future__ import annotations

import pytest
from pydantic import ValidationError

from aion.adaptive_retrieval import (
    ActionHistoryEntry,
    ActionProposal,
    AdaptivePolicyConfiguration,
    AdaptiveRetrievalRequest,
    AdaptiveRetrievalState,
    AssessmentScope,
    CandidateAggregate,
    CandidateOccurrence,
    CandidateOrigin,
    CapabilityConfiguration,
    ClarificationNeed,
    ContextState,
    ProgressObservation,
    ResourceAllocation,
    ResourceMeasurements,
    ResourceState,
    RetrievalGap,
    RetrievalResourceLimits,
    _requested_retrieval_allocation,
    aggregate_candidates,
    assess_no_progress,
    assess_progress,
    decide_next_action,
    make_initial_state,
    make_multi_query_expansion_request,
    multi_query_resource_allocation,
    record_action_result,
)
from aion.evaluation.reference_spans import CanonicalReferenceSpan
from aion.evidence_coverage import (
    AssessmentInput,
    CanonicalEvidenceReference,
    CoverageAssessmentResult,
    EvidenceRequirementSet,
    RequirementCoverageAssessment,
    RequirementEntry,
    evaluate_sufficiency,
)
from aion.query_understanding import (
    EvidenceRequirement,
    GeneratedQueryVariant,
    GenerationProvenance,
    OriginalQuery,
    TransformationStrategy,
)
from aion.retrieval.decomposition import (
    DecompositionPlan,
    Subquestion,
    SubquestionIdentity,
)
from aion.retrieval.hybrid import HybridFusionConfiguration

DOC_ID = "doc:" + "1" * 64
REV_ID = "rev:" + "2" * 64
COLLECTION_ID = "col:" + "4" * 64
STATE_ID = "canonical-state-v1"
QUERY = OriginalQuery(text="What did the study find?")


def requirement_set(*, completeness="declared_complete"):
    return EvidenceRequirementSet(
        original_query=QUERY,
        requirements=(
            RequirementEntry(
                requirement=EvidenceRequirement(
                    description="Find the study outcome", basis="explicit"
                ),
                required=True,
                requiredness_source="explicit_user",
                provenance="explicitly_supplied",
            ),
        ),
        provenance="explicitly_supplied",
        completeness=completeness,
    )


def capabilities(*names: str):
    configs = {
        "dense": "dense-config-v1",
        "sparse": "sparse-config-v1",
        "hybrid": "hybrid-config-v1",
        "reranker": "reranker-config-v1",
        "context_expansion": "context-expansion-v1",
        "context_selection": "context-selection-v1",
        "query_expansion": "multi-query-config-v1",
        "decomposition": "decomposition-executor-v1",
    }
    return tuple(
        CapabilityConfiguration(
            capability=name,
            status="available",
            configuration_id=configs[name],
            component_configuration_ids=(
                (("sparse", "sparse-config-v1"), ("dense", "dense-config-v1"))
                if name == "hybrid"
                else ()
            ),
            hybrid_fusion_configuration=(
                HybridFusionConfiguration(
                    level="passage", sparse_depth=20, dense_depth=20
                )
                if name == "hybrid"
                else None
            ),
            hybrid_fused_depth=20 if name == "hybrid" else None,
        )
        for name in names
    )


def request(
    *,
    caps=("dense",),
    corrective=(),
    strategy="automatic",
    fallback=False,
    requirements=None,
    clarification_needs=(),
    resource_limits=None,
    variants=(),
    decomposition=None,
    authentication_mode="operational",
):
    return AdaptiveRetrievalRequest(
        original_query=QUERY,
        requirement_set=requirements or requirement_set(),
        collection_id=COLLECTION_ID,
        expected_canonical_state_identity=STATE_ID,
        capabilities=capabilities(*caps),
        caller_initial_strategy=strategy,
        allow_strategy_fallback=fallback,
        permitted_corrective_capabilities=tuple(corrective),
        clarification_needs=tuple(clarification_needs),
        resource_limits=resource_limits or RetrievalResourceLimits(),
        accepted_query_variants=tuple(variants),
        supplied_decomposition=decomposition,
        evidence_authentication_mode=authentication_mode,
    )


def rebind_request(existing, **updates):
    data = existing.model_dump(mode="python")
    data.update(updates)
    data["request_id"] = None
    return AdaptiveRetrievalRequest.model_validate(data)


def evidence(evidence_id="evidence-1", *, start=0):
    return CanonicalEvidenceReference(
        evidence_id=evidence_id,
        span=CanonicalReferenceSpan(
            document_id=DOC_ID,
            revision_id=REV_ID,
            source_id='["offline","study"]',
            section_id="results",
            start_offset=start,
            end_offset=start + 10,
            text_sha256=("3" if start == 0 else "5") * 64,
        ),
        chunk_id=f"chunk-{evidence_id}",
        provenance="authored policy fixture",
    )


def occurrence(reference, action_id, *, rank=1, document_id=DOC_ID):
    return CandidateOccurrence(
        canonical_state_identity=STATE_ID,
        granularity="passage",
        canonical_candidate_id=reference.chunk_id,
        canonical_document_id=document_id,
        revision_id=REV_ID,
        passage_reference=reference,
        origin=CandidateOrigin(
            retrieval_action_id=action_id,
            backend="dense",
            configuration_id="dense-config-v1",
            rank=rank,
            raw_score=0.25,
            score_semantics="cosine_similarity_higher_is_better",
        ),
    )


def history(
    proposal, *, status="succeeded", resources=None, failure=None, progress=None
):
    return ActionHistoryEntry(
        proposal=proposal,
        status=status,
        provider_invocation_status="not_applicable",
        requested_resources=proposal.requested_resources,
        observed_resources=resources,
        failure_category="fixture_failure" if failure else None,
        failure_message=failure,
        progress=progress,
    )


def measured_retrieval():
    return ResourceMeasurements(
        retrieval_operations=1,
        candidate_depth=1,
        embedding_operations=1,
        generation_operations=0,
        reranking_operations=0,
        context_characters=0,
        elapsed_seconds=0.1,
    )


def assessed_state(
    *,
    request_value=None,
    status="supported_coverage",
    gaps=(),
    authenticated=True,
):
    req = request_value or request()
    state = make_initial_state(req, canonical_state_identity=STATE_ID)
    initial = decide_next_action(state)
    assert initial.kind == "action"
    proposal = initial.action
    reference = evidence()
    candidate = occurrence(reference, proposal.action_id)
    context = ContextState(
        canonical_state_identity=STATE_ID,
        evidence_references=(reference,),
        selection_configuration_identity="context-selection-v1",
        actual_characters=10,
        authentication_status="authenticated" if authenticated else "unverified",
    )
    scope = AssessmentScope(
        candidate_evidence=(reference,),
        selected_context_evidence_ids=(reference.evidence_id,),
        supplied_evidence_ids=(reference.evidence_id,),
        canonical_state_identity=STATE_ID,
    )
    assessment_input = AssessmentInput(
        original_query=QUERY,
        requirement_set=req.resolved_requirement_set,
        scope=scope,
    )
    requirement_id = req.resolved_requirement_set.requirements[0].requirement_id
    if status == "supported_coverage":
        coverage = RequirementCoverageAssessment(
            requirement_id=requirement_id,
            status=status,
            basis="injected_semantic_assessment",
            relationship="substantive_support",
            evidence_ids=(reference.evidence_id,),
            rationale="Authored contract fixture only.",
        )
    elif status == "partially_covered":
        coverage = RequirementCoverageAssessment(
            requirement_id=requirement_id,
            status=status,
            basis="injected_semantic_assessment",
            relationship="partial_support",
            evidence_ids=(reference.evidence_id,),
            rationale="Authored contract fixture only.",
        )
    elif status == "candidate_evidence_identified":
        coverage = RequirementCoverageAssessment(
            requirement_id=requirement_id,
            status=status,
            basis="injected_semantic_assessment",
            relationship="potential_relevance",
            evidence_ids=(reference.evidence_id,),
            rationale="Authored contract fixture only.",
        )
    else:
        raise ValueError(status)
    result = CoverageAssessmentResult(
        original_query=QUERY,
        requirement_set_id=req.resolved_requirement_set.requirement_set_id,
        scope_identity=assessment_input.scope_identity,
        status="complete",
        assessor_id="authored_decision_fixture",
        policy_version="fixture-only-v1",
        assessments=(coverage,),
    )
    sufficiency = evaluate_sufficiency(req.resolved_requirement_set, result)
    return record_action_result(
        state,
        history_entry=history(proposal, resources=measured_retrieval()),
        incoming_candidates=(candidate,),
        context=context,
        assessment_scope=scope,
        coverage_assessment=result,
        sufficiency_assessment=sufficiency,
        gaps=tuple(gaps),
    )


def test_request_binds_query_requirement_analysis_and_configuration():
    made = request()
    assert made.request_id.startswith("adaptive_request:")
    with pytest.raises(ValidationError, match="incompatible exact query"):
        AdaptiveRetrievalRequest(
            original_query=OriginalQuery(text="Different query"),
            requirement_set=requirement_set(),
            collection_id=COLLECTION_ID,
        )


def test_initial_dense_is_provisional_default_when_available():
    decision = decide_next_action(
        make_initial_state(request(), canonical_state_identity=STATE_ID)
    )
    assert decision.kind == "action"
    assert decision.action.action_type == "initial_retrieval"
    assert decision.action.required_capability == "dense"
    assert decision.action.requested_resources.candidate_depth == 20
    assert "provisional default" in decision.action.rationale


def test_dense_unavailable_uses_configured_sparse_alternative_with_rationale():
    sparse = capabilities("sparse")[0]
    dense = CapabilityConfiguration(
        capability="dense", status="unavailable", reason="No compatible dense index."
    )
    req = request(caps=(), strategy="automatic")
    req = rebind_request(req, capabilities=(dense, sparse))
    decision = decide_next_action(
        make_initial_state(req, canonical_state_identity=STATE_ID)
    )
    assert decision.action.required_capability == "sparse"
    assert "dense was unavailable" in decision.action.rationale


def test_explicit_strategy_is_honoured_and_fallback_requires_permission():
    req = request(caps=("dense", "sparse"), strategy="sparse")
    decision = decide_next_action(
        make_initial_state(req, canonical_state_identity=STATE_ID)
    )
    assert decision.action.required_capability == "sparse"
    unavailable_dense = CapabilityConfiguration(
        capability="dense", status="incompatible", reason="Index identity mismatch."
    )
    sparse = capabilities("sparse")[0]
    explicit = request(caps=(), strategy="dense", fallback=False)
    explicit = rebind_request(explicit, capabilities=(unavailable_dense, sparse))
    assert (
        decide_next_action(
            make_initial_state(explicit, canonical_state_identity=STATE_ID)
        ).terminal_outcome
        == "unsupported_request"
    )
    fallback = request(caps=(), strategy="dense", fallback=True)
    fallback = rebind_request(fallback, capabilities=(unavailable_dense, sparse))
    result = decide_next_action(
        make_initial_state(fallback, canonical_state_identity=STATE_ID)
    )
    assert result.action.required_capability == "sparse"
    assert "caller permitted fallback" in result.action.rationale


def test_no_available_initial_capability_is_unsupported():
    decision = decide_next_action(
        make_initial_state(request(caps=()), canonical_state_identity=STATE_ID)
    )
    assert decision.terminal_outcome == "unsupported_request"


def test_v1_decomposition_is_rejected_and_exact_bound_v2_is_accepted():
    plan = DecompositionPlan(
        decomposition_needed=False,
        subquestions=(
            Subquestion(
                identity=SubquestionIdentity(subquestion_id="single", ordinal=1),
                query_template=QUERY.text,
                purpose="direct retrieval",
            ),
        ),
        rationale="authored",
    )
    with pytest.raises(ValidationError, match="identity v2"):
        request(caps=("dense", "decomposition"), decomposition=plan)
    bound = plan.bind_to_query(QUERY)
    accepted = request(caps=("dense", "decomposition"), decomposition=bound)
    assert accepted.supplied_decomposition.identity_version == "decomposition_plan_v2"
    with pytest.raises(ValidationError, match="incompatible exact query"):
        request(
            caps=("dense", "decomposition"),
            decomposition=plan.bind_to_query(OriginalQuery(text="Other query")),
        )


def test_query_variants_must_be_bound_to_exact_original_input():
    variant = GeneratedQueryVariant(
        parent_query_id=QUERY.query_id,
        parent_exact_input_id=QUERY.exact_input_id,
        query_text="study outcome",
        strategy=TransformationStrategy(name="multi_query", version="test-v1"),
        purpose="authored test variant",
        relationship="same_intent_alternative",
        generation=GenerationProvenance(result_id="authored-generation-record"),
        output_schema_version="fixture-v1",
    )
    assert request(
        caps=("dense", "query_expansion"), variants=(variant,)
    ).accepted_query_variants
    other_query = OriginalQuery(text="Other query")
    incompatible = GeneratedQueryVariant(
        parent_query_id=other_query.query_id,
        parent_exact_input_id=other_query.exact_input_id,
        query_text=variant.query_text,
        strategy=variant.strategy,
        purpose=variant.purpose,
        relationship=variant.relationship,
        generation=variant.generation,
        output_schema_version=variant.output_schema_version,
    )
    with pytest.raises(ValidationError, match="incompatible exact query"):
        request(caps=("dense", "query_expansion"), variants=(incompatible,))


def test_action_identity_ignores_rationale_but_distinguishes_depth_and_scope():
    state = make_initial_state(request(), canonical_state_identity=STATE_ID)
    first = decide_next_action(state).action
    changed_rationale = first.model_copy(
        update={"rationale": "Different explanation text."}
    )
    changed_previous = first.model_copy(
        update={"previous_action_ids": ("prior-action",)}
    )
    assert first.action_id == changed_rationale.action_id == changed_previous.action_id
    changed_depth = first.model_copy(
        update={
            "requested_parameters": {"depth": 40},
            "requested_resources": ResourceAllocation(
                retrieval_operations=1, candidate_depth=40, embedding_operations=1
            ),
            "action_id": None,
        }
    )
    assert changed_depth.action_id != first.action_id
    assert (
        first.action_id
        != first.model_copy(
            update={"evidence_scope_identity": "different-scope", "action_id": None}
        ).action_id
    )


def test_cross_iteration_aggregation_preserves_passages_origins_and_document_counts():
    first_ref, second_ref = evidence("e1"), evidence("e2", start=20)
    first = occurrence(first_ref, "action-one")
    second = occurrence(second_ref, "action-two", rank=4)
    duplicate = occurrence(first_ref, "action-two", rank=8)
    rows, summary = aggregate_candidates(
        (), (first, second, duplicate), canonical_state_identity=STATE_ID
    )
    assert len(rows) == 2
    assert summary.unique_returned_candidates == 2
    assert summary.duplicate_occurrences == 1
    assert summary.unique_returned_documents == 1
    assert summary.new_unique_documents == 1
    assert len(rows[0].origins) == 2


def test_candidate_aggregation_rejects_incompatible_state_and_conflicting_metadata():
    current = occurrence(evidence(), "action-one")
    with pytest.raises(ValueError, match="incompatible canonical state"):
        aggregate_candidates((), (current,), canonical_state_identity="other-state")
    conflicting = current.model_copy(update={"revision_id": "rev:" + "9" * 64})
    existing = CandidateAggregate(
        canonical_state_identity=STATE_ID,
        candidate=current,
        origins=(current.origin,),
    )
    with pytest.raises(ValueError, match="conflicting provenance"):
        aggregate_candidates(
            (existing,), (conflicting,), canonical_state_identity=STATE_ID
        )


def test_document_and_passage_identity_are_not_collapsed():
    document = CandidateOccurrence(
        canonical_state_identity=STATE_ID,
        granularity="document",
        canonical_candidate_id=DOC_ID,
        canonical_document_id=DOC_ID,
        revision_id=REV_ID,
        origin=CandidateOrigin(
            retrieval_action_id="action-doc",
            backend="dense",
            configuration_id="dense-config-v1",
            rank=1,
        ),
    )
    passage = occurrence(evidence(), "action-passage")
    rows, summary = aggregate_candidates(
        (), (document, passage), canonical_state_identity=STATE_ID
    )
    assert len(rows) == 2
    assert summary.unique_returned_documents == 1


def test_initial_state_is_serializable_and_exact_query_is_retained():
    initial = make_initial_state(request(), canonical_state_identity=STATE_ID)
    restored = AdaptiveRetrievalState.model_validate_json(initial.model_dump_json())
    assert restored.request.original_query.exact_input_id == QUERY.exact_input_id
    assert restored.state_identity == initial.state_identity


def test_canonical_state_and_scope_mismatch_are_rejected():
    with pytest.raises(ValidationError, match="differs from request"):
        make_initial_state(request(), canonical_state_identity="other-state")
    req = request()
    scope = AssessmentScope(canonical_state_identity="other-state")
    with pytest.raises(ValidationError, match="incompatible canonical state"):
        AdaptiveRetrievalState(
            request=req, canonical_state_identity=STATE_ID, assessment_scope=scope
        )


def test_sufficient_authenticated_evidence_wins_over_exhausted_resources():
    state = assessed_state()
    exhausted = state.model_copy(
        update={
            "resource_state": ResourceState(
                requested=state.resource_state.requested,
                consumed=ResourceMeasurements(
                    retrieval_operations=100,
                    candidate_depth=100_000,
                    embedding_operations=100,
                    generation_operations=0,
                    reranking_operations=0,
                    context_characters=6_000,
                    elapsed_seconds=900,
                ),
            )
        }
    )
    decision = decide_next_action(exhausted)
    assert decision.terminal_outcome == "sufficient_evidence"


def test_unverified_evidence_cannot_authorize_operational_sufficiency():
    state = assessed_state(authenticated=False)
    assert decide_next_action(state).terminal_outcome == "assessment_unavailable"
    fixture_state = assessed_state(
        request_value=request(authentication_mode="offline_fixture"),
        authenticated=False,
    )
    assert decide_next_action(fixture_state).terminal_outcome == "sufficient_evidence"


def test_incomplete_requirement_set_does_not_authorize_sufficiency_or_force_clarification():
    incomplete = assessed_state(
        request_value=request(
            requirements=requirement_set(completeness="possibly_incomplete")
        )
    )
    decision = decide_next_action(incomplete)
    assert decision.terminal_outcome == "assessment_unavailable"
    assert decision.clarification is None


def test_material_user_ambiguity_requests_structured_clarification():
    need = ClarificationNeed(
        target_id="population-target",
        affected_requirement_ids=(requirement_set().requirements[0].requirement_id,),
        missing_user_information="Which age population?",
        why_it_changes_retrieval="The population changes eligible studies.",
        clarification_text="Which population should I search for?",
    )
    state = assessed_state()
    state = state.model_copy(update={"request": request(clarification_needs=(need,))})
    decision = decide_next_action(state)
    assert decision.terminal_outcome == "clarification_required"
    assert decision.clarification == need


@pytest.mark.parametrize(
    ("gap", "capability", "action_type"),
    [
        ("context_omission", "context_selection", "select_context"),
        ("surrounding_context_needed", "context_expansion", "expand_canonical_context"),
        ("candidate_depth_limited", "dense", "increase_depth"),
        ("exact_lexical_constraint", "sparse", "sparse_retrieval"),
        ("ranking_limitation", "reranker", "rerank_candidates"),
        ("complementary_retrieval_needed", "hybrid", "hybrid_retrieval"),
    ],
)
def test_gap_directed_actions_require_permitted_available_capability(
    gap, capability, action_type
):
    categories = {
        "context_omission": "context_omission",
        "surrounding_context_needed": "surrounding_context_needed",
        "candidate_depth_limited": "candidate_depth_limited",
        "exact_lexical_constraint": "exact_lexical_constraint",
        "ranking_limitation": "ranking_limitation",
        "complementary_retrieval_needed": "complementary_retrieval_needed",
    }
    request_value = request(
        caps=("dense", capability) if capability != "dense" else ("dense",),
        corrective=(capability,),
    )
    state = assessed_state(
        request_value=request_value,
        status="partially_covered",
        gaps=(
            RetrievalGap(category=categories[gap], reason="Authored structural gap."),
        ),
    )
    decision = decide_next_action(state)
    assert decision.kind == "action"
    assert decision.action.action_type == action_type
    assert decision.action.required_capability == capability


def test_expansion_requires_accepted_exact_bound_variant_and_explicit_permission():
    variant = GeneratedQueryVariant(
        parent_query_id=QUERY.query_id,
        parent_exact_input_id=QUERY.exact_input_id,
        query_text="study result outcome",
        strategy=TransformationStrategy(name="multi_query", version="fixture-v1"),
        purpose="authored accepted alternative",
        relationship="same_intent_alternative",
        generation=GenerationProvenance(result_id="fixture"),
        output_schema_version="fixture-v1",
    )
    req = request(
        caps=("dense", "query_expansion"),
        corrective=("query_expansion",),
        variants=(variant,),
    )
    state = assessed_state(
        request_value=req,
        status="partially_covered",
        gaps=(
            RetrievalGap(
                category="accepted_expansion_targets_gap", reason="Specific gap."
            ),
        ),
    )
    decision = decide_next_action(state)
    assert decision.action.action_type == "query_expansion"
    assert decision.action.transformation_id == variant.variant_id


def test_hybrid_allocation_counts_component_calls_candidates_and_embedding():
    capability = capabilities("hybrid")[0]
    allocation = _requested_retrieval_allocation(20, "hybrid", capability)
    assert allocation.retrieval_operations == 2
    assert allocation.candidate_depth == 40
    assert allocation.embedding_operations == 1


@pytest.mark.parametrize(
    "limits",
    (
        RetrievalResourceLimits(retrieval_operations=1),
        RetrievalResourceLimits(cumulative_candidate_depth=39),
        RetrievalResourceLimits(embedding_operations=0),
    ),
)
def test_hybrid_admission_rejects_insufficient_component_resources(limits):
    state = make_initial_state(
        request(caps=("hybrid",), strategy="hybrid", resource_limits=limits),
        canonical_state_identity=STATE_ID,
    )
    decision = decide_next_action(state)
    assert decision.kind == "terminal"
    assert decision.terminal_outcome == "budget_exhausted"


def test_hybrid_admission_accepts_exact_backend_component_and_embedding_budget():
    state = make_initial_state(
        request(
            caps=("hybrid",),
            strategy="hybrid",
            resource_limits=RetrievalResourceLimits(
                retrieval_operations=2,
                cumulative_candidate_depth=40,
                embedding_operations=1,
            ),
        ),
        canonical_state_identity=STATE_ID,
    )
    decision = decide_next_action(state)
    assert decision.action is not None
    assert decision.action.requested_resources == ResourceAllocation(
        retrieval_operations=2, candidate_depth=40, embedding_operations=1
    )


def test_available_hybrid_capability_requires_concrete_fusion_binding():
    with pytest.raises(ValidationError, match="bound fusion configuration"):
        CapabilityConfiguration(
            capability="hybrid",
            status="available",
            configuration_id="declared-hybrid-v1",
            component_configuration_ids=(
                ("sparse", "sparse-v1"),
                ("dense", "dense-v1"),
            ),
        )


def test_optional_only_authenticated_scope_cannot_authorize_policy_sufficiency():
    optional_set = EvidenceRequirementSet(
        original_query=QUERY,
        requirements=(
            RequirementEntry(
                requirement=EvidenceRequirement(
                    description="Optional background detail", basis="explicit"
                ),
                required=False,
                requiredness_source="explicit_user",
                provenance="explicitly_supplied",
            ),
        ),
        provenance="explicitly_supplied",
        completeness="declared_complete",
    )
    req = request(requirements=optional_set)
    state = make_initial_state(req, canonical_state_identity=STATE_ID)
    initial = decide_next_action(state).action
    reference = evidence()
    scope = AssessmentScope(
        candidate_evidence=(reference,),
        selected_context_evidence_ids=(reference.evidence_id,),
        supplied_evidence_ids=(reference.evidence_id,),
        canonical_state_identity=STATE_ID,
    )
    assessment_input = AssessmentInput(
        original_query=QUERY, requirement_set=optional_set, scope=scope
    )
    unresolved = CoverageAssessmentResult(
        original_query=QUERY,
        requirement_set_id=optional_set.requirement_set_id,
        scope_identity=assessment_input.scope_identity,
        status="complete",
        assessor_id="structural",
        policy_version="fixture-v1",
        assessments=(
            RequirementCoverageAssessment(
                requirement_id=optional_set.requirements[0].requirement_id,
                status="unresolved_assessment",
                basis="structural_observation",
                relationship="unresolved_relationship",
                rationale="Structural evidence cannot establish semantic support.",
            ),
        ),
    )
    sufficiency = evaluate_sufficiency(optional_set, unresolved)
    context = ContextState(
        canonical_state_identity=STATE_ID,
        evidence_references=(reference,),
        selection_configuration_identity="fixture-selection-v1",
        actual_characters=10,
        authentication_status="authenticated",
    )
    state = record_action_result(
        state,
        history_entry=history(initial, resources=measured_retrieval()),
        context=context,
        assessment_scope=scope,
        coverage_assessment=unresolved,
        sufficiency_assessment=sufficiency,
    )
    assert sufficiency.decision == "unresolved"
    assert decide_next_action(state).terminal_outcome == "assessment_unavailable"


def test_expansion_allocation_matches_participating_dense_streams():
    variant = GeneratedQueryVariant(
        parent_query_id=QUERY.query_id,
        parent_exact_input_id=QUERY.exact_input_id,
        query_text="study response",
        strategy=TransformationStrategy(name="multi_query", version="fixture-v1"),
        purpose="accepted authored variant",
        relationship="same_intent_alternative",
        generation=GenerationProvenance(result_id="fixture"),
        output_schema_version="fixture-v1",
    )
    req = request(
        caps=("dense", "query_expansion"),
        corrective=("query_expansion",),
        variants=(variant,),
    )
    state = make_initial_state(req, canonical_state_identity=STATE_ID)
    multi = make_multi_query_expansion_request(
        state, variant=variant, backend="dense", total_candidate_budget=20
    )
    allocation = multi_query_resource_allocation(multi)
    assert multi.participating_queries()
    assert allocation.retrieval_operations == 2
    assert allocation.embedding_operations == 2
    assert allocation.candidate_depth == 20


@pytest.mark.parametrize(
    ("backend", "expected_operations", "expected_embeddings", "expected_candidates"),
    (("sparse", 2, 0, 20), ("hybrid", 4, 2, 40)),
)
def test_expansion_allocation_matches_sparse_and_hybrid_streams(
    backend, expected_operations, expected_embeddings, expected_candidates
):
    variant = GeneratedQueryVariant(
        parent_query_id=QUERY.query_id,
        parent_exact_input_id=QUERY.exact_input_id,
        query_text="study response",
        strategy=TransformationStrategy(name="multi_query", version="fixture-v1"),
        purpose="accepted authored variant",
        relationship="same_intent_alternative",
        generation=GenerationProvenance(result_id="fixture"),
        output_schema_version="fixture-v1",
    )
    cap_names = (
        ("sparse", "query_expansion")
        if backend == "sparse"
        else ("sparse", "dense", "hybrid", "query_expansion")
    )
    state = make_initial_state(
        request(caps=cap_names, strategy=backend, variants=(variant,)),
        canonical_state_identity=STATE_ID,
    )
    multi = make_multi_query_expansion_request(
        state, variant=variant, backend=backend, total_candidate_budget=20
    )
    allocation = multi_query_resource_allocation(multi)
    assert allocation.retrieval_operations == expected_operations
    assert allocation.embedding_operations == expected_embeddings
    assert allocation.candidate_depth == expected_candidates


@pytest.mark.parametrize(
    "limits",
    (
        RetrievalResourceLimits(
            retrieval_operations=2,
            embedding_operations=4,
            cumulative_candidate_depth=100,
        ),
        RetrievalResourceLimits(
            retrieval_operations=4,
            embedding_operations=2,
            cumulative_candidate_depth=100,
        ),
    ),
)
def test_expansion_admission_rejects_over_budget_stream_count_and_embeddings(limits):
    variant = GeneratedQueryVariant(
        parent_query_id=QUERY.query_id,
        parent_exact_input_id=QUERY.exact_input_id,
        query_text="study response",
        strategy=TransformationStrategy(name="multi_query", version="fixture-v1"),
        purpose="accepted authored variant",
        relationship="same_intent_alternative",
        generation=GenerationProvenance(result_id="fixture"),
        output_schema_version="fixture-v1",
    )
    req = request(
        caps=("dense", "query_expansion"),
        corrective=("query_expansion",),
        variants=(variant,),
        resource_limits=limits,
    )
    state = assessed_state(
        request_value=req,
        status="partially_covered",
        gaps=(
            RetrievalGap(
                category="accepted_expansion_targets_gap", reason="Specific gap."
            ),
        ),
    )
    decision = decide_next_action(state)
    assert decision.kind == "terminal"
    assert decision.terminal_outcome == "budget_exhausted"
    assert any(
        "query_expansion: resource budget is exhausted" in text
        for text in decision.trace.rejected_alternatives
    )


def test_supplied_decomposition_policy_only_proposes_bound_v2_plan():
    legacy = DecompositionPlan(
        decomposition_needed=False,
        subquestions=(
            Subquestion(
                identity=SubquestionIdentity(subquestion_id="one", ordinal=1),
                query_template=QUERY.text,
                purpose="direct retrieval",
            ),
        ),
        rationale="fixture",
    )
    bound = legacy.bind_to_query(QUERY)
    req = request(
        caps=("dense", "decomposition"),
        corrective=("decomposition",),
        decomposition=bound,
    )
    state = assessed_state(
        request_value=req,
        status="partially_covered",
        gaps=(
            RetrievalGap(
                category="supplied_decomposition_targets_gap", reason="Dependent need."
            ),
        ),
    )
    decision = decide_next_action(state)
    assert decision.action.action_type == "supplied_decomposition"
    assert decision.action.decomposition_plan_id == bound.plan_id


def test_recoverable_retrieval_failure_selects_different_backend():
    req = request(caps=("dense", "sparse"), corrective=("sparse",))
    state = make_initial_state(req, canonical_state_identity=STATE_ID)
    initial = decide_next_action(state).action
    failed = history(
        initial,
        status="failed",
        resources=measured_retrieval(),
        failure="Dense index query failed.",
    )
    failed_state = record_action_result(
        state,
        history_entry=failed,
        gaps=(
            RetrievalGap(
                category="retrieval_failure", reason="Dense retrieval failed."
            ),
        ),
    )
    decision = decide_next_action(failed_state)
    assert decision.kind == "action"
    assert decision.action.required_capability == "sparse"
    assert decision.action.requested_parameters["recovery_from"] == "dense"


def test_exhausted_corrective_iteration_only_reports_budget_when_gap_remains():
    req = request(
        caps=("dense",),
        corrective=("dense",),
        resource_limits=RetrievalResourceLimits(corrective_iterations=0),
    )
    with_gap = assessed_state(
        request_value=req,
        status="partially_covered",
        gaps=(
            RetrievalGap(
                category="candidate_depth_limited", reason="Known acquisition gap."
            ),
        ),
    )
    assert decide_next_action(with_gap).terminal_outcome == "budget_exhausted"
    no_gap = assessed_state(request_value=req, status="candidate_evidence_identified")
    assert decide_next_action(no_gap).terminal_outcome == "assessment_unavailable"


def test_authenticated_sufficient_evidence_precedes_exhausted_retrieval_budget():
    req = request(
        resource_limits=RetrievalResourceLimits(
            retrieval_operations=1, corrective_iterations=0
        )
    )
    state = assessed_state(
        request_value=req, status="supported_coverage", authenticated=True
    )
    assert state.resource_state.remaining(1, "retrieval_operations") == 0
    assert decide_next_action(state).terminal_outcome == "sufficient_evidence"


def test_equivalent_failed_action_is_not_repeated():
    req = request(caps=("dense", "sparse"), corrective=("sparse",))
    gap = RetrievalGap(category="exact_lexical_constraint", reason="Exact token gap.")
    state = assessed_state(request_value=req, status="partially_covered", gaps=(gap,))
    proposed = decide_next_action(state).action
    failed_state = record_action_result(
        state,
        history_entry=history(
            proposed,
            status="failed",
            resources=ResourceMeasurements(
                retrieval_operations=1,
                candidate_depth=20,
                embedding_operations=0,
                generation_operations=0,
                reranking_operations=0,
                context_characters=0,
                elapsed_seconds=0.1,
            ),
            failure="Sparse request failed.",
        ),
        assessment_scope=state.assessment_scope,
        coverage_assessment=state.coverage_assessment,
        sufficiency_assessment=state.sufficiency_assessment,
    )
    decision = decide_next_action(failed_state)
    assert decision.terminal_outcome == "no_meaningful_progress"


def test_unknown_consumption_is_not_treated_as_zero_or_unlimited():
    req = request(caps=("dense", "sparse"), corrective=("sparse",))
    state = make_initial_state(req, canonical_state_identity=STATE_ID)
    initial = decide_next_action(state).action
    failed = record_action_result(
        state,
        history_entry=history(
            initial, status="failed", failure="Unknown failure consumption."
        ),
        gaps=(
            RetrievalGap(
                category="retrieval_failure", reason="Recover with alternate backend."
            ),
        ),
    )
    assert failed.resource_state.consumed.retrieval_operations is None
    assert failed.resource_state.consumed.elapsed_seconds is None
    assert decide_next_action(failed).terminal_outcome == "resource_state_unknown"


def test_resource_exhaustion_is_separate_from_sufficiency():
    limits = RetrievalResourceLimits(context_characters=0)
    req = request(
        caps=("dense", "context_selection"),
        corrective=("context_selection",),
        resource_limits=limits,
    )
    state = assessed_state(
        request_value=req,
        status="partially_covered",
        gaps=(
            RetrievalGap(
                category="context_omission", reason="Relevant evidence omitted."
            ),
        ),
    )
    assert state.sufficiency_assessment.decision == "insufficient"
    assert decide_next_action(state).terminal_outcome == "budget_exhausted"


def test_semantic_assessment_unavailability_does_not_trigger_more_retrieval():
    state = assessed_state(
        status="candidate_evidence_identified",
        gaps=(
            RetrievalGap(
                category="semantic_assessment_unavailable",
                reason="No semantic assessor.",
            ),
        ),
    )
    assert decide_next_action(state).terminal_outcome == "assessment_unavailable"


def test_stale_assessment_requires_reassessment_before_sufficiency_or_retrieval():
    state = assessed_state()
    proposal = ActionProposal(
        action_type="select_context",
        original_query_id=QUERY.query_id,
        exact_input_id=QUERY.exact_input_id,
        required_capability="context_selection",
        retrieval_configuration_id="context-selection-v1",
        evidence_scope_identity=state.current_scope_identity,
        requested_resources=ResourceAllocation(context_characters=1),
        rationale="New selected context.",
    )
    next_ref = evidence("evidence-2", start=20)
    expanded_context = state.context.model_copy(
        update={"evidence_references": (*state.context.evidence_references, next_ref)}
    )
    next_scope = AssessmentScope(
        candidate_evidence=(evidence(), next_ref),
        selected_context_evidence_ids=("evidence-1", "evidence-2"),
        supplied_evidence_ids=("evidence-1", "evidence-2"),
        canonical_state_identity=STATE_ID,
    )
    updated = record_action_result(
        state,
        history_entry=history(
            proposal,
            resources=ResourceMeasurements(
                retrieval_operations=0,
                candidate_depth=0,
                embedding_operations=0,
                generation_operations=0,
                reranking_operations=0,
                context_characters=1,
                elapsed_seconds=0.01,
            ),
        ),
        context=expanded_context,
        assessment_scope=next_scope,
    )
    assert updated.reassessment_required
    decision = decide_next_action(updated)
    assert decision.kind == "action"
    assert decision.action.action_type == "reassess_evidence"


def test_material_conflict_progress_is_observed_without_ordinal_coverage_ranking():
    previous = assessed_state()
    conflict = RequirementCoverageAssessment(
        requirement_id=previous.coverage_assessment.assessments[0].requirement_id,
        status="conflicting_evidence",
        basis="injected_semantic_assessment",
        relationship="contradiction",
        conflicting_evidence_ids=("evidence-1", "evidence-2"),
        rationale="Authored conflict fixture.",
    )
    current = previous.model_copy(
        update={
            "coverage_assessment": previous.coverage_assessment.model_copy(
                update={"assessments": (conflict,), "assessment_id": None}
            ),
            "sufficiency_assessment": None,
            "reassessment_required": True,
        }
    )
    progress = assess_progress(previous, current)
    assert progress.semantic == "observed"
    assert "material_conflict_identified" in progress.dimensions


def test_no_progress_policy_is_bounded_and_distinguishes_assessment_unavailable():
    no_change = ProgressObservation(
        structural="observed",
        semantic="none",
        dimensions=("new_canonical_candidates",),
        rationale="New candidate without coverage change.",
    )
    bounded = assess_no_progress((no_change, no_change), limit=2)
    assert bounded.status == "bounded_no_progress"
    unavailable = assess_no_progress(
        (
            ProgressObservation(
                structural="observed",
                semantic="unavailable",
                dimensions=("new_canonical_candidates",),
                rationale="No semantic assessment.",
            ),
        ),
        limit=2,
    )
    assert unavailable.status == "semantic_progress_unavailable"


def test_progress_detects_new_candidate_but_does_not_call_it_semantic_progress():
    previous = make_initial_state(request(), canonical_state_identity=STATE_ID)
    initial_action = decide_next_action(previous).action
    new_reference = evidence()
    new_candidate = occurrence(new_reference, initial_action.action_id)
    current = previous.model_copy(
        update={
            "candidates": (
                CandidateAggregate(
                    canonical_state_identity=STATE_ID,
                    candidate=new_candidate,
                    origins=(new_candidate.origin,),
                ),
            )
        }
    )
    progress = assess_progress(previous, current)
    assert progress.structural == "observed"
    assert progress.semantic == "unavailable"
    assert progress.dimensions == ("new_canonical_candidates", "new_unique_documents")


def test_failed_action_without_context_update_preserves_assessment_freshness():
    state = assessed_state()
    context = state.context
    assessment = state.coverage_assessment
    proposal = ActionProposal(
        action_type="increase_depth",
        original_query_id=QUERY.query_id,
        exact_input_id=QUERY.exact_input_id,
        required_capability="dense",
        retrieval_configuration_id="dense-config-v1",
        evidence_scope_identity=state.current_scope_identity,
        requested_parameters={"depth": 40},
        requested_resources=ResourceAllocation(
            retrieval_operations=1, candidate_depth=40, embedding_operations=1
        ),
        rationale="Authored failure after unchanged context.",
    )
    failed = record_action_result(
        state,
        history_entry=history(
            proposal,
            status="failed",
            resources=ResourceMeasurements(
                retrieval_operations=1,
                candidate_depth=None,
                embedding_operations=None,
                elapsed_seconds=0.1,
            ),
            failure="backend failed before returning candidates",
        ),
    )
    assert failed.context == context
    assert failed.coverage_assessment == assessment
    assert not failed.reassessment_required
    assert failed.resource_state.consumed.retrieval_operations == 2


def test_assessment_scope_must_match_current_candidate_context_and_assessment():
    state = assessed_state()
    extra = evidence("evidence-extra", start=30)
    stale_scope = state.assessment_scope.model_copy(
        update={
            "candidate_evidence": (*state.assessment_scope.candidate_evidence, extra)
        }
    )
    with pytest.raises(ValidationError, match="stale for current evidence scope"):
        AdaptiveRetrievalState(
            request=state.request,
            canonical_state_identity=STATE_ID,
            candidates=state.candidates,
            context=state.context,
            assessment_scope=stale_scope,
            coverage_assessment=state.coverage_assessment,
            sufficiency_assessment=state.sufficiency_assessment,
            reassessment_required=False,
            action_history=state.action_history,
            resource_state=state.resource_state,
        )


def test_unattempted_action_keeps_resources_unconsumed_and_distinct_from_attempt():
    proposal = decide_next_action(
        make_initial_state(request(), canonical_state_identity=STATE_ID)
    ).action
    entry = history(proposal, status="not_attempted")
    assert not entry.attempted
    assert entry.observed_resources is None


def test_decisions_and_trace_replay_deterministically():
    state = make_initial_state(request(), canonical_state_identity=STATE_ID)
    first = decide_next_action(state, AdaptivePolicyConfiguration())
    second = decide_next_action(state, AdaptivePolicyConfiguration())
    assert first.model_dump(mode="json") == second.model_dump(mode="json")
    assert first.trace.policy_id.startswith("adaptive_policy:")
