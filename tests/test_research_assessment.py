import pytest

from aion.claim_generation import EvidenceContextLimits
from aion.evidence import make_evidence_record
from aion.evidence_ledger import EvidenceLedger
from aion.research_assessment import (
    AssessmentValidationError,
    ObjectiveCoverage,
    ResearchAssessmentProposal,
    ResearchGap,
    ResearchObjective,
    build_assessment_context,
    parse_research_assessment_output,
    stable_objective_id,
    validate_research_assessment,
)
from aion.retrieval.documents import ContentSection, InspectedSource, SourceReference


def fixture_ledger(texts=(), *, availability=None):
    source_ref = SourceReference(
        provider="synthetic",
        provider_source_id="study-1",
        title="Synthetic study",
        canonical_url="https://synthetic.example/study",
        publication_year=2026,
        source_type="article",
        peer_review_status="unknown",
    )
    sections = tuple(
        ContentSection(
            section_id=f"sec-{i}",
            section_type="abstract",
            text=text,
        )
        for i, text in enumerate(texts, 1)
    )
    source = InspectedSource(
        source=source_ref,
        retrieval_method="manual_entry",
        content_availability=availability
        or ("abstract_available" if sections else "metadata_only"),
        sections=sections,
    )
    ledger = EvidenceLedger("assessment-test")
    evidence_ids = []
    for section in sections:
        record = make_evidence_record(source, section, 0, len(section.text))
        evidence_ids.append(
            ledger.register_evidence(record, source=source, section=section)
        )
    return ledger, source, tuple(evidence_ids)


def objective(oid="o1", *, unsupported=False, procedure=()):
    return ResearchObjective(
        objective_id=oid,
        description=f"Assess {oid}.",
        requested_dimensions=("accuracy", "efficiency"),
        procedural_requirements=procedure,
        unsupported=unsupported,
        unsupported_reason="Not implemented." if unsupported else None,
        provenance="explicit_user",
    )


def proposal(context, statuses, *, gaps=(), overall=()):
    items = []
    for oid, status, aliases in statuses:
        items.append(
            ObjectiveCoverage(
                objective_id=oid,
                status=status,
                evidence_aliases=aliases,
                rationale="Scripted synthetic assessment.",
                uncovered_dimensions=("efficiency",)
                if status == "partially_covered"
                else (),
                missing_methodological_information=("sample size",)
                if status == "partially_covered"
                else (),
                conflict_evidence_aliases=aliases
                if status == "potentially_conflicting"
                else (),
            )
        )
    return ResearchAssessmentProposal(
        objective_assessments=tuple(items),
        research_gaps=tuple(gaps),
        overall_limitations=tuple(overall),
    )


def test_no_evidence_objective_is_not_automatically_covered():
    ledger, _, _ = fixture_ledger()
    context = build_assessment_context("Q?", [objective()], ledger)
    result = validate_research_assessment(
        proposal(context, [("o1", "no_relevant_evidence", ())]), context
    )
    assert result.objective_assessments[0].status == "no_relevant_evidence"


def test_limited_evidence_supports_partial_coverage_and_method_gap():
    ledger, source, _ = fixture_ledger(["Synthetic study reports accuracy only."])
    context = build_assessment_context(
        "Q?", [objective()], ledger, source_metadata=[source]
    )
    alias = next(iter(context.evidence_aliases))
    gap = ResearchGap(
        objective_id="o1",
        category="missing_dimension",
        reason="Efficiency absent.",
        priority="high",
        evidence_aliases=(alias,),
    )
    result = validate_research_assessment(
        proposal(context, [("o1", "partially_covered", (alias,))], gaps=(gap,)), context
    )
    assert result.objective_assessments[0].evidence_ids
    assert result.research_gaps[0].evidence_ids


def test_multiple_objectives_require_exactly_one_assessment_each():
    ledger, _, _ = fixture_ledger()
    context = build_assessment_context("Q?", [objective("o1"), objective("o2")], ledger)
    with pytest.raises(AssessmentValidationError, match="each supplied objective"):
        validate_research_assessment(
            proposal(context, [("o1", "no_relevant_evidence", ())]), context
        )


def test_conflict_requires_two_real_included_evidence_aliases():
    ledger, _, _ = fixture_ledger(
        ["Study A reports increase.", "Study B reports decrease."]
    )
    context = build_assessment_context("Q?", [objective()], ledger)
    aliases = tuple(context.evidence_aliases)
    result = validate_research_assessment(
        proposal(context, [("o1", "potentially_conflicting", aliases)]), context
    )
    assert result.objective_assessments[0].conflict_evidence_ids


def test_unknown_evidence_alias_is_rejected():
    ledger, _, _ = fixture_ledger(["Synthetic evidence."])
    context = build_assessment_context("Q?", [objective()], ledger)
    with pytest.raises(AssessmentValidationError, match="unknown evidence alias"):
        validate_research_assessment(
            proposal(context, [("o1", "provisionally_covered", ("E999",))]), context
        )


def test_provisional_coverage_requires_real_evidence():
    ledger, _, _ = fixture_ledger()
    context = build_assessment_context("Q?", [objective()], ledger)
    with pytest.raises(AssessmentValidationError, match="requires at least one"):
        validate_research_assessment(
            proposal(context, [("o1", "provisionally_covered", ())]), context
        )


def test_partial_coverage_requires_a_grounded_evidence_reference():
    ledger, _, _ = fixture_ledger()
    context = build_assessment_context("Q?", [objective()], ledger)
    with pytest.raises(AssessmentValidationError, match="partial coverage requires"):
        validate_research_assessment(
            proposal(context, [("o1", "partially_covered", ())]), context
        )


def test_metadata_only_source_is_not_passage_evidence():
    ledger, source, _ = fixture_ledger()
    context = build_assessment_context(
        "Q?", [objective()], ledger, source_metadata=[source]
    )
    assert context.source_metadata and not context.included_evidence


def test_unsupported_objective_must_retain_unsupported_status():
    ledger, _, _ = fixture_ledger()
    context = build_assessment_context("Q?", [objective(unsupported=True)], ledger)
    with pytest.raises(AssessmentValidationError, match="unsupported objective"):
        validate_research_assessment(
            proposal(context, [("o1", "no_relevant_evidence", ())]), context
        )


def test_supported_objective_cannot_be_labeled_unsupported():
    ledger, _, _ = fixture_ledger()
    context = build_assessment_context("Q?", [objective()], ledger)
    with pytest.raises(
        AssessmentValidationError, match="cannot be labeled unsupported"
    ):
        validate_research_assessment(
            proposal(context, [("o1", "unsupported_objective", ())]), context
        )


def test_evidence_omitted_by_context_budget_is_not_referenceable():
    ledger, _, _ = fixture_ledger(["x" * 1200, "y" * 1200])
    context = build_assessment_context(
        "Q?",
        [objective()],
        ledger,
        limits=EvidenceContextLimits(
            max_evidence_passages=1, max_rendered_characters=1800
        ),
    )
    assert context.omitted_evidence
    omitted_alias = context.omitted_evidence[0]["evidence_alias"]
    with pytest.raises(AssessmentValidationError, match="omitted from context"):
        validate_research_assessment(
            proposal(context, [("o1", "partially_covered", (omitted_alias,))]), context
        )


def test_procedural_completion_is_not_used_as_coverage():
    ledger, _, _ = fixture_ledger()
    context = build_assessment_context(
        "Q?",
        [objective(procedure=("read_section",))],
        ledger,
        explicit_requirements=({"operation": "read_section", "satisfied": True},),
    )
    result = validate_research_assessment(
        proposal(context, [("o1", "no_relevant_evidence", ())]), context
    )
    assert result.objective_assessments[0].status == "no_relevant_evidence"


def test_missing_explicit_operation_is_retained_separately_from_evidence_gap():
    ledger, _, _ = fixture_ledger()
    context = build_assessment_context(
        "Compute a mean, then percentage change.",
        [objective(procedure=("percentage_change",))],
        ledger,
        explicit_requirements=({"operation": "percentage_change", "satisfied": False},),
    )
    assert "percentage_change" in context.rendered_context
    assert context.objectives[0].procedural_requirements == ("percentage_change",)


def test_assessment_serializes_with_canonical_ids_kept_application_side():
    ledger, _, _ = fixture_ledger(["Synthetic passage."])
    context = build_assessment_context("Q?", [objective()], ledger)
    alias = next(iter(context.evidence_aliases))
    result = validate_research_assessment(
        proposal(context, [("o1", "provisionally_covered", (alias,))]),
        context,
        latency_ms=12.5,
        input_tokens=40,
        output_tokens=20,
    )
    dumped = result.model_dump(mode="json")
    assert dumped["objective_assessments"][0]["evidence_ids"] == [
        context.evidence_aliases[alias]
    ]
    assert result.model_invocations == 1


def test_objective_ids_are_stable_and_application_owned():
    values = ("question", "objective", "explicit_user")
    assert stable_objective_id(
        values[0], values[1], provenance=values[2]
    ) == stable_objective_id(values[0], values[1], provenance=values[2])


def test_parsing_failure_is_explicit():
    with pytest.raises(AssessmentValidationError, match="parsing failed"):
        parse_research_assessment_output(
            {"parsing_error": ValueError("bad"), "parsed": None}
        )
