from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from aion.evidence import (
    EvidenceLink,
    EvidenceRecord,
    PassageReference,
    ResearchClaim,
    content_sha256,
    fingerprint_is_valid,
    make_evidence_record,
    make_passage_reference,
    source_identifier,
    verify_passage,
)
from aion.retrieval.documents import (
    ContentSection,
    InspectedSource,
    SourceLocation,
    SourceReference,
)


def source_with_section(
    provider="wikipedia",
    section_type="article_section",
    text="Café evidence: alpha beta gamma.",
    *,
    revision_id="rev-42",
    page=None,
    truncated=False,
    location=None,
):
    reference = SourceReference(
        provider=provider,
        provider_source_id="42",
        title="Synthetic source",
        canonical_url=f"https://{provider}.example/source/42",
    )
    section = ContentSection(
        section_id="section-1",
        section_type=section_type,
        text=text,
        page_start=page,
        page_end=page,
        source_location_url=location.url if location else None,
        truncated=truncated,
    )
    availability = {
        "abstract": "abstract_available",
        "article_section": "partial_document_content",
        "document_text": "partial_document_content",
        "hotpotqa_candidate_sentence": "partial_document_content",
    }[section_type]
    inspected = InspectedSource(
        source=reference,
        inspected_at=datetime(2026, 1, 1, tzinfo=UTC),
        revision_id=revision_id,
        retrieval_method="provider_inspection",
        content_availability=availability,
        sections=(section,),
        locations=(location,) if location else (),
        document_content_complete=False
        if availability == "partial_document_content"
        else None,
    )
    return inspected, section


def test_constructs_exact_unicode_span_with_provider_and_revision_provenance():
    inspected, section = source_with_section()
    start = section.text.index("Café")
    end = section.text.index(" beta")
    ref = make_passage_reference(inspected, section, start, end)
    passage = section.text[start:end]

    assert ref.source_id == "wikipedia:42"
    assert source_identifier(inspected) == ref.source_id
    assert ref.content_version_id == "revision:rev-42"
    assert ref.content_version_kind == "provider_revision"
    assert ref.start_offset == start and ref.end_offset == end
    assert len(passage) == end - start  # Python character offsets, not UTF-8 bytes.
    assert ref.section_sha256 == content_sha256(section.text)
    assert ref.passage_sha256 == content_sha256(passage)
    assert verify_passage(ref, inspected, section, passage)
    assert fingerprint_is_valid(ref.passage_sha256)


def test_passage_integrity_detects_changed_passage_and_changed_section():
    inspected, section = source_with_section()
    ref = make_passage_reference(inspected, section, 0, 4)
    assert not verify_passage(ref, inspected, section, "Café!")
    changed = section.model_copy(update={"text": "Changed extracted source."})
    assert not verify_passage(ref, inspected, changed, "Café")
    changed_source = inspected.model_copy(
        update={
            "source": inspected.source.model_copy(update={"provider_source_id": "99"})
        }
    )
    assert not verify_passage(ref, changed_source, section, "Café")
    assert content_sha256("same") == content_sha256("same")
    assert content_sha256("same") != content_sha256("Same")


@pytest.mark.parametrize("start,end", [(-1, 1), (1, 1), (2, 1), (0, 999)])
def test_invalid_empty_or_out_of_bounds_spans_are_rejected(start, end):
    inspected, section = source_with_section()
    with pytest.raises(ValueError, match="span"):
        make_passage_reference(inspected, section, start, end)


def test_offsets_reject_booleans_and_reference_rejects_bad_fingerprint():
    inspected, section = source_with_section()
    with pytest.raises(TypeError, match="integers"):
        make_passage_reference(inspected, section, True, 2)
    with pytest.raises(ValidationError):
        PassageReference.model_validate(
            make_passage_reference(inspected, section, 0, 4).model_dump()
            | {"passage_sha256": "not-a-digest"}
        )
    with pytest.raises(ValidationError):
        PassageReference.model_validate(
            make_passage_reference(inspected, section, 0, 4).model_dump()
            | {"start_offset": 4, "end_offset": 4}
        )


def test_provider_scoped_identity_and_metadata_only_version_fallback():
    wiki, wiki_section = source_with_section("wikipedia", revision_id=None)
    oa, oa_section = source_with_section("openalex", revision_id=None)
    wiki_ref = make_passage_reference(wiki, wiki_section, 0, 4)
    oa_ref = make_passage_reference(oa, oa_section, 0, 4)
    assert wiki_ref.source_id != oa_ref.source_id
    assert wiki_ref.content_version_kind == "section_content_sha256"
    assert wiki_ref.content_version_id.startswith("section-sha256:")


def test_abstract_provenance_and_reported_pdf_version_and_page():
    abstract_source, abstract = source_with_section(
        "openalex", "abstract", "Synthetic abstract text", revision_id=None
    )
    abstract_ref = make_passage_reference(abstract_source, abstract, 0, 8)
    assert abstract_ref.content_version_kind == "section_content_sha256"
    assert abstract_ref.page_number is None

    location = SourceLocation(
        url="https://repository.example/submitted.pdf",
        location_type="repository_copy",
        expected_format="pdf",
        version="submitted_manuscript",
        provenance="synthetic provider record",
    )
    pdf_source, pdf_page = source_with_section(
        "openalex",
        "document_text",
        "Page two passage.",
        revision_id=None,
        page=2,
        location=location,
    )
    pdf_ref = make_passage_reference(pdf_source, pdf_page, 0, len(pdf_page.text))
    assert pdf_ref.page_number == 2
    assert pdf_ref.source_location_url == location.url
    assert pdf_ref.content_version_kind == "reported_document_version"
    assert "submitted_manuscript" in pdf_ref.content_version_id


def test_canonical_hotpotqa_candidate_sentence_passage_type_is_accepted():
    inspected, section = source_with_section(
        "hotpotqa",
        "hotpotqa_candidate_sentence",
        "Canonical candidate sentence.",
        revision_id=None,
    )
    reference = make_passage_reference(inspected, section, 0, len(section.text))

    assert reference.section_type == "hotpotqa_candidate_sentence"
    assert verify_passage(reference, inspected, section, section.text)


def test_evidence_record_distinguishes_model_visible_from_application_content():
    inspected, section = source_with_section(truncated=True)
    now = datetime(2026, 2, 1, tzinfo=UTC)
    application = make_evidence_record(inspected, section, 0, 4, registered_at=now)
    visible = make_evidence_record(
        inspected,
        section,
        5,
        13,
        acquisition_method="model_section_read",
        presented_to_model=True,
        tool_call_id="tool-call-9",
        registered_at=now,
    )
    assert application.text == "Café"
    assert not application.presented_to_model
    assert application.section_was_truncated
    assert application.continuation_available
    assert visible.presented_to_model and visible.tool_call_id == "tool-call-9"
    assert visible.verify_text()
    restored = EvidenceRecord.model_validate_json(visible.model_dump_json())
    assert restored == visible
    assert restored.text == section.text[5:13]


def test_evidence_record_rejects_inconsistent_span_hash_and_visibility():
    inspected, section = source_with_section()
    record = make_evidence_record(inspected, section, 0, 4)
    with pytest.raises(ValidationError, match="fingerprint"):
        EvidenceRecord.model_validate(record.model_dump() | {"text": "Else"})
    with pytest.raises(ValidationError, match="model-visible"):
        EvidenceRecord.model_validate(
            record.model_dump() | {"presented_to_model": True}
        )
    with pytest.raises(ValueError, match="tool_call_id"):
        make_evidence_record(inspected, section, 0, 4, presented_to_model=True)


def test_claims_and_relationships_are_proposals_not_verified_results():
    claim = ResearchClaim(
        claim_id="claim-1",
        statement="The synthetic passage describes a process.",
        scope_or_qualification="In the supplied synthetic example.",
        research_question_id="question-1",
        proposed_by="test fixture",
    )
    link = EvidenceLink(
        claim_id=claim.claim_id,
        evidence_id="ev:synthetic",
        relationship="supports",
        rationale="The passage contains the relevant words.",
    )
    assert claim.statement
    assert link.assessment_status == "unassessed"
    assert EvidenceLink.model_validate_json(link.model_dump_json()) == link
    with pytest.raises(ValidationError):
        EvidenceLink.model_validate(
            link.model_dump() | {"assessment_status": "verified"}
        )
    with pytest.raises(ValidationError):
        EvidenceLink(claim_id="claim-1", evidence_id="ev-1", relationship="proves")


def test_deterministic_evidence_id_for_same_source_span():
    inspected, section = source_with_section()
    left = make_evidence_record(inspected, section, 0, 4)
    right = make_evidence_record(inspected, section, 0, 4)
    assert left.evidence_id == right.evidence_id
    assert left.passage == right.passage
