from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from aion.retrieval import (
    ContentSection,
    InspectedSource,
    SearchRequest,
    SearchResponse,
    SearchResult,
    SourceLocation,
    SourceReference,
    locations_from_search_result,
)
from aion.retrieval.inspection import SourceInspector


class FakeInspector:
    def inspect(self, source: SourceReference) -> InspectedSource:
        return InspectedSource(
            source=source,
            retrieval_method="provider_metadata",
            content_availability="metadata_only",
        )


def search_result(**updates):
    data = {
        "provider": "openalex",
        "source_id": "https://openalex.org/W123",
        "title": "A candidate work",
        "source_url": "https://openalex.org/W123",
        "source_type": "book",
        "doi": "https://doi.org/10.1234/EXAMPLE",
        "publication_year": 2021,
        "authors": ("A. Author",),
        "publication_source": "A Series",
    }
    data.update(updates)
    return SearchResult(**data)


def source_ref(**updates):
    return SourceReference.from_search_result(search_result(**updates))


def inspected(status, *, sections=(), **updates):
    data = {
        "source": source_ref(),
        "inspected_at": datetime(2026, 12, 16, tzinfo=UTC),
        "retrieval_method": "provider_inspection",
        "content_availability": status,
        "sections": tuple(sections),
    }
    data.update(updates)
    return InspectedSource(**data)


def test_source_reference_preserves_provider_scoped_identity_and_metadata():
    result = search_result(
        open_access={"is_oa": True, "oa_status": "green"}, is_retracted=False
    )
    reference = SourceReference.from_search_result(result)
    assert reference.provider_scoped_identity == (
        "openalex",
        "https://openalex.org/W123",
    )
    assert reference.doi == "10.1234/EXAMPLE"
    assert reference.title == result.title
    assert reference.canonical_url == result.source_url
    assert reference.source_type == "book"
    assert reference.publication_year == 2021
    assert reference.authors == ("A. Author",)
    assert reference.open_access == {"is_oa": True, "oa_status": "green"}
    assert reference.is_retracted is False
    assert reference.peer_review_status == "unknown"


def test_source_reference_checks_provider_context_and_does_not_collapse_ids():
    class Context:
        provider = "wikipedia"

    with pytest.raises(ValueError, match="does not match"):
        SourceReference.from_search_result(search_result(), Context())
    wikipedia = SearchResult(
        provider="wikipedia",
        source_id="W123",
        title="Another source",
        source_url="https://en.wikipedia.org/wiki/Another_source",
    )
    a = SourceReference.from_search_result(search_result(source_id="shared"))
    b = SourceReference.from_search_result(
        wikipedia.model_copy(update={"source_id": "shared"})
    )
    assert a.provider_source_id == b.provider_source_id == "shared"
    assert a.provider_scoped_identity != b.provider_scoped_identity


def test_source_reference_preserves_unknown_optional_metadata_and_missing_doi():
    result = SearchResult(
        provider="wikipedia",
        source_id="42",
        title="Page",
        source_url="https://en.wikipedia.org/wiki/Page",
    )
    ref = SourceReference.from_search_result(result)
    assert ref.doi is None
    assert ref.publication_year is None and ref.publication_date is None
    assert ref.authors is None and ref.publication_source is None
    assert ref.peer_review_status == "unknown"


def test_source_locations_keep_access_claim_provenance_and_license_unknown():
    candidate = search_result(
        open_access={"is_oa": True, "oa_url": "https://repo.example/item.pdf"}
    )
    canonical, oa = locations_from_search_result(candidate)
    assert canonical.url == candidate.source_url
    assert canonical.access_status == "unknown"
    assert canonical.expected_format == "unknown"
    assert canonical.license is None
    assert oa.url == "https://repo.example/item.pdf"
    assert oa.access_status == "provider_reported_open"
    assert oa.access_checked_at is None and oa.license is None
    assert oa.expected_format == "unknown" and oa.version == "unknown"
    assert "OpenAlex" in oa.provenance


def test_location_access_check_requires_timestamp_and_does_not_infer_license():
    with pytest.raises(ValidationError):
        SourceLocation(
            url="https://example.org/file",
            location_type="download",
            access_status="accessible_when_checked",
            provenance="test",
        )
    checked = SourceLocation(
        url="https://example.org/file",
        location_type="download",
        access_status="accessible_when_checked",
        access_checked_at=datetime(2026, 12, 16, tzinfo=UTC),
        provenance="HTTP GET 200",
    )
    assert checked.license is None
    assert checked.access_checked_at.utcoffset().total_seconds() == 0


def test_metadata_only_source_can_have_locations_but_no_sections():
    source = inspected(
        "metadata_only",
        locations=(
            SourceLocation(
                url="https://example.org",
                location_type="publisher_page",
                provenance="metadata",
            ),
        ),
    )
    assert source.sections == ()
    assert source.content_availability == "metadata_only"
    with pytest.raises(ValidationError, match="metadata_only"):
        inspected(
            "metadata_only",
            sections=[
                ContentSection(section_id="s", section_type="abstract", text="text")
            ],
        )


def test_search_excerpt_and_abstract_are_distinct_content_states():
    snippet = ContentSection(
        section_id="snippet-1",
        section_type="search_snippet",
        text="Short search text",
        truncated=True,
    )
    excerpt_source = inspected("search_excerpt_only", sections=[snippet])
    assert excerpt_source.sections[0].section_type == "search_snippet"
    with pytest.raises(ValidationError, match="search_excerpt_only"):
        inspected(
            "search_excerpt_only",
            sections=[
                ContentSection(section_id="a", section_type="abstract", text="Abstract")
            ],
        )

    abstract = ContentSection(
        section_id="abstract-1", section_type="abstract", text="Abstract text"
    )
    abstract_source = inspected("abstract_available", sections=[abstract])
    assert abstract_source.content_availability == "abstract_available"
    assert abstract_source.document_content_complete is None
    with pytest.raises(ValidationError, match="abstract_available"):
        inspected("abstract_available")


def test_partial_document_content_is_explicit_and_carries_pages_and_truncation():
    section = ContentSection(
        section_id="page-3",
        section_type="document_text",
        heading=None,
        text="Extracted page text…",
        page_start=3,
        page_end=3,
        source_location_url="https://repo.example/file.pdf",
        truncated=True,
    )
    source = inspected(
        "partial_document_content",
        sections=[section],
        document_content_complete=False,
        limitations=("Only one page was extracted.",),
    )
    assert source.sections[0].page_start == 3
    assert source.sections[0].truncated is True
    with pytest.raises(ValidationError, match="completeness=False"):
        inspected("partial_document_content", sections=[section])


def test_full_document_requires_explicit_completeness_and_untruncated_document_sections():
    section = ContentSection(
        section_id="body-1",
        section_type="article_section",
        heading="Introduction",
        text="Complete section text",
        page_start=1,
        page_end=2,
    )
    full = inspected(
        "full_document_content", sections=[section], document_content_complete=True
    )
    assert full.document_content_complete is True
    with pytest.raises(ValidationError, match="completeness=True"):
        inspected("full_document_content", sections=[section])
    partial = section.model_copy(update={"truncated": True})
    with pytest.raises(ValidationError, match="truncated sections"):
        inspected(
            "full_document_content", sections=[partial], document_content_complete=True
        )


def test_content_unavailable_requires_limitation_but_can_keep_known_location():
    location = SourceLocation(
        url="https://publisher.example/paywall",
        location_type="publisher_page",
        provenance="provider metadata",
    )
    record = inspected(
        "content_unavailable",
        locations=[location],
        limitations=("Access denied when checked.",),
    )
    assert record.sections == ()
    with pytest.raises(ValidationError, match="requires a limitation"):
        inspected("content_unavailable")
    with pytest.raises(ValidationError, match="cannot contain content"):
        inspected(
            "content_unavailable",
            sections=[
                ContentSection(section_id="s", section_type="description", text="text")
            ],
            limitations=("blocked",),
        )


def test_section_ids_and_page_ranges_are_validated():
    with pytest.raises(ValidationError, match="unique"):
        inspected(
            "search_excerpt_only",
            sections=[
                ContentSection(
                    section_id="same", section_type="search_snippet", text="one"
                ),
                ContentSection(
                    section_id="same", section_type="search_snippet", text="two"
                ),
            ],
        )
    with pytest.raises(ValidationError, match="supplied together"):
        ContentSection(
            section_id="bad", section_type="document_text", text="x", page_start=2
        )
    with pytest.raises(ValidationError, match="greater than"):
        ContentSection(
            section_id="bad",
            section_type="document_text",
            text="x",
            page_start=3,
            page_end=2,
        )


def test_inspected_source_round_trip_and_utc_normalization():
    record = inspected(
        "partial_document_content",
        sections=[
            ContentSection(
                section_id="p1",
                section_type="document_text",
                text="Some content",
                page_start=1,
                page_end=1,
            )
        ],
        document_content_complete=False,
        locations=locations_from_search_result(search_result()),
        limitations=("The rest of the work was not retrieved.",),
    )
    encoded = record.model_dump_json()
    restored = InspectedSource.model_validate_json(encoded)
    assert restored == record
    assert restored.inspected_at.utcoffset().total_seconds() == 0


def test_search_contract_compatibility_and_fake_inspector_protocol():
    result = search_result()
    response = SearchResponse(
        provider="openalex", query="q", requested_limit=1, results=(result,)
    )
    ref = SourceReference.from_search_result(response.results[0])
    inspector: SourceInspector = FakeInspector()
    inspected_source = inspector.inspect(ref)
    assert inspected_source.source == ref
    assert response.results[0].excerpt is None
    assert inspected_source.content_availability == "metadata_only"
    assert SearchRequest(query="q").query == response.query
