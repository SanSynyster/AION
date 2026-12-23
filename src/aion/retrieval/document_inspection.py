"""Location selection and assembly of fetched document text into source records."""

import re
from datetime import UTC
from pathlib import PurePosixPath
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict

from aion.retrieval.document_extraction import DocumentExtractionResult
from aion.retrieval.document_fetch import DocumentPayload
from aion.retrieval.documents import ContentSection, InspectedSource, SourceLocation
from aion.retrieval.errors import RetrievalError


class LocationSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    location: SourceLocation
    rationale: str


def _document_format_hint(location: SourceLocation) -> str | None:
    if location.expected_format in {"html", "pdf"}:
        return location.expected_format
    path = PurePosixPath(urlsplit(location.url).path)
    if path.suffix.casefold() == ".pdf":
        return "pdf"
    return None


def select_document_location(
    source: InspectedSource,
) -> LocationSelection | None:
    """Choose one suitable reported document location by explicit simple ranking."""
    ranked: list[tuple[tuple[int, ...], int, SourceLocation, str]] = []
    access_rank = {
        "accessible_when_checked": 3,
        "provider_reported_open": 2,
        "unknown": 1,
        "provider_reported_closed": 0,
        "unavailable_when_checked": 0,
    }
    role_rank = {
        "repository_copy": 4,
        "open_access_copy": 4,
        "download": 4,
        "publisher_page": 3,
        "canonical_source": 2,
        "other": 1,
    }
    version_rank = {
        "published_version": 3,
        "accepted_manuscript": 2,
        "preprint": 1,
        "submitted_manuscript": 1,
        "unknown": 0,
    }
    for index, location in enumerate(source.locations):
        if location.access_status in {
            "provider_reported_closed",
            "unavailable_when_checked",
        }:
            continue
        parsed = urlsplit(location.url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
        ):
            continue
        fmt = _document_format_hint(location)
        if fmt is None:
            continue
        rank = (
            access_rank[location.access_status],
            role_rank[location.location_type],
            2 if fmt == "pdf" else 1,
            version_rank[location.version],
            int(location.license is not None),
        )
        rationale = (
            f"Selected {fmt.upper()} {location.location_type}; access status is "
            f"{location.access_status}, version is {location.version}, and license "
            f"{'is reported' if location.license else 'is unknown'}."
        )
        ranked.append((rank, -index, location, rationale))
    if not ranked:
        return None
    _, _, location, rationale = max(ranked, key=lambda item: (item[0], item[1]))
    if location.access_status == "provider_reported_open":
        rationale += " Provider-reported openness is not a successful access check."
    return LocationSelection(location=location, rationale=rationale)


def _normalize_title(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def _retained_state(sections: tuple[ContentSection, ...]) -> str:
    types = {section.section_type for section in sections}
    if types.intersection({"article_section", "document_text"}):
        return "partial_document_content"
    if "abstract" in types:
        return "abstract_available"
    if "search_snippet" in types:
        return "search_excerpt_only"
    if sections:
        return "search_excerpt_only"
    return "content_unavailable"


def assemble_document_inspection(
    base: InspectedSource,
    selection: LocationSelection,
    payload: DocumentPayload,
    extraction: DocumentExtractionResult,
) -> InspectedSource:
    """Append extracted sections and observations while preserving source identity."""
    matched = None
    if extraction.document_title:
        matched = _normalize_title(extraction.document_title) == _normalize_title(
            base.source.title
        )
    limitations = [
        limitation
        for limitation in base.limitations
        if limitation
        != "OpenAlex open-access metadata is provider-reported; listed locations were not requested."
    ]
    if base.source.provider == "openalex":
        limitations.append(
            "OpenAlex access metadata remains provider-reported; the selected location was requested, while other listed locations were not tested."
        )
    limitations.extend(extraction.limitations)
    limitations.append(
        "The retrieved document is associated through the selected source location; its identity was not independently verified against the intellectual work."
    )
    if matched is False:
        limitations.append(
            f"Observed document title differs from source title: {extraction.document_title!r}."
        )
    observed_location = payload.source_location.model_copy(
        update={
            "url": payload.final_url,
            "location_type": "download",
            "expected_format": payload.detected_format,
            "access_status": "accessible_when_checked",
            "access_checked_at": payload.retrieved_at,
            "provenance": (
                f"Fetched from selected location ({selection.rationale}); HTTP "
                f"{payload.response_status}, {payload.redirect_count} redirect(s)."
            ),
        }
    )
    sections = base.sections + extraction.sections
    if extraction.sections:
        availability = "partial_document_content"
        document_complete = False
    else:
        availability = _retained_state(base.sections)
        document_complete = (
            False if availability == "partial_document_content" else None
        )
    return base.model_copy(
        update={
            "inspected_at": payload.retrieved_at.astimezone(UTC),
            "retrieval_method": "html_fetch"
            if payload.detected_format == "html"
            else "pdf_fetch",
            "content_availability": availability,
            "sections": sections,
            "document_content_complete": document_complete,
            "locations": base.locations + (observed_location,),
            "limitations": tuple(dict.fromkeys(limitations)),
            "document_title": extraction.document_title,
            "document_format": extraction.document_format,
            "document_page_count": extraction.page_count,
            "document_pages_processed": extraction.pages_processed,
            "document_extracted_characters": extraction.extracted_character_count,
            "document_retained_characters": extraction.retained_character_count,
            "document_truncated": extraction.truncated,
            "document_title_matches_source": matched,
        }
    )


def preserve_document_failure(
    base: InspectedSource, error: RetrievalError
) -> InspectedSource:
    """Keep existing metadata/abstract/snippet while recording safe failure facts."""
    details = [
        f"Document retrieval failed with {type(error).__name__}.",
    ]
    if error.status_code is not None:
        details.append(f"HTTP status: {error.status_code}.")
    retry_after = getattr(error, "retry_after", None)
    if retry_after is not None:
        details.append(f"Retry-After: {retry_after}.")
    limitations = tuple(dict.fromkeys((*base.limitations, " ".join(details))))
    availability = base.content_availability
    if availability == "metadata_only":
        availability = "content_unavailable"
    return base.model_copy(
        update={
            "content_availability": availability,
            "limitations": limitations,
            "document_content_complete": base.document_content_complete,
        }
    )
