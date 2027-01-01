"""Provider-independent source, location, and inspected-content contracts."""

from datetime import UTC, date, datetime
from decimal import Decimal
from math import isfinite
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from aion.retrieval.protocols import SearchProvider
from aion.retrieval.schemas import SearchResult

ProviderKey = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ContentAvailability = Literal[
    "metadata_only",
    "search_excerpt_only",
    "abstract_available",
    "partial_document_content",
    "full_document_content",
    "content_unavailable",
]
SectionType = Literal[
    "search_snippet",
    "abstract",
    "description",
    "article_section",
    "document_text",
    "hotpotqa_candidate_sentence",
]


class SourceReference(BaseModel):
    """Provider-scoped identity and available bibliographic metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: ProviderKey
    provider_source_id: NonEmptyText
    title: NonEmptyText
    canonical_url: NonEmptyText
    doi: NonEmptyText | None = None
    source_type: str | None = None
    publication_year: int | None = None
    publication_date: date | None = None
    authors: tuple[str, ...] | None = None
    publication_source: str | None = None
    open_access: dict[str, object] | None = None
    is_retracted: bool | None = None
    peer_review_status: Literal["peer_reviewed", "not_peer_reviewed", "unknown"] = (
        "unknown"
    )

    @property
    def provider_scoped_identity(self) -> tuple[str, str]:
        """Identity is the pair; provider source IDs are not globally unique."""
        return self.provider, self.provider_source_id

    @classmethod
    def from_search_result(
        cls,
        result: SearchResult,
        provider_context: SearchProvider | None = None,
    ) -> "SourceReference":
        if (
            provider_context is not None
            and provider_context.provider != result.provider
        ):
            raise ValueError("provider context does not match SearchResult.provider")
        doi = result.doi
        if doi is not None:
            doi = doi.strip()
            for prefix in ("https://doi.org/", "http://doi.org/"):
                if doi.lower().startswith(prefix):
                    doi = doi[len(prefix) :]
                    break
        return cls(
            provider=result.provider,
            provider_source_id=result.source_id,
            title=result.title,
            canonical_url=result.source_url,
            doi=doi or None,
            source_type=result.source_type,
            publication_year=result.publication_year,
            publication_date=result.publication_date,
            authors=result.authors,
            publication_source=result.publication_source,
            open_access=result.open_access,
            is_retracted=result.is_retracted,
            # SearchResult has no peer-review assertion; never infer one.
            peer_review_status="unknown",
        )


class SourceLocation(BaseModel):
    """A possible content URL plus what is and is not known about access."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    url: NonEmptyText
    location_type: Literal[
        "canonical_source",
        "publisher_page",
        "repository_copy",
        "open_access_copy",
        "download",
        "other",
    ]
    expected_format: Literal["html", "pdf", "xml", "plain_text", "unknown"] = "unknown"
    access_status: Literal[
        "provider_reported_open",
        "provider_reported_closed",
        "accessible_when_checked",
        "unavailable_when_checked",
        "unknown",
    ] = "unknown"
    access_checked_at: datetime | None = None
    version: Literal[
        "published_version",
        "accepted_manuscript",
        "submitted_manuscript",
        "preprint",
        "unknown",
    ] = "unknown"
    license: str | None = None
    provenance: NonEmptyText

    @field_validator("access_checked_at")
    @classmethod
    def checked_time_is_utc(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("access_checked_at must be timezone-aware")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def access_observation_is_consistent(self):
        checked = self.access_status in {
            "accessible_when_checked",
            "unavailable_when_checked",
        }
        if checked != (self.access_checked_at is not None):
            raise ValueError("checked access status requires access_checked_at only")
        return self


def locations_from_search_result(result: SearchResult) -> tuple[SourceLocation, ...]:
    """Project reported candidate locations without claiming they are reachable."""
    locations = [
        SourceLocation(
            url=result.source_url,
            location_type="canonical_source",
            expected_format="unknown",
            access_status="unknown",
            provenance=f"{result.provider} SearchResult.source_url",
        )
    ]
    oa_url = result.open_access.get("oa_url") if result.open_access else None
    if isinstance(oa_url, str) and oa_url.strip() and oa_url != result.source_url:
        locations.append(
            SourceLocation(
                url=oa_url,
                location_type="open_access_copy",
                expected_format="unknown",
                access_status="provider_reported_open",
                version="unknown",
                license=None,
                provenance="OpenAlex SearchResult.open_access.oa_url",
            )
        )
    return tuple(locations)


class ContentSection(BaseModel):
    """A section of obtained content, with only observed structure recorded."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    section_id: NonEmptyText
    section_type: SectionType
    text: NonEmptyText
    heading: NonEmptyText | None = None
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    source_location_url: NonEmptyText | None = None
    truncated: bool = False

    @model_validator(mode="after")
    def page_range_is_consistent(self):
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError("page_start and page_end must be supplied together")
        if self.page_start is not None and self.page_end < self.page_start:
            raise ValueError("page_end must be greater than or equal to page_start")
        return self


class InspectedSource(BaseModel):
    """An honest inspection record: metadata, content, provenance and limits."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: SourceReference
    resolved_source: SourceReference | None = None
    inspected_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    revision_id: str | None = None
    canonical_revision_id: str | None = None
    revision_timestamp: datetime | None = None
    provider_usage_value: Decimal | None = Field(default=None, ge=0)
    provider_usage_unit: Literal["USD"] | None = None
    provider_request_count: int | None = Field(default=None, ge=1)
    response_bytes: int | None = Field(default=None, ge=0)
    request_latencies_ms: tuple[float, ...] | None = None
    http_statuses: tuple[int, ...] | None = None
    document_title: str | None = None
    document_format: Literal["html", "pdf"] | None = None
    document_page_count: int | None = Field(default=None, ge=0)
    document_pages_processed: int | None = Field(default=None, ge=0)
    document_extracted_characters: int | None = Field(default=None, ge=0)
    document_retained_characters: int | None = Field(default=None, ge=0)
    document_truncated: bool | None = None
    document_title_matches_source: bool | None = None
    retrieval_method: Literal[
        "search_result",
        "provider_metadata",
        "provider_inspection",
        "html_fetch",
        "pdf_fetch",
        "manual_entry",
        "unknown",
    ]
    content_availability: ContentAvailability
    locations: tuple[SourceLocation, ...] = ()
    sections: tuple[ContentSection, ...] = ()
    document_content_complete: bool | None = None
    limitations: tuple[NonEmptyText, ...] = ()

    @field_validator("inspected_at")
    @classmethod
    def inspected_time_is_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("inspected_at must be timezone-aware")
        return value.astimezone(UTC)

    @field_validator("revision_timestamp")
    @classmethod
    def revision_time_is_utc(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("revision_timestamp must be timezone-aware")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def provider_usage_is_consistent(self):
        if (self.provider_usage_value is None) != (self.provider_usage_unit is None):
            raise ValueError("provider usage value and unit must be supplied together")
        if self.request_latencies_ms is not None:
            if any(
                not isfinite(value) or value < 0 for value in self.request_latencies_ms
            ):
                raise ValueError("request latencies must be finite and nonnegative")
            if (
                self.provider_request_count is not None
                and len(self.request_latencies_ms) != self.provider_request_count
            ):
                raise ValueError(
                    "request latency count must match provider request count"
                )
        if self.http_statuses is not None:
            if any(status < 100 or status > 599 for status in self.http_statuses):
                raise ValueError("HTTP statuses must be valid status codes")
            if (
                self.provider_request_count is not None
                and len(self.http_statuses) != self.provider_request_count
            ):
                raise ValueError("HTTP status count must match provider request count")
        return self

    @model_validator(mode="after")
    def content_state_matches_sections(self):
        if (
            self.resolved_source is not None
            and self.resolved_source.provider != self.source.provider
        ):
            raise ValueError("resolved source must use the requested provider")
        ids = [section.section_id for section in self.sections]
        if len(ids) != len(set(ids)):
            raise ValueError("section_id values must be unique within a source")
        document_metrics = (
            self.document_page_count,
            self.document_pages_processed,
            self.document_extracted_characters,
            self.document_retained_characters,
            self.document_truncated,
        )
        if self.document_format is None and any(
            value is not None for value in document_metrics
        ):
            raise ValueError("document metrics require a detected document format")
        if self.document_format == "html" and (
            self.document_page_count is not None
            or self.document_pages_processed is not None
        ):
            raise ValueError("HTML document cannot carry PDF page metrics")
        if self.document_format == "pdf" and (
            (self.document_page_count is None)
            != (self.document_pages_processed is None)
        ):
            raise ValueError("PDF page counts must be both known or both unknown")
        if (
            self.document_page_count is not None
            and self.document_pages_processed is not None
            and self.document_pages_processed > self.document_page_count
        ):
            raise ValueError("processed page count cannot exceed available pages")
        if (
            self.document_extracted_characters is not None
            and self.document_retained_characters is not None
            and self.document_retained_characters > self.document_extracted_characters
        ):
            raise ValueError("retained characters cannot exceed extracted characters")
        types = {section.section_type for section in self.sections}
        document_types = {
            "article_section",
            "document_text",
            "hotpotqa_candidate_sentence",
        }
        has_document = bool(types & document_types)
        status = self.content_availability

        if status == "metadata_only":
            if self.sections or self.document_content_complete is not None:
                raise ValueError("metadata_only cannot contain content sections")
        elif status == "content_unavailable":
            if self.sections or self.document_content_complete is not None:
                raise ValueError("content_unavailable cannot contain content sections")
            if not self.limitations:
                raise ValueError("content_unavailable requires a limitation reason")
        elif status == "search_excerpt_only":
            if "search_snippet" not in types or has_document or "abstract" in types:
                raise ValueError("search_excerpt_only requires snippets only")
            if self.document_content_complete is not None:
                raise ValueError("excerpt-only state has no document completeness")
        elif status == "abstract_available":
            if "abstract" not in types or has_document:
                raise ValueError(
                    "abstract_available requires an abstract, not document sections"
                )
            if self.document_content_complete is not None:
                raise ValueError(
                    "abstract availability does not establish document completeness"
                )
        elif status == "partial_document_content":
            if not has_document or self.document_content_complete is not False:
                raise ValueError(
                    "partial content requires document sections and completeness=False"
                )
        elif status == "full_document_content":
            if not has_document or self.document_content_complete is not True:
                raise ValueError(
                    "full content requires document sections and completeness=True"
                )
            if any(
                section.truncated
                for section in self.sections
                if section.section_type in document_types
            ):
                raise ValueError(
                    "full document content cannot contain truncated sections"
                )
        return self
