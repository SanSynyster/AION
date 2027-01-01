"""Run-scoped in-memory state for discovered and inspected sources."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from aion.retrieval.document_fetch import sanitize_url
from aion.retrieval.document_inspection import LocationSelection
from aion.retrieval.documents import (
    ContentSection,
    InspectedSource,
    SourceReference,
    locations_from_search_result,
)
from aion.retrieval.errors import UnknownSectionError, UnknownSourceError
from aion.retrieval.schemas import SearchResponse, SearchResult

DOCUMENT_SECTION_TYPES = {"article_section", "document_text"}


@dataclass
class SourceWorkspaceEntry:
    """One provider-scoped source and its current content/provenance state."""

    key: str
    reference: SourceReference
    origin: str
    provenance: list[dict[str, object]]
    inspected: InspectedSource
    provider_inspected: bool = False
    selected_location: LocationSelection | None = None
    document_retrieved: bool = False
    document_attempts: int = 0
    last_document_outcome: str | None = None
    document_error_category: str | None = None


class SourceWorkspaceEntrySnapshot(BaseModel):
    """Validated application state for one mutable workspace entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    reference: SourceReference
    origin: str
    provenance: tuple[dict[str, object], ...]
    inspected: InspectedSource
    provider_inspected: bool = False
    selected_location: LocationSelection | None = None
    document_retrieved: bool = False
    document_attempts: StrictInt = Field(ge=0)
    last_document_outcome: str | None = None
    document_error_category: str | None = None


class SourceWorkspaceSnapshot(BaseModel):
    """JSON-compatible snapshot; runtime providers and clients are excluded."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_document_attempts: StrictInt = Field(ge=0)
    run_id: str
    entries: tuple[SourceWorkspaceEntrySnapshot, ...] = ()
    counters: dict[
        Literal[
            "search_requests",
            "inspections_requested",
            "inspections_reused",
            "document_attempts",
            "document_http_requests",
            "document_reuses",
            "successful_tools",
            "failed_tools",
            "model_facing_characters",
            "sections_read",
            "sources_retrieved",
            "inspection_http_requests",
            "search_http_requests",
        ],
        StrictInt,
    ] = Field(default_factory=dict)
    tools: dict[str, StrictInt] = Field(default_factory=dict)
    events: tuple[dict[str, object], ...] = ()

    @field_validator("counters")
    @classmethod
    def counters_are_nonnegative(cls, value):
        if any(count < 0 for count in value.values()):
            raise ValueError("workspace counters must be nonnegative")
        return value

    @field_validator("tools")
    @classmethod
    def tool_counts_are_nonnegative(cls, value):
        if any(count < 0 for count in value.values()):
            raise ValueError("workspace tool counts must be nonnegative")
        return value


@dataclass
class SourceWorkspace:
    """Mutable only for one synchronous graph invocation; never process-global."""

    max_document_attempts: int = 2
    run_id: str = field(default_factory=lambda: uuid4().hex)
    entries: dict[str, SourceWorkspaceEntry] = field(default_factory=dict)
    search_requests: int = 0
    inspections_requested: int = 0
    inspections_reused: int = 0
    document_attempts: int = 0
    document_http_requests: int = 0
    document_reuses: int = 0
    tools: dict[str, int] = field(default_factory=dict)
    successful_tools: int = 0
    failed_tools: int = 0
    model_facing_characters: int = 0
    sections_read: int = 0
    sources_retrieved: int = 0
    inspection_http_requests: int = 0
    search_http_requests: int = 0
    events: list[dict[str, object]] = field(default_factory=list)

    def snapshot(self) -> SourceWorkspaceSnapshot:
        """Capture application state without persisting runtime dependencies."""
        counters = {
            name: getattr(self, name)
            for name in (
                "search_requests",
                "inspections_requested",
                "inspections_reused",
                "document_attempts",
                "document_http_requests",
                "document_reuses",
                "successful_tools",
                "failed_tools",
                "model_facing_characters",
                "sections_read",
                "sources_retrieved",
                "inspection_http_requests",
                "search_http_requests",
            )
        }
        return SourceWorkspaceSnapshot(
            max_document_attempts=self.max_document_attempts,
            run_id=self.run_id,
            entries=tuple(
                SourceWorkspaceEntrySnapshot(
                    key=entry.key,
                    reference=entry.reference,
                    origin=entry.origin,
                    provenance=tuple(entry.provenance),
                    inspected=entry.inspected,
                    provider_inspected=entry.provider_inspected,
                    selected_location=entry.selected_location,
                    document_retrieved=entry.document_retrieved,
                    document_attempts=entry.document_attempts,
                    last_document_outcome=entry.last_document_outcome,
                    document_error_category=entry.document_error_category,
                )
                for entry in self.entries.values()
            ),
            counters=counters,
            tools=dict(self.tools),
            events=tuple(self.events),
        )

    @classmethod
    def from_snapshot(cls, snapshot: SourceWorkspaceSnapshot) -> SourceWorkspace:
        """Reconstruct entries from validated source and content contracts."""
        workspace = cls(
            max_document_attempts=snapshot.max_document_attempts, run_id=snapshot.run_id
        )
        for item in snapshot.entries:
            expected_key = (
                f"{item.reference.provider}:{item.reference.provider_source_id}"
            )
            if item.key != expected_key or item.inspected.source != item.reference:
                raise ValueError("workspace source identity is inconsistent")
            if item.key in workspace.entries:
                raise ValueError("duplicate workspace source identity")
            workspace.seed(item.reference, "restored validated session snapshot")
            entry = workspace.resolve(item.key)
            workspace.replace_inspection(entry, item.inspected)
            if (
                item.selected_location is not None
                and item.selected_location.location not in item.inspected.locations
            ):
                raise ValueError("selected location is absent from inspected source")
            entry.origin = item.origin
            entry.provenance = [dict(row) for row in item.provenance]
            entry.provider_inspected = item.provider_inspected
            entry.selected_location = item.selected_location
            entry.document_retrieved = item.document_retrieved
            entry.document_attempts = item.document_attempts
            entry.last_document_outcome = item.last_document_outcome
            entry.document_error_category = item.document_error_category
        for name, value in snapshot.counters.items():
            if not hasattr(workspace, name):
                raise ValueError(f"unknown workspace counter: {name}")
            setattr(workspace, name, value)
        workspace.tools = dict(snapshot.tools)
        workspace.events = [dict(row) for row in snapshot.events]
        return workspace

    def _key(self, reference: SourceReference) -> str:
        return f"{reference.provider}:{reference.provider_source_id}"

    def seed(self, reference: SourceReference, provenance: str) -> str:
        """Register an explicitly seeded source without claiming discovery."""
        key = self._key(reference)
        if key in self.entries:
            raise ValueError(f"duplicate source identity in run workspace: {key}")
        source = InspectedSource(
            source=reference,
            retrieval_method="manual_entry",
            content_availability="metadata_only",
            limitations=(
                "Source identity was explicitly seeded for this run; provider inspection has not yet occurred.",
            ),
        )
        self.entries[key] = SourceWorkspaceEntry(
            key=key,
            reference=reference,
            origin="seeded",
            provenance=[{"type": "seeded", "detail": provenance}],
            inspected=source,
        )
        return key

    def register_search(self, response: SearchResponse) -> tuple[str, ...]:
        """Register successful candidates and their query provenance."""
        keys: list[str] = []
        for index, result in enumerate(response.results, 1):
            reference = SourceReference.from_search_result(result)
            key = self._key(reference)
            section = _search_section(result, index)
            if section is None:
                availability = "metadata_only"
                sections: tuple[ContentSection, ...] = ()
            elif section.section_type == "abstract":
                availability, sections = "abstract_available", (section,)
            else:
                availability, sections = "search_excerpt_only", (section,)
            inspected = InspectedSource(
                source=reference,
                inspected_at=response.retrieved_at,
                retrieval_method="search_result",
                content_availability=availability,
                locations=locations_from_search_result(result),
                sections=sections,
                limitations=(
                    "Search results are candidate sources; they have not been independently verified.",
                ),
            )
            entry = self.entries.get(key)
            provenance = {
                "type": "search_result",
                "provider": response.provider,
                "query": response.query,
                "retrieved_at": response.retrieved_at.isoformat(),
                "rank": index,
            }
            if entry is None:
                entry = SourceWorkspaceEntry(
                    key=key,
                    reference=reference,
                    origin="discovered",
                    provenance=[provenance],
                    inspected=inspected,
                )
                self.entries[key] = entry
            else:
                entry.provenance.append(provenance)
                # A successful search may enrich a seeded/source entry, but it
                # cannot overwrite provider-inspected content.
                if not entry.provider_inspected and entry.origin not in {
                    "seeded",
                    "canonical_corpus",
                }:
                    entry.reference = reference
                    entry.inspected = inspected
                    entry.origin = "discovered"
            keys.append(key)
        self.sources_retrieved = sum(
            entry.origin == "discovered" for entry in self.entries.values()
        )
        return tuple(keys)

    def resolve(self, source_id: str) -> SourceWorkspaceEntry:
        """Resolve only identifiers present in this run's workspace."""
        key = source_id.strip()
        if key not in self.entries:
            raise UnknownSourceError("workspace", "source ID is not known in this run")
        return self.entries[key]

    def replace_inspection(
        self, entry: SourceWorkspaceEntry, inspected: InspectedSource
    ) -> None:
        entry.inspected = inspected
        entry.reference = inspected.source
        entry.provider_inspected = True

    def register_canonical_source(
        self, inspected: InspectedSource, *, provenance: dict[str, object]
    ) -> str:
        """Expose authenticated corpus source metadata to the synthesis workspace.

        Corpus evidence can be registered without a preceding Phase 1 source
        inspection. Keep that evidence resolvable by the existing synthesis
        boundary while preserving any richer provider-inspected workspace entry.
        """
        key = self._key(inspected.source)
        entry = self.entries.get(key)
        if entry is None:
            self.entries[key] = SourceWorkspaceEntry(
                key=key,
                reference=inspected.source,
                origin="canonical_corpus",
                provenance=[dict(provenance)],
                inspected=inspected,
            )
        else:
            entry.provenance.append(dict(provenance))
            if not entry.provider_inspected:
                entry.inspected = inspected
                entry.reference = inspected.source
                entry.origin = "canonical_corpus"
        return key

    def find_section(
        self, entry: SourceWorkspaceEntry, section_id: str
    ) -> ContentSection:
        for section in entry.inspected.sections:
            if section.section_id == section_id:
                return section
        raise UnknownSectionError(
            "workspace", "section ID is not present for this source"
        )

    def record_tool(self, name: str, *, success: bool, content: str) -> None:
        self.tools[name] = self.tools.get(name, 0) + 1
        self.successful_tools += int(success)
        self.failed_tools += int(not success)
        self.model_facing_characters += len(content)

    def summary(self) -> dict[str, object]:
        """Serialize compact workspace inventory; full text stays in memory."""
        sources = []
        for key, entry in self.entries.items():
            source = entry.inspected
            sources.append(
                {
                    "source_id": key,
                    "origin": entry.origin,
                    "provenance": list(entry.provenance),
                    "title": source.source.title,
                    "canonical_url": sanitize_url(source.source.canonical_url),
                    "doi": source.source.doi,
                    "source_type": source.source.source_type,
                    "publication_year": source.source.publication_year,
                    "publication_date": source.source.publication_date,
                    "authors": source.source.authors,
                    "publication_source": source.source.publication_source,
                    "open_access": source.source.open_access,
                    "is_retracted": source.source.is_retracted,
                    "peer_review_status": source.source.peer_review_status,
                    "content_availability": source.content_availability,
                    "retrieval_method": source.retrieval_method,
                    "inspected_at": source.inspected_at.isoformat(),
                    "revision_id": source.revision_id,
                    "revision_timestamp": (
                        source.revision_timestamp.isoformat()
                        if source.revision_timestamp is not None
                        else None
                    ),
                    "provider_usage_value": (
                        str(source.provider_usage_value)
                        if source.provider_usage_value is not None
                        else None
                    ),
                    "provider_usage_unit": source.provider_usage_unit,
                    "provider_request_count": source.provider_request_count,
                    "provider_response_bytes": source.response_bytes,
                    "provider_http_statuses": source.http_statuses,
                    "provider_request_latencies_ms": source.request_latencies_ms,
                    "document_format": source.document_format,
                    "document_title": source.document_title,
                    "document_page_count": source.document_page_count,
                    "document_pages_processed": source.document_pages_processed,
                    "document_extracted_characters": source.document_extracted_characters,
                    "document_retained_characters": source.document_retained_characters,
                    "document_truncated": source.document_truncated,
                    "locations": [
                        {
                            "url": sanitize_url(location.url),
                            "type": location.location_type,
                            "format": location.expected_format,
                            "access": location.access_status,
                            "version": location.version,
                            "license": location.license,
                        }
                        for location in source.locations
                    ],
                    "sections": [
                        {
                            "section_id": section.section_id,
                            "section_type": section.section_type,
                            "heading": section.heading,
                            "page_start": section.page_start,
                            "page_end": section.page_end,
                            "characters": len(section.text),
                            "truncated": section.truncated,
                        }
                        for section in source.sections
                    ],
                    "limitations": list(source.limitations),
                    "document_attempts": entry.document_attempts,
                    "document_retrieved": entry.document_retrieved,
                    "last_document_outcome": entry.last_document_outcome,
                    "document_error_category": entry.document_error_category,
                }
            )
        return {
            "run_id": self.run_id,
            "counters": {
                "search_requests": self.search_requests,
                "inspections_requested": self.inspections_requested,
                "inspections_reused": self.inspections_reused,
                "document_acquisition_attempts": self.document_attempts,
                "document_http_requests": self.document_http_requests,
                "search_http_requests": self.search_http_requests,
                "inspection_http_requests": self.inspection_http_requests,
                "document_reuses": self.document_reuses,
                "sources": self.sources_retrieved,
                "seeded_sources": sum(
                    entry.origin == "seeded" for entry in self.entries.values()
                ),
                "extracted_documents": sum(
                    item.document_retrieved for item in self.entries.values()
                ),
                "sections_read": self.sections_read,
                "model_facing_tool_characters": self.model_facing_characters,
                "tool_calls": sum(self.tools.values()),
                "tools": dict(self.tools),
                "successful_tools": self.successful_tools,
                "failed_tools": self.failed_tools,
            },
            "sources": sources,
            "events": list(self.events),
            "captured_at": datetime.now(UTC).isoformat(),
        }


def _search_section(result: SearchResult, rank: int) -> ContentSection | None:
    if result.excerpt is None:
        return None
    section_type = "abstract" if result.excerpt_type == "abstract" else "search_snippet"
    return ContentSection(
        section_id=f"search-{rank:03d}",
        section_type=section_type,
        text=result.excerpt,
        source_location_url=result.source_url,
    )
