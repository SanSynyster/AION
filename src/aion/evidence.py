"""Provider-independent contracts for traceable, bounded research passages.

These models validate provenance shape and content integrity only. They do not
establish that a passage supports a claim or that a claim is true.
"""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StringConstraints,
    field_validator,
    model_validator,
)

from aion.retrieval.documents import ContentSection, InspectedSource, SourceReference

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Fingerprint = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


def content_sha256(text: str) -> str:
    """SHA-256 of the exact text encoded as UTF-8 (no normalization applied)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_identifier(source: InspectedSource) -> str:
    """Return the established provider-scoped identity, not a global identifier."""
    return f"{source.source.provider}:{source.source.provider_source_id}"


def _content_version(source: InspectedSource, section: ContentSection):
    section_hash = content_sha256(section.text)
    if source.canonical_revision_id:
        return (
            f"canonical-revision:{source.canonical_revision_id}",
            "canonical_revision",
        )
    if source.revision_id:
        return f"revision:{source.revision_id}", "provider_revision"
    location_version = next(
        (
            location.version
            for location in source.locations
            if section.source_location_url == location.url
            and location.version != "unknown"
        ),
        None,
    )
    if location_version:
        return (
            f"{location_version}:section-sha256:{section_hash}",
            "reported_document_version",
        )
    return f"section-sha256:{section_hash}", "section_content_sha256"


class PassageReference(BaseModel):
    """Identity and provenance for a half-open span in extracted section text.

    Offsets are zero-based Python Unicode-character indices into the exact
    ``ContentSection.text`` value. They are not byte positions or printed PDF
    positions. ``section_sha256`` fingerprints that exact section text.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: NonEmpty
    section_id: NonEmpty
    section_type: Literal[
        "search_snippet",
        "abstract",
        "description",
        "article_section",
        "document_text",
        "hotpotqa_candidate_sentence",
    ]
    content_version_id: NonEmpty
    content_version_kind: Literal[
        "provider_revision",
        "reported_document_version",
        "section_content_sha256",
        "canonical_revision",
    ]
    source_location_url: NonEmpty | None = None
    page_number: StrictInt | None = Field(default=None, ge=1)
    start_offset: StrictInt = Field(ge=0)
    end_offset: StrictInt = Field(gt=0)
    section_sha256: Fingerprint
    passage_sha256: Fingerprint

    @field_validator("end_offset")
    @classmethod
    def end_offset_after_start(cls, value: int, info) -> int:
        start = info.data.get("start_offset")
        if start is not None and value <= start:
            raise ValueError("passage span must be nonempty and half-open")
        return value


class EvidenceRecord(BaseModel):
    """An exact passage with provenance and an explicit model-visibility fact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: NonEmpty
    passage: PassageReference
    text: str
    acquisition_method: Literal[
        "model_section_read",
        "section_read_result",
        "application_section",
        "manual_import",
    ]
    registered_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    tool_call_id: NonEmpty | None = None
    presented_to_model: StrictBool = False
    section_was_truncated: bool = False
    continuation_available: bool = False
    limitations: tuple[NonEmpty, ...] = ()
    source_metadata_snapshot_id: NonEmpty | None = None
    source_metadata: SourceReference | None = None

    @field_validator("registered_at")
    @classmethod
    def timestamp_is_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("registered_at must be timezone-aware")
        return value.astimezone(UTC)

    @field_validator("text")
    @classmethod
    def text_is_nonempty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("evidence passage text must be nonempty")
        return value

    def verify_text(self) -> bool:
        """Check passage length and fingerprint against its recorded text."""
        return (
            len(self.text) == self.passage.end_offset - self.passage.start_offset
            and content_sha256(self.text) == self.passage.passage_sha256
        )

    @model_validator(mode="after")
    def provenance_matches_text_and_visibility(self):
        if len(self.text) != self.passage.end_offset - self.passage.start_offset:
            raise ValueError("passage text length must match its character span")
        if content_sha256(self.text) != self.passage.passage_sha256:
            raise ValueError("passage text does not match its SHA-256 fingerprint")
        if self.acquisition_method == "section_read_result" and not self.tool_call_id:
            raise ValueError("section_read_result requires its tool_call_id")
        if self.presented_to_model and (
            self.acquisition_method != "model_section_read" or not self.tool_call_id
        ):
            raise ValueError(
                "model-visible evidence requires a model section read and tool_call_id"
            )
        if (
            self.acquisition_method == "model_section_read"
            and not self.presented_to_model
        ):
            raise ValueError("model_section_read must be marked presented_to_model")
        if (
            self.source_metadata is not None
            and source_identifier_from_reference(self.source_metadata)
            != self.passage.source_id
        ):
            raise ValueError(
                "captured source metadata does not match passage source identity"
            )
        return self


def source_identifier_from_reference(source: SourceReference) -> str:
    return f"{source.provider}:{source.provider_source_id}"


class ResearchClaim(BaseModel):
    """A proposed research statement; schema validity does not make it true."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: NonEmpty
    statement: NonEmpty
    scope_or_qualification: NonEmpty | None = None
    research_question_id: NonEmpty | None = None
    proposed_by: NonEmpty
    generation_context_id: NonEmpty | None = None
    generation_model: NonEmpty | None = None
    proposed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("proposed_at")
    @classmethod
    def timestamp_is_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("proposed_at must be timezone-aware")
        return value.astimezone(UTC)


class EvidenceLink(BaseModel):
    """A proposed claim/passage relation, always unassessed in Experiment 48A."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: NonEmpty
    evidence_id: NonEmpty
    relationship: Literal["supports", "contradicts", "contextualises", "insufficient"]
    rationale: NonEmpty | None = None
    assessment_status: Literal["unassessed"] = "unassessed"


def make_passage_reference(
    source: InspectedSource,
    section: ContentSection,
    start_offset: int,
    end_offset: int,
) -> PassageReference:
    """Build a reference after validating its span against the exact section.

    Wikipedia revision IDs are preserved as provider versions. For a known
    document version, the reported version label is combined with a content
    fingerprint. Otherwise a section-content fingerprint is explicitly labelled
    as derived identity rather than provider-supplied version metadata.
    """
    if isinstance(start_offset, bool) or isinstance(end_offset, bool):
        raise TypeError("character offsets must be integers, not booleans")
    if not isinstance(start_offset, int) or not isinstance(end_offset, int):
        raise TypeError("character offsets must be integers")
    if start_offset < 0 or end_offset <= start_offset or end_offset > len(section.text):
        raise ValueError("passage span must satisfy 0 <= start < end <= section length")

    section_hash = content_sha256(section.text)
    passage_text = section.text[start_offset:end_offset]
    version_id, version_kind = _content_version(source, section)

    page_number = (
        section.page_start
        if section.page_start is not None and section.page_start == section.page_end
        else None
    )
    return PassageReference(
        source_id=source_identifier(source),
        section_id=section.section_id,
        section_type=section.section_type,
        content_version_id=version_id,
        content_version_kind=version_kind,
        source_location_url=section.source_location_url,
        page_number=page_number,
        start_offset=start_offset,
        end_offset=end_offset,
        section_sha256=section_hash,
        passage_sha256=content_sha256(passage_text),
    )


def verify_passage(
    reference: PassageReference,
    source: InspectedSource,
    section: ContentSection,
    passage_text: str,
) -> bool:
    """Verify section identity, exact substring, offsets and passage digest."""
    return (
        reference.source_id == source_identifier(source)
        and reference.section_id == section.section_id
        and reference.section_type == section.section_type
        and reference.start_offset < reference.end_offset <= len(section.text)
        and reference.section_sha256 == content_sha256(section.text)
        and passage_text == section.text[reference.start_offset : reference.end_offset]
        and reference.passage_sha256 == content_sha256(passage_text)
        and (reference.content_version_id, reference.content_version_kind)
        == _content_version(source, section)
        and len(passage_text) == reference.end_offset - reference.start_offset
        and reference.source_location_url == section.source_location_url
        and reference.page_number
        == (
            section.page_start
            if section.page_start is not None and section.page_start == section.page_end
            else None
        )
    )


def make_evidence_record(
    source: InspectedSource,
    section: ContentSection,
    start_offset: int,
    end_offset: int,
    *,
    acquisition_method: Literal[
        "model_section_read",
        "section_read_result",
        "application_section",
        "manual_import",
    ] = "application_section",
    presented_to_model: bool = False,
    tool_call_id: str | None = None,
    registered_at: datetime | None = None,
    limitations: tuple[str, ...] = (),
    source_metadata_snapshot_id: str | None = None,
) -> EvidenceRecord:
    """Construct evidence from a verified substring of existing source content."""
    reference = make_passage_reference(source, section, start_offset, end_offset)
    passage_text = section.text[start_offset:end_offset]
    if presented_to_model and (
        acquisition_method != "model_section_read" or not tool_call_id
    ):
        raise ValueError(
            "model-visible evidence requires model_section_read and its tool_call_id"
        )
    if acquisition_method == "model_section_read" and not presented_to_model:
        raise ValueError("model_section_read evidence must be marked model-visible")
    evidence_id = evidence_identifier(reference)
    return EvidenceRecord(
        evidence_id=evidence_id,
        passage=reference,
        text=passage_text,
        acquisition_method=acquisition_method,
        registered_at=registered_at or datetime.now(UTC),
        tool_call_id=tool_call_id,
        presented_to_model=presented_to_model,
        section_was_truncated=section.truncated,
        continuation_available=end_offset < len(section.text),
        limitations=limitations,
        source_metadata_snapshot_id=source_metadata_snapshot_id,
        source_metadata=source.source,
    )


def evidence_identifier(reference: PassageReference) -> str:
    """Return the established deterministic ID for one exact source passage."""
    identity = "\0".join(
        (
            reference.source_id,
            reference.section_id,
            reference.content_version_id,
            str(reference.start_offset),
            str(reference.end_offset),
            reference.passage_sha256,
        )
    )
    return f"ev:{content_sha256(identity)}"


def fingerprint_is_valid(value: str) -> bool:
    """Return whether ``value`` is a lowercase SHA-256 hex digest."""
    return re.fullmatch(r"[0-9a-f]{64}", value) is not None
