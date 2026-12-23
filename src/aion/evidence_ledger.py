"""In-memory, run-scoped registration for source passages and research links."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Annotated, Literal
from uuid import uuid4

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

from aion.evidence import (
    EvidenceLink,
    EvidenceRecord,
    Fingerprint,
    ResearchClaim,
    evidence_identifier,
    make_evidence_record,
    verify_passage,
)
from aion.retrieval.document_fetch import sanitize_url
from aion.retrieval.documents import ContentSection, InspectedSource
from aion.retrieval.workspace import SourceWorkspace

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _observation_identifier(
    evidence_id: str,
    event_id: str,
    method: str,
    prepared: bool,
    status: str,
    passage_hash: str,
) -> str:
    identity = "\0".join(
        (evidence_id, event_id, method, str(prepared), status, passage_hash)
    )
    return f"acq:{hashlib.sha256(identity.encode('utf-8')).hexdigest()}"


class EvidenceLedgerError(ValueError):
    """Base class for deterministic ledger validation and lookup failures."""


class EvidenceConflictError(EvidenceLedgerError):
    """A stable ID was reused for a different canonical record."""


class EvidenceReferenceError(EvidenceLedgerError):
    """A passage reference does not match the source content supplied."""


class UnknownEvidenceError(EvidenceLedgerError):
    """An evidence ID is not registered in this ledger."""


class UnknownClaimError(EvidenceLedgerError):
    """A claim ID is not registered in this ledger."""


class AcquisitionObservation(BaseModel):
    """One immutable observation of acquiring or delivering a canonical passage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    observation_id: NonEmpty
    evidence_id: NonEmpty
    acquisition_event_id: NonEmpty
    acquisition_method: Literal[
        "model_section_read",
        "section_read_result",
        "application_section",
        "manual_import",
    ]
    acquired_at: datetime
    tool_call_id: NonEmpty | None = None
    content_prepared_for_model: StrictBool = False
    delivery_status: Literal[
        "delivered", "not_delivered", "unknown", "not_applicable"
    ] = "unknown"
    section_was_truncated: StrictBool = False
    continuation_available: StrictBool = False
    passage_sha256: Fingerprint

    @field_validator("acquired_at")
    @classmethod
    def timestamp_is_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("acquired_at must be timezone-aware")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def delivery_matches_provenance(self):
        if self.delivery_status == "delivered" and (
            not self.content_prepared_for_model
            or not self.tool_call_id
            or self.acquisition_method != "model_section_read"
        ):
            raise ValueError(
                "delivered content requires a prepared model section read and tool_call_id"
            )
        if self.acquisition_method == "model_section_read" and (
            self.delivery_status != "delivered"
        ):
            raise ValueError("model_section_read requires observed model delivery")
        if self.acquisition_method in {
            "section_read_result",
            "model_section_read",
        } and (not self.tool_call_id or self.acquisition_event_id != self.tool_call_id):
            raise ValueError("section-read observation must preserve its tool-call ID")
        if self.delivery_status == "not_applicable" and self.content_prepared_for_model:
            raise ValueError("application-only acquisition cannot be model-prepared")
        if self.observation_id != _observation_identifier(
            self.evidence_id,
            self.acquisition_event_id,
            self.acquisition_method,
            self.content_prepared_for_model,
            self.delivery_status,
            self.passage_sha256,
        ):
            raise ValueError("observation ID does not match its deterministic identity")
        return self

    @classmethod
    def from_evidence(
        cls,
        record: EvidenceRecord,
        *,
        acquisition_event_id: str,
        acquired_at: datetime | None = None,
        content_prepared_for_model: bool = False,
        delivery_status: Literal[
            "delivered", "not_delivered", "unknown", "not_applicable"
        ]
        | None = None,
    ) -> AcquisitionObservation:
        status = delivery_status or (
            "delivered"
            if record.presented_to_model
            else "unknown"
            if record.acquisition_method == "section_read_result"
            else "not_applicable"
        )
        prepared = (
            content_prepared_for_model
            or record.presented_to_model
            or record.acquisition_method == "section_read_result"
        )
        return cls(
            observation_id=_observation_identifier(
                record.evidence_id,
                acquisition_event_id,
                record.acquisition_method,
                prepared,
                status,
                record.passage.passage_sha256,
            ),
            evidence_id=record.evidence_id,
            acquisition_event_id=acquisition_event_id,
            acquisition_method=record.acquisition_method,
            acquired_at=acquired_at or record.registered_at,
            tool_call_id=record.tool_call_id,
            content_prepared_for_model=prepared,
            delivery_status=status,
            section_was_truncated=record.section_was_truncated,
            continuation_available=record.continuation_available,
            passage_sha256=record.passage.passage_sha256,
        )

    @property
    def presented_to_model(self) -> bool:
        return self.delivery_status == "delivered"

    @property
    def application_only(self) -> bool:
        return self.delivery_status in {"not_delivered", "not_applicable"} or not (
            self.content_prepared_for_model
        )

    @property
    def delivery_unconfirmed(self) -> bool:
        return self.delivery_status == "unknown"

    @classmethod
    def _same_event_content(
        cls, left: AcquisitionObservation, right: AcquisitionObservation
    ) -> bool:
        fields = (
            "evidence_id",
            "acquisition_event_id",
            "acquisition_method",
            "tool_call_id",
            "content_prepared_for_model",
            "delivery_status",
            "section_was_truncated",
            "continuation_available",
            "passage_sha256",
        )
        return all(getattr(left, name) == getattr(right, name) for name in fields)


class EvidenceLedgerSnapshot(BaseModel):
    """Immutable, serializable ledger state; passage text may be third-party content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: NonEmpty
    captured_at: datetime
    evidence: tuple[EvidenceRecord, ...] = ()
    acquisitions: tuple[AcquisitionObservation, ...] = ()
    claims: tuple[ResearchClaim, ...] = ()
    relationships: tuple[EvidenceLink, ...] = ()

    @field_validator("captured_at")
    @classmethod
    def snapshot_timestamp_is_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("captured_at must be timezone-aware")
        return value.astimezone(UTC)


class SectionReadPassage(BaseModel):
    """Minimal verified metadata returned by read_source_sections."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    section_id: NonEmpty
    source_id: NonEmpty
    section_type: Literal[
        "search_snippet", "abstract", "description", "article_section", "document_text"
    ]
    offset_start: StrictInt = Field(ge=0)
    offset_end: StrictInt = Field(gt=0)
    total_characters: StrictInt = Field(ge=1)
    continuation_offset: StrictInt | None = Field(default=None, ge=1)
    passage_sha256: Fingerprint
    source_location_url: str | None = None
    page_start: StrictInt | None = Field(default=None, ge=1)
    page_end: StrictInt | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def span_and_page_range_are_consistent(self):
        if self.offset_end <= self.offset_start:
            raise ValueError("returned passage span must be nonempty")
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError("page start and end must be supplied together")
        if self.page_start is not None and self.page_end < self.page_start:
            raise ValueError("page range is invalid")
        return self


class SectionReadArtifact(BaseModel):
    """Run/source scope plus exact passage spans from a successful section read."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: NonEmpty
    source_id: NonEmpty
    passages: tuple[SectionReadPassage, ...]
    workspace_reference: StrictBool = True


class _PendingEvidence(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    record: EvidenceRecord
    source: InspectedSource
    section: ContentSection
    observation: AcquisitionObservation


class EvidenceLedger:
    """Mutable ledger owned by exactly one research execution.

    Construct one ledger per run, normally with the matching source workspace
    ``run_id``. The instance owns independent dictionaries and lists and has no
    global or persistent state.
    """

    def __init__(self, run_id: str | None = None):
        resolved_run_id = run_id or uuid4().hex
        if not resolved_run_id.strip():
            raise ValueError("run_id must be nonempty")
        self._run_id = resolved_run_id.strip()
        self._evidence: dict[str, EvidenceRecord] = {}
        self._evidence_identity: dict[str, tuple[object, ...]] = {}
        self._acquisitions: dict[str, AcquisitionObservation] = {}
        self._claims: dict[str, ResearchClaim] = {}
        self._relationships: dict[tuple[str, str, str, str | None], EvidenceLink] = {}

    @property
    def run_id(self) -> str:
        """Stable run scope; construct a new ledger rather than changing it."""
        return self._run_id

    def register_evidence(
        self,
        record: EvidenceRecord,
        *,
        source: InspectedSource,
        section: ContentSection,
        observation: AcquisitionObservation | None = None,
    ) -> str:
        return self.register_evidence_batch(((record, source, section, observation),))[
            0
        ]

    def register_evidence_batch(
        self,
        items: Sequence[
            tuple[
                EvidenceRecord,
                InspectedSource,
                ContentSection,
                AcquisitionObservation | None,
            ]
        ],
    ) -> tuple[str, ...]:
        """Prevalidate a batch, then atomically add canonical records/observations."""
        pending: list[_PendingEvidence] = []
        local_identities: dict[str, tuple[object, ...]] = {}
        local_observations: dict[str, AcquisitionObservation] = {}
        for record, source, section, observation in items:
            identity = self._identity(record)
            previous = self._evidence_identity.get(record.evidence_id)
            if previous is not None and previous != identity:
                raise EvidenceConflictError(
                    f"evidence ID {record.evidence_id} conflicts with registered content"
                )
            local_previous = local_identities.get(record.evidence_id)
            if local_previous is not None and local_previous != identity:
                raise EvidenceConflictError(
                    f"evidence ID {record.evidence_id} conflicts within registration batch"
                )
            self._validate_evidence_context(record, source, section)
            local_identities[record.evidence_id] = identity
            acquisition = observation or self._observation_from_record(record)
            if acquisition.evidence_id != record.evidence_id:
                raise EvidenceReferenceError(
                    "acquisition observation references a different evidence ID"
                )
            if acquisition.passage_sha256 != record.passage.passage_sha256:
                raise EvidenceReferenceError(
                    "acquisition observation fingerprint does not match evidence"
                )
            if (
                acquisition.section_was_truncated != record.section_was_truncated
                or acquisition.continuation_available != record.continuation_available
            ):
                raise EvidenceReferenceError(
                    "acquisition observation truncation details do not match evidence"
                )
            previous_observation = self._acquisitions.get(acquisition.observation_id)
            if (
                previous_observation is not None
                and not AcquisitionObservation._same_event_content(
                    previous_observation, acquisition
                )
            ):
                raise EvidenceConflictError(
                    f"acquisition ID {acquisition.observation_id} has conflicting details"
                )
            if previous_observation is not None:
                acquisition = previous_observation
            local_observation = local_observations.get(acquisition.observation_id)
            if (
                local_observation is not None
                and not AcquisitionObservation._same_event_content(
                    local_observation, acquisition
                )
            ):
                raise EvidenceConflictError(
                    f"acquisition ID {acquisition.observation_id} conflicts within batch"
                )
            if local_observation is not None:
                acquisition = local_observation
            local_observations[acquisition.observation_id] = acquisition
            pending.append(
                _PendingEvidence(
                    record=record,
                    source=source,
                    section=section,
                    observation=acquisition,
                )
            )

        for item in pending:
            record = item.record
            if record.evidence_id not in self._evidence:
                self._evidence[record.evidence_id] = record
                self._evidence_identity[record.evidence_id] = self._identity(record)
            self._acquisitions[item.observation.observation_id] = item.observation
        return tuple(dict.fromkeys(item.record.evidence_id for item in pending))

    def _validate_evidence_context(
        self, record: EvidenceRecord, source: InspectedSource, section: ContentSection
    ) -> None:
        if not record.verify_text():
            raise EvidenceReferenceError(
                "passage text does not match its fingerprint/span"
            )
        if not verify_passage(record.passage, source, section, record.text):
            raise EvidenceReferenceError(
                "passage source, section, version, location, page or exact text does not match"
            )
        if record.section_was_truncated != section.truncated:
            raise EvidenceReferenceError(
                "evidence section truncation flag does not match inspected content"
            )
        if record.continuation_available != (
            record.passage.end_offset < len(section.text)
        ):
            raise EvidenceReferenceError(
                "evidence continuation flag does not match its exact source span"
            )
        if evidence_identifier(record.passage) != record.evidence_id:
            raise EvidenceReferenceError(
                "evidence ID does not match deterministic identity"
            )

    @staticmethod
    def _identity(record: EvidenceRecord) -> tuple[object, ...]:
        return record.passage, record.text

    @staticmethod
    def _observation_from_record(record: EvidenceRecord) -> AcquisitionObservation:
        event_id = record.tool_call_id or (
            f"registration:{record.registered_at.astimezone(UTC).isoformat()}"
        )
        return AcquisitionObservation.from_evidence(
            record, acquisition_event_id=event_id
        )

    def register_section_read_result(
        self,
        workspace: SourceWorkspace,
        *,
        content: str,
        artifact: Mapping[str, object],
        tool_call_id: str | None,
        expected_tool_call_id: str | None = None,
        status: Literal["success", "error"] = "success",
        delivery_status: Literal["delivered", "not_delivered", "unknown"] = "unknown",
        application_execution_id: str | None = None,
        observed_at: datetime | None = None,
    ) -> tuple[str, ...]:
        """Verify and register passages from a completed section-read tool result.

        The returned ToolMessage content is the prepared-for-model text. Delivery
        remains unknown unless the caller can observe the subsequent model input
        trace and explicitly supplies ``delivery_status='delivered'``.
        """
        if status != "success" or not content:
            return ()
        application_read = application_execution_id is not None
        if not tool_call_id and not application_read:
            raise EvidenceReferenceError(
                "successful read requires a tool_call_id or application execution ID"
            )
        if application_read and tool_call_id is not None:
            raise EvidenceReferenceError(
                "application reads cannot claim a tool_call_id"
            )
        if application_read and delivery_status != "unknown":
            raise EvidenceReferenceError(
                "application reads cannot claim model delivery"
            )
        if expected_tool_call_id is not None and tool_call_id != expected_tool_call_id:
            raise EvidenceReferenceError(
                "ToolMessage call ID does not match expected call"
            )
        try:
            result = SectionReadArtifact.model_validate(artifact)
        except ValueError as exc:
            raise EvidenceReferenceError("section-read artifact is malformed") from exc
        if result.run_id != self.run_id or workspace.run_id != self.run_id:
            raise EvidenceReferenceError(
                "source workspace and ledger run IDs do not match"
            )
        if not result.workspace_reference:
            raise EvidenceReferenceError(
                "section-read artifact lacks workspace provenance"
            )
        entry = workspace.resolve(result.source_id)
        if result.source_id != entry.key:
            raise EvidenceReferenceError(
                "artifact source ID does not match workspace source"
            )

        pending = []
        timestamp = observed_at or datetime.now(UTC)
        for passage in result.passages:
            if passage.source_id != entry.key:
                raise EvidenceReferenceError(
                    "passage source ID does not match artifact"
                )
            section = workspace.find_section(entry, passage.section_id)
            if passage.section_type != section.section_type:
                raise EvidenceReferenceError(
                    "passage section type does not match source"
                )
            if passage.total_characters != len(section.text):
                raise EvidenceReferenceError(
                    "passage section length does not match source"
                )
            if (
                passage.page_start != section.page_start
                or passage.page_end != section.page_end
            ):
                raise EvidenceReferenceError(
                    "passage page provenance does not match source"
                )
            actual_location = (
                sanitize_url(section.source_location_url)
                if section.source_location_url
                else None
            )
            if passage.source_location_url != actual_location:
                raise EvidenceReferenceError(
                    "passage location does not match source section"
                )
            start, end = passage.offset_start, passage.offset_end
            if start >= end or end > len(section.text):
                raise EvidenceReferenceError(
                    "returned passage offsets are out of bounds"
                )
            exact_text = section.text[start:end]
            exact_hash = hashlib.sha256(exact_text.encode("utf-8")).hexdigest()
            if exact_hash != passage.passage_sha256:
                raise EvidenceReferenceError(
                    "returned passage fingerprint does not match text"
                )
            expected_continuation = end if end < len(section.text) else None
            if passage.continuation_offset != expected_continuation:
                raise EvidenceReferenceError(
                    "continuation offset does not match returned span"
                )
            if not self._content_contains_passage(
                content, section.section_id, exact_text
            ):
                raise EvidenceReferenceError(
                    "returned text does not contain the exact bounded passage"
                )

            visible = delivery_status == "delivered"
            record = make_evidence_record(
                entry.inspected,
                section,
                start,
                end,
                acquisition_method=(
                    "application_section"
                    if application_read
                    else "model_section_read"
                    if visible
                    else "section_read_result"
                ),
                presented_to_model=visible,
                tool_call_id=tool_call_id,
                registered_at=timestamp,
                limitations=entry.inspected.limitations,
            )
            observation = AcquisitionObservation.from_evidence(
                record,
                acquisition_event_id=application_execution_id or tool_call_id,
                acquired_at=timestamp,
                content_prepared_for_model=not application_read,
                delivery_status="not_applicable"
                if application_read
                else delivery_status,
            )
            pending.append((record, entry.inspected, section, observation))
        return self.register_evidence_batch(tuple(pending))

    def register_application_section_read_result(
        self,
        workspace: SourceWorkspace,
        *,
        content: str,
        artifact: Mapping[str, object],
        execution_id: str,
        status: Literal["success", "error"] = "success",
        observed_at: datetime | None = None,
    ) -> tuple[str, ...]:
        """Register exact text returned by an application-driven plan read.

        This does not fabricate a ToolMessage or assert model delivery.
        """
        if not execution_id.strip():
            raise EvidenceReferenceError("application execution ID must be nonempty")
        return self.register_section_read_result(
            workspace,
            content=content,
            artifact=artifact,
            tool_call_id=None,
            status=status,
            application_execution_id=execution_id,
            observed_at=observed_at,
        )

    @staticmethod
    def _content_contains_passage(content: str, section_id: str, text: str) -> bool:
        header_start = content.find(f"Section {section_id} (")
        if header_start < 0:
            return False
        header_end = content.find("):\n", header_start)
        if header_end < 0:
            return False
        passage_start = header_end + 3
        return content.startswith(text, passage_start)

    def register_claim(self, claim: ResearchClaim) -> str:
        current = self._claims.get(claim.claim_id)
        if current is not None and current != claim:
            raise EvidenceConflictError(
                f"claim ID {claim.claim_id} has conflicting content"
            )
        self._claims[claim.claim_id] = claim
        return claim.claim_id

    def register_claim_bundle(
        self,
        claims: Sequence[ResearchClaim],
        relationships: Sequence[EvidenceLink],
    ) -> tuple[tuple[ResearchClaim, ...], tuple[EvidenceLink, ...]]:
        """Atomically prevalidate and register a generated claim/link bundle."""
        pending_claims: dict[str, ResearchClaim] = {}
        for claim in claims:
            current = self._claims.get(claim.claim_id)
            if current is not None and current != claim:
                raise EvidenceConflictError(
                    f"claim ID {claim.claim_id} has conflicting content"
                )
            pending = pending_claims.get(claim.claim_id)
            if pending is not None and pending != claim:
                raise EvidenceConflictError(
                    f"claim ID {claim.claim_id} conflicts within registration bundle"
                )
            pending_claims[claim.claim_id] = claim

        pending_relationships: dict[tuple[str, str, str, str | None], EvidenceLink] = {}
        for relationship in relationships:
            if relationship.assessment_status != "unassessed":
                raise EvidenceLedgerError(
                    "only unassessed evidence relationships are accepted"
                )
            if (
                relationship.claim_id not in self._claims
                and relationship.claim_id not in pending_claims
            ):
                raise UnknownClaimError(
                    f"claim ID {relationship.claim_id} is not registered"
                )
            if relationship.evidence_id not in self._evidence:
                raise UnknownEvidenceError(
                    f"evidence ID {relationship.evidence_id} is not registered"
                )
            key = (
                relationship.claim_id,
                relationship.evidence_id,
                relationship.relationship,
                relationship.rationale,
            )
            existing = pending_relationships.get(key)
            if existing is not None and existing != relationship:
                raise EvidenceConflictError(
                    "relationship identity conflicts within registration bundle"
                )
            pending_relationships[key] = relationship

        for claim_id, claim in pending_claims.items():
            self._claims.setdefault(claim_id, claim)
        for key, relationship in pending_relationships.items():
            self._relationships.setdefault(key, relationship)
        registered_claims = tuple(self._claims[key] for key in sorted(pending_claims))
        registered_links = tuple(
            self._relationships[key] for key in sorted(pending_relationships)
        )
        return registered_claims, registered_links

    def register_relationship(self, relationship: EvidenceLink) -> EvidenceLink:
        if relationship.assessment_status != "unassessed":
            raise EvidenceLedgerError(
                "only unassessed evidence relationships are accepted"
            )
        if relationship.claim_id not in self._claims:
            raise UnknownClaimError(
                f"claim ID {relationship.claim_id} is not registered"
            )
        if relationship.evidence_id not in self._evidence:
            raise UnknownEvidenceError(
                f"evidence ID {relationship.evidence_id} is not registered"
            )
        key = (
            relationship.claim_id,
            relationship.evidence_id,
            relationship.relationship,
            relationship.rationale,
        )
        self._relationships.setdefault(key, relationship)
        return self._relationships[key]

    def get_evidence(self, evidence_id: str) -> EvidenceRecord:
        try:
            return self._evidence[evidence_id]
        except KeyError as exc:
            raise UnknownEvidenceError(
                f"evidence ID {evidence_id} is not registered"
            ) from exc

    def get_claim(self, claim_id: str) -> ResearchClaim:
        try:
            return self._claims[claim_id]
        except KeyError as exc:
            raise UnknownClaimError(f"claim ID {claim_id} is not registered") from exc

    def list_evidence(self) -> tuple[EvidenceRecord, ...]:
        return tuple(self._evidence[key] for key in sorted(self._evidence))

    def list_claims(self) -> tuple[ResearchClaim, ...]:
        return tuple(self._claims[key] for key in sorted(self._claims))

    def list_relationships(self) -> tuple[EvidenceLink, ...]:
        return tuple(self._relationships[key] for key in sorted(self._relationships))

    def relationships_for_claim(self, claim_id: str) -> tuple[EvidenceLink, ...]:
        self.get_claim(claim_id)
        return tuple(
            relationship
            for relationship in self.list_relationships()
            if relationship.claim_id == claim_id
        )

    def acquisitions_for_evidence(
        self, evidence_id: str
    ) -> tuple[AcquisitionObservation, ...]:
        self.get_evidence(evidence_id)
        return tuple(
            self._acquisitions[key]
            for key in sorted(self._acquisitions)
            if self._acquisitions[key].evidence_id == evidence_id
        )

    def model_visible_acquisitions(
        self, evidence_id: str
    ) -> tuple[AcquisitionObservation, ...]:
        return tuple(
            item
            for item in self.acquisitions_for_evidence(evidence_id)
            if item.presented_to_model
        )

    def application_only_acquisitions(
        self, evidence_id: str
    ) -> tuple[AcquisitionObservation, ...]:
        return tuple(
            item
            for item in self.acquisitions_for_evidence(evidence_id)
            if item.application_only
        )

    def claims_without_relationships(self) -> tuple[ResearchClaim, ...]:
        linked = {item.claim_id for item in self._relationships.values()}
        return tuple(
            claim for claim in self.list_claims() if claim.claim_id not in linked
        )

    def snapshot(self, captured_at: datetime | None = None) -> EvidenceLedgerSnapshot:
        timestamp = captured_at or datetime.now(UTC)
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("snapshot timestamp must be timezone-aware")
        return EvidenceLedgerSnapshot(
            run_id=self.run_id,
            captured_at=timestamp.astimezone(UTC),
            evidence=self.list_evidence(),
            acquisitions=tuple(
                self._acquisitions[key] for key in sorted(self._acquisitions)
            ),
            claims=self.list_claims(),
            relationships=self.list_relationships(),
        )

    @classmethod
    def from_snapshot(
        cls, snapshot: EvidenceLedgerSnapshot, workspace: SourceWorkspace
    ) -> EvidenceLedger:
        """Restore through normal source/passage registration integrity checks."""
        if snapshot.run_id != workspace.run_id:
            raise EvidenceReferenceError(
                "source workspace and evidence ledger run IDs do not match"
            )
        ledger = cls(run_id=snapshot.run_id)
        acquisition_by_evidence: dict[str, list[AcquisitionObservation]] = {}
        for observation in snapshot.acquisitions:
            acquisition_by_evidence.setdefault(observation.evidence_id, []).append(
                observation
            )
        pending = []
        for record in snapshot.evidence:
            entry = workspace.resolve(record.passage.source_id)
            section = workspace.find_section(entry, record.passage.section_id)
            observations = acquisition_by_evidence.get(record.evidence_id, [])
            if not observations:
                raise EvidenceReferenceError(
                    f"evidence {record.evidence_id} has no acquisition observation"
                )
            pending.extend(
                (record, entry.inspected, section, observation)
                for observation in observations
            )
        ledger.register_evidence_batch(tuple(pending))
        for claim in snapshot.claims:
            ledger.register_claim(claim)
        for relationship in snapshot.relationships:
            ledger.register_relationship(relationship)
        if len(ledger._acquisitions) != len(snapshot.acquisitions):
            raise EvidenceReferenceError("acquisition references missing evidence")
        return ledger
