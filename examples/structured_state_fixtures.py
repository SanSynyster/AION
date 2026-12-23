"""Importable educational model fixtures for Experiment 79D subprocesses."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class RecordStatus(StrEnum):
    DRAFT = "draft"
    REVIEWED = "reviewed"


class FixtureOwner(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    owner_id: str
    display_name: str


class FixtureEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str
    text: str


class EducationalResearchRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    record_id: str
    title: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    optional_note: str | None
    status: RecordStatus
    owner: FixtureOwner
    evidence: list[FixtureEvidence]


def make_educational_record(title: str = "Process discovery fixture"):
    return EducationalResearchRecord(
        record_id="edu-record-001",
        title=title,
        confidence=0.875,
        optional_note=None,
        status=RecordStatus.REVIEWED,
        owner=FixtureOwner(owner_id="owner-001", display_name="Fixture Curator"),
        evidence=[
            FixtureEvidence(
                evidence_id="edu-evidence-001",
                text="Educational record, not external research.",
            ),
            FixtureEvidence(
                evidence_id="edu-evidence-002",
                text="The second nested fixture preserves list order.",
            ),
        ],
    )


def reconstruct_envelope(envelope: dict) -> EducationalResearchRecord:
    if envelope.get("schema_version") != 1:
        raise ValueError(
            f"Unsupported schema version: {envelope.get('schema_version')}"
        )
    if envelope.get("record_type") != "educational_research_record":
        raise ValueError(f"Unsupported record type: {envelope.get('record_type')}")
    return EducationalResearchRecord.model_validate(envelope["payload"])
