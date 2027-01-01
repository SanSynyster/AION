"""Small typed contracts for observed and reconstructed execution information."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    field_validator,
    model_serializer,
    model_validator,
)

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

OperationKind = Literal[
    "research_execution",
    "classification",
    "planning",
    "model_invocation",
    "tool_action",
    "retrieval",
    "source_inspection",
    "document_reading",
    "numerical_execution",
    "evidence_registration",
    "assessment",
    "synthesis",
    "verification",
    "human_intervention",
    "continuation",
    "recovery",
    "other",
]
OutcomeStatus = Literal[
    "succeeded",
    "failed",
    "rejected",
    "blocked",
    "interrupted",
    "pending_continuation",
    "recovered",
    "reused",
    "unresolved",
    "unknown",
]
Provenance = Literal["observed", "reconstructed"]
ParentState = Literal["known", "unavailable", "not_recorded", "not_applicable"]
ResourceBasis = Literal["measured", "supplied", "estimated", "derived", "unknown"]


class ResourceValue(BaseModel):
    """A resource observation without aggregation or accounting policy."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    name: NonEmpty
    value: int | FiniteFloat | None
    unit: NonEmpty | None = None
    basis: ResourceBasis

    @model_validator(mode="after")
    def basis_matches_value(self) -> ResourceValue:
        if (self.basis == "unknown") != (self.value is None):
            raise ValueError(
                "unknown resources require null; known resources require a value"
            )
        return self


class ExecutionEvent(BaseModel):
    """One event or span, observed at runtime or reconstructed from a record."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    # event_id is projection-local; source references carry authoritative IDs.
    event_id: NonEmpty
    trace_id: NonEmpty | None = None
    kind: OperationKind
    name: NonEmpty | None = None
    provenance: Provenance
    parent_event_id: NonEmpty | None = None
    parent_state: ParentState = "not_recorded"
    session_id: NonEmpty | None = None
    execution_id: NonEmpty | None = None
    logical_operation_id: NonEmpty | None = None
    attempt_id: NonEmpty | None = None
    source_record_type: NonEmpty | None = None
    source_record_id: NonEmpty | None = None
    related_record_ids: tuple[NonEmpty, ...] = ()
    status: OutcomeStatus = "unknown"
    domain_status: str | None = None
    error_category: str | None = None
    error_type: str | None = None
    execution_outcome_uncertain: bool = False
    server_execution_status: str | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    duration_seconds: FiniteFloat | None = Field(default=None, ge=0)
    attributes: dict[str, object] = Field(default_factory=dict)
    sequence: int | None = Field(default=None, ge=0)
    ordering_scope: NonEmpty | None = None
    resources: tuple[ResourceValue, ...] = ()

    @model_serializer(mode="wrap")
    def preserve_historical_event_shape(self, handler):
        payload = handler(self)
        if not self.attributes:
            payload.pop("attributes", None)
        return payload

    @field_validator("start_time", "end_time")
    @classmethod
    def timestamps_are_utc(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamps must be timezone-aware")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def event_consistency(self) -> ExecutionEvent:
        if self.parent_event_id is not None and self.parent_state != "known":
            raise ValueError("parent_event_id requires parent_state='known'")
        if self.parent_event_id is None and self.parent_state == "known":
            raise ValueError("known parent_state requires parent_event_id")
        if (self.sequence is None) != (self.ordering_scope is None):
            raise ValueError("sequence and ordering_scope must be supplied together")
        if (
            self.start_time is not None
            and self.end_time is not None
            and self.end_time < self.start_time
        ):
            raise ValueError("end_time cannot precede start_time")
        if self.execution_outcome_uncertain and self.status not in {
            "unknown",
            "unresolved",
        }:
            raise ValueError(
                "uncertain execution requires unknown or unresolved status"
            )
        if self.status == "reused" and self.attempt_id is None:
            raise ValueError(
                "reused outcome must preserve the authoritative attempt_id"
            )
        return self


class ExecutionTrace(BaseModel):
    """Partial trace projection; this container is not an execution store."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: Literal[1] = 1
    trace_id: NonEmpty
    session_id: NonEmpty | None = None
    execution_id: NonEmpty | None = None
    events: tuple[ExecutionEvent, ...]
    hierarchy_complete: bool = False

    @model_validator(mode="after")
    def trace_consistency(self) -> ExecutionTrace:
        by_id: dict[str, ExecutionEvent] = {}
        for event in self.events:
            if event.event_id in by_id:
                raise ValueError(f"duplicate event_id: {event.event_id}")
            if event.trace_id is not None and event.trace_id != self.trace_id:
                raise ValueError("event trace_id does not match containing trace")
            if (
                self.session_id
                and event.session_id
                and event.session_id != self.session_id
            ):
                raise ValueError("event session_id crosses containing trace session")
            if (
                self.execution_id
                and event.execution_id
                and event.execution_id != self.execution_id
            ):
                raise ValueError(
                    "event execution_id crosses containing trace execution"
                )
            by_id[event.event_id] = event

        for event in self.events:
            if event.parent_event_id is None:
                continue
            if event.parent_event_id == event.event_id:
                raise ValueError("event cannot be its own parent")
            parent = by_id.get(event.parent_event_id)
            if parent is None:
                raise ValueError("known parent must be present in this trace")
            if parent.trace_id is not None and parent.trace_id != self.trace_id:
                raise ValueError("parent relationship crosses traces")

        for event in self.events:
            visited: set[str] = set()
            current = event
            while current.parent_event_id is not None:
                if current.event_id in visited:
                    raise ValueError("parent relationships cannot form cycles")
                visited.add(current.event_id)
                current = by_id[current.parent_event_id]
            if current.event_id in visited:
                raise ValueError("parent relationships cannot form cycles")
        if self.hierarchy_complete and any(
            event.parent_state == "unavailable" for event in self.events
        ):
            raise ValueError(
                "hierarchy cannot be complete when a parent is unavailable"
            )
        return self
