from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from aion.observability import (
    ExecutionEvent,
    ExecutionTrace,
    ResourceValue,
    deserialize_trace,
    serialize_trace,
)


def test_observed_and_reconstructed_timing_and_unknown_resources_round_trip():
    start = datetime(2026, 12, 22, 10, tzinfo=UTC)
    observed = ExecutionEvent(
        event_id="projection:model:1",
        kind="model_invocation",
        provenance="observed",
        status="succeeded",
        start_time=start,
        end_time=start + timedelta(seconds=2),
        duration_seconds=2,
        resources=(
            ResourceValue(name="input_tokens", value=10, basis="measured"),
            ResourceValue(name="output_tokens", value=4, basis="measured"),
        ),
    )
    reconstructed = ExecutionEvent(
        event_id="projection:step:1",
        kind="tool_action",
        provenance="reconstructed",
        source_record_type="StepExecutionResult",
        source_record_id="step-1",
        duration_seconds=1.25,
        resources=(ResourceValue(name="http_requests", value=None, basis="unknown"),),
        parent_state="unavailable",
    )
    trace = ExecutionTrace(trace_id="trace-1", events=(observed, reconstructed))

    restored = deserialize_trace(serialize_trace(trace))

    assert restored == trace
    assert restored.events[1].start_time is None
    assert restored.events[1].end_time is None
    assert restored.events[1].resources[0].value is None


def test_optional_identity_and_partial_parent_relationships_are_valid():
    root = ExecutionEvent(
        event_id="root",
        kind="research_execution",
        provenance="observed",
        parent_state="not_applicable",
    )
    child = ExecutionEvent(
        event_id="child",
        kind="model_invocation",
        provenance="reconstructed",
        parent_event_id="root",
        parent_state="known",
    )
    partial = ExecutionEvent(
        event_id="partial",
        kind="tool_action",
        provenance="reconstructed",
        parent_state="unavailable",
    )
    trace = ExecutionTrace(trace_id="trace", events=(root, child, partial))

    assert trace.events[1].parent_event_id == "root"
    assert trace.events[2].parent_event_id is None
    assert not trace.hierarchy_complete


@pytest.mark.parametrize(
    "events",
    [
        (
            ExecutionEvent(event_id="same", kind="other", provenance="observed"),
            ExecutionEvent(event_id="same", kind="other", provenance="observed"),
        ),
        (
            ExecutionEvent(
                event_id="self",
                kind="other",
                provenance="observed",
                parent_event_id="self",
                parent_state="known",
            ),
        ),
        (
            ExecutionEvent(
                event_id="a",
                kind="other",
                provenance="observed",
                parent_event_id="b",
                parent_state="known",
            ),
            ExecutionEvent(
                event_id="b",
                kind="other",
                provenance="observed",
                parent_event_id="a",
                parent_state="known",
            ),
        ),
    ],
)
def test_duplicate_self_parent_and_cycle_are_rejected(events):
    with pytest.raises(ValidationError):
        ExecutionTrace(trace_id="trace", events=events)


def test_parent_trace_identity_and_timing_are_validated():
    with pytest.raises(ValidationError, match="does not match containing trace"):
        ExecutionTrace(
            trace_id="trace-a",
            events=(
                ExecutionEvent(
                    event_id="event",
                    trace_id="trace-b",
                    kind="other",
                    provenance="observed",
                ),
            ),
        )

    start = datetime(2026, 12, 22, 10, tzinfo=UTC)
    with pytest.raises(ValidationError, match="end_time cannot precede"):
        ExecutionEvent(
            event_id="bad-time",
            kind="other",
            provenance="observed",
            start_time=start,
            end_time=start - timedelta(seconds=1),
        )


def test_uncertain_outcome_and_reused_attempt_identity_survive_serialization():
    timeout = ExecutionEvent(
        event_id="timeout",
        kind="model_invocation",
        provenance="observed",
        status="unresolved",
        domain_status="transport_timeout",
        error_category="transport_timeout",
        error_type="TimeoutException",
        execution_outcome_uncertain=True,
        resources=(ResourceValue(name="input_tokens", value=None, basis="unknown"),),
    )
    reused = ExecutionEvent(
        event_id="reuse-projection",
        kind="recovery",
        provenance="reconstructed",
        status="reused",
        logical_operation_id="session:plan:step:v1",
        attempt_id="physical-attempt-1",
        source_record_type="StoredOperationOutcome",
        source_record_id="physical-attempt-1",
    )
    trace = ExecutionTrace(trace_id="trace", events=(timeout, reused))

    restored = deserialize_trace(serialize_trace(trace))

    assert restored.events[0].status == "unresolved"
    assert restored.events[0].execution_outcome_uncertain
    assert restored.events[0].resources[0].value is None
    assert restored.events[1].status == "reused"
    assert restored.events[1].attempt_id == "physical-attempt-1"


def test_unsupported_schema_and_malformed_json_are_rejected():
    with pytest.raises(ValueError, match="invalid or unsupported"):
        deserialize_trace('{"schema_version":2,"trace_id":"trace","events":[]}')
    with pytest.raises(ValueError, match="invalid or unsupported"):
        deserialize_trace("not-json")


def test_resource_basis_and_parent_state_invariants_are_enforced():
    with pytest.raises(ValidationError):
        ResourceValue(name="tokens", value=None, basis="measured")
    with pytest.raises(ValidationError):
        ExecutionEvent(
            event_id="missing-parent",
            kind="other",
            provenance="observed",
            parent_state="known",
        )
    with pytest.raises(ValidationError, match="known parent must be present"):
        ExecutionTrace(
            trace_id="trace",
            events=(
                ExecutionEvent(
                    event_id="child",
                    kind="other",
                    provenance="observed",
                    parent_event_id="not-in-trace",
                    parent_state="known",
                ),
            ),
        )
