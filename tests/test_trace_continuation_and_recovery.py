import importlib.util
from pathlib import Path

import pytest

from aion.observability import project_research_session

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "trace_110d_test", ROOT / "examples" / "112_trace_continuation_and_recovery.py"
)
assert SPEC is not None and SPEC.loader is not None
example = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(example)


def test_repeated_inspection_and_restored_continuation_keep_trace_identity():
    repeated = example.scenario_a()
    assert repeated["trace"].trace_id == repeated["session"].session_id
    assert repeated["trace"] == project_research_session(
        repeated["session"], operation_history=repeated["operation_history"]
    )

    continued = example.scenario_b()
    assert continued["initial"].trace_id == continued["trace"].trace_id
    final_ids = {event.event_id for event in continued["trace"].events}
    stable_prior_ids = {
        event.event_id
        for event in continued["initial"].events
        if event.kind != "continuation"
    }
    assert stable_prior_ids <= final_ids
    assert len({row["attempt_id"] for row in continued["rows"]}) == len(
        continued["rows"]
    )


def test_intervention_recovery_and_unresolved_states_are_distinct():
    intervention = example.scenario_c()
    assert any(
        event.status == "pending_continuation"
        for event in intervention["pending"].events
    )
    assert any(
        event.kind == "numerical_execution" for event in intervention["trace"].events
    )

    recovered = example.scenario_d()
    attempt_id = recovered["rows"][0]["attempt_id"]
    assert (
        sum(
            event.source_record_type == "OperationAttempt"
            and event.attempt_id == attempt_id
            for event in recovered["trace"].events
        )
        == 1
    )
    assert any(
        event.attempt_id == attempt_id and event.status == "reused"
        for event in recovered["trace"].events
    )
    assert sum(row["attempt_id"] == attempt_id for row in recovered["rows"]) == 1

    unresolved = example.scenario_e()
    event = next(
        event for event in unresolved["trace"].events if event.status == "unresolved"
    )
    assert event.execution_outcome_uncertain
    assert event.server_execution_status == "unknown"
    assert unresolved["rows"][0]["terminal_kind"] is None


def test_sessions_are_isolated_and_foreign_operation_rows_are_rejected():
    traces = example.scenario_f()
    first = traces["110d-isolation-a"]
    second = traces["110d-isolation-b"]
    assert first.session_id != second.session_id
    assert not (
        {event.event_id for event in first.events}
        & {event.event_id for event in second.events}
    )


def test_projection_rejects_explicit_foreign_session_attempt():
    session = example.scenario_a()["session"]
    row = {
        "session_id": "another-session",
        "attempt_id": "attempt-1",
        "logical_operation_id": "logical-1",
    }
    with pytest.raises(ValueError, match="different session"):
        project_research_session(session, operation_history=[row])
