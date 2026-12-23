import importlib.util
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from aion.observability import (
    LatencyMetric,
    summarise_research_latency,
    summarise_session_latency,
)


def test_latency_metric_distinguishes_zero_unknown_and_partial() -> None:
    zero = LatencyMetric(
        name="zero",
        scope="caller_wait",
        known_subtotal=0,
        complete_total=0,
        completeness="complete",
        basis="measured",
        source="fixture",
    )
    unknown = LatencyMetric(
        name="unknown",
        scope="provider_reported_execution",
        completeness="unavailable",
        basis="unknown",
        source="fixture",
    )
    partial = LatencyMetric(
        name="partial",
        scope="operation_duration_sum",
        known_subtotal=5,
        completeness="incomplete",
        basis="measured",
        source="fixture",
    )
    assert zero.complete_total == 0
    assert unknown.known_subtotal is None
    assert partial.complete_total is None
    with pytest.raises(ValidationError):
        LatencyMetric(
            name="bad",
            scope="caller_wait",
            known_subtotal=-1,
            completeness="complete",
            complete_total=-1,
            basis="measured",
            source="fixture",
        )


def test_nested_and_overlapping_measurements_keep_separate_scopes() -> None:
    parent = LatencyMetric(
        name="run",
        scope="end_to_end_elapsed",
        known_subtotal=30,
        complete_total=30,
        completeness="complete",
        basis="measured",
        source="run",
    )
    operations = LatencyMetric(
        name="actions",
        scope="operation_duration_sum",
        known_subtotal=12,
        complete_total=12,
        completeness="complete",
        basis="measured",
        source="actions",
    )
    elapsed = LatencyMetric(
        name="elapsed",
        scope="end_to_end_elapsed",
        known_subtotal=5,
        complete_total=5,
        completeness="complete",
        basis="measured",
        source="recorded interval",
    )
    assert parent.complete_total == 30
    assert operations.complete_total == 12
    assert elapsed.complete_total == 5


def test_session_lifetime_is_separate_and_summary_is_read_only() -> None:
    from aion.sessions import ResearchSession

    session = ResearchSession(
        session_id="timing-session",
        original_question="fixture question",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        updated_at=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=30),
    )
    before = session.model_dump(mode="json")
    summary = summarise_session_latency(session)
    assert summary.metric("session_lifetime").complete_total == 30
    assert (
        summary.metric("operation_attempt_duration_sum").completeness == "unavailable"
    )
    assert session.model_dump(mode="json") == before


def test_production_run_projection_keeps_end_to_end_and_invocation_scopes() -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / "examples/111_production_execution_traces.py"
    spec = importlib.util.spec_from_file_location("latency_projection_fixture", path)
    assert spec is not None and spec.loader is not None
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    result = fixture._nonpersistent("direct", "latency-test-direct")
    before = result.model_dump(mode="json")
    summary = summarise_research_latency(result)
    assert summary.metric("overall_execution").complete_total is not None
    assert (
        summary.metric("investigation_caller_observed_invocation_duration").completeness
        == "complete"
    )
    assert (
        summary.metric("investigation_provider_reported_duration").known_subtotal
        is None
    )
    assert result.model_dump(mode="json") == before


def test_supplied_operation_history_cannot_cross_session() -> None:
    from aion.sessions import ResearchSession

    session = ResearchSession(session_id="one", original_question="q")
    with pytest.raises(ValueError, match="different session"):
        summarise_session_latency(
            session,
            [{"session_id": "two", "attempt_id": "attempt-1", "dispatched_at": "x"}],
        )
