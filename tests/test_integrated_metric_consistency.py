import importlib.util
from pathlib import Path


def _example():
    path = (
        Path(__file__).resolve().parents[1]
        / "examples/115_integrated_metric_consistency.py"
    )
    spec = importlib.util.spec_from_file_location(
        "integrated_metric_consistency_test", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_continuation_preserves_cumulative_resources_without_inspection_changes() -> (
    None
):
    example = _example()
    values = example._continuation_measurements()
    (
        suspended,
        first_rows,
        first,
        _first_latency,
        _trace,
        restored_session,
        restored_rows,
        restored_summary,
        _restored_latency,
        completed,
        final_rows,
        final,
        *_,
    ) = values
    assert len(first_rows) == len(restored_rows)
    assert first_rows == restored_rows
    assert {row["attempt_id"] for row in first_rows} <= {
        row["attempt_id"] for row in final_rows
    }
    assert (
        first.metric("physical_operation_attempts").complete_total
        == restored_summary.metric("physical_operation_attempts").complete_total
    )
    assert (
        first.metric("investigation_action_dispatches").complete_total
        == restored_summary.metric("investigation_action_dispatches").complete_total
    )
    assert len(final_rows) >= len(first_rows)
    assert final.metric("physical_operation_attempts").complete_total == len(final_rows)
    assert completed.session_id == restored_session.session_id == suspended.session_id


def test_recovery_counts_unique_physical_attempts_and_original_duration_once() -> None:
    example = _example()
    result = example._recovery_measurements()
    (
        _interrupted,
        before_rows,
        _before_resources,
        _before_latency,
        _before_trace,
        _recovered,
        after_rows,
        resources,
        latency,
        _trace,
    ) = result
    original = before_rows[0]
    assert sum(row["attempt_id"] == original["attempt_id"] for row in after_rows) == 1
    assert resources.metric("physical_operation_attempts").complete_total == len(
        after_rows
    )
    stored = next(
        row["outcome"]
        for row in after_rows
        if row["attempt_id"] == original["attempt_id"]
    )
    stored = stored.model_dump(mode="json") if hasattr(stored, "model_dump") else stored
    expected = (
        sum(
            row["outcome"].action_outcome.resources.elapsed_ms
            if hasattr(row.get("outcome"), "action_outcome")
            else row["outcome"]["action_outcome"]["resources"]["elapsed_ms"]
            for row in after_rows
            if row.get("outcome") is not None
        )
        / 1000
    )
    assert latency.metric("operation_attempt_duration_sum").complete_total == expected
    assert (
        stored["action_outcome"]["resources"]["elapsed_ms"]
        == original["outcome"].action_outcome.resources.elapsed_ms
    )


def test_metric_comparison_requires_compatible_complete_measurements() -> None:
    example = _example()
    from aion.observability import LatencyMetric, ResourceMetric

    base = ResourceMetric(
        name="input_tokens",
        unit="tokens",
        known_subtotal=10,
        complete_total=10,
        completeness="complete",
        basis="measured",
        source="fixture",
    )
    other = base.model_copy(update={"known_subtotal": 12, "complete_total": 12})
    partial = base.model_copy(
        update={
            "known_subtotal": 9,
            "complete_total": None,
            "completeness": "incomplete",
        }
    )
    supplied = base.model_copy(update={"basis": "supplied"})
    assert example._metric_difference(base, other) == 2
    assert example._metric_difference(base, partial) is None
    assert example._metric_difference(base, supplied) is None

    elapsed = LatencyMetric(
        name="run",
        scope="end_to_end_elapsed",
        known_subtotal=2,
        complete_total=2,
        completeness="complete",
        basis="measured",
        source="fixture",
    )
    wait = elapsed.model_copy(update={"scope": "caller_wait"})
    assert example._latency_difference(elapsed, wait) is None
