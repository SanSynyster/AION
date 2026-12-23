"""Integration coverage for durable AION operation recovery."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from aion.operation_recovery import SQLiteOperationStore

ROOT = Path(__file__).resolve().parents[1]


def _example_module():
    spec = importlib.util.spec_from_file_location(
        "research_operation_recovery_example",
        ROOT / "examples" / "103_research_operation_recovery.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_actual_numerical_operations_are_tracked_and_durably_reused():
    report = _example_module().run_example()

    normal = report["normal"]
    assert normal["status"] == "finalised"
    assert normal["results"] == {"mean": 80.0, "percentage_change": 15.0}
    assert normal["attempts"] == normal["dispatches"] == 2
    assert normal["outcomes"] == ["completed", "completed"]

    durable = report["durable_recovery"]
    worker_a = durable["worker_a"]
    worker_b = durable["worker_b"]
    worker_c = durable["worker_c"]
    mean_before = next(
        item for item in worker_a["operation_attempts"] if item["step_id"] == "mean"
    )
    mean_after = next(
        item for item in worker_b["operation_attempts"] if item["step_id"] == "mean"
    )
    assert worker_a["pending"] is True
    assert worker_a["graph_results"] == {}
    assert worker_a["checkpoint_id"] == worker_b["checkpoint_before"]
    assert mean_before["attempt_id"] == mean_after["attempt_id"]
    assert worker_b["results"] == normal["results"]
    assert worker_b["reuse_events"] == 1
    assert worker_b["plan_handler_dispatches"] == 1
    recovered_mean = next(
        item for item in worker_b["step_records"] if item["step_id"] == "mean"
    )
    assert recovered_mean["resources"]["elapsed_ms"] is not None
    assert len(worker_b["operation_attempts"]) == 2
    assert worker_c["checkpoint_id"] == worker_b["checkpoint_id"]
    assert worker_c["pending"] is False
    assert worker_c["local_dispatches"] == 0
    assert durable["temporary_artifacts_removed"] is True


def test_incomplete_and_mismatched_attempts_block_redispatch():
    report = _example_module().run_example()
    assert report["conservative_controls"]["unresolved_decision"] == (
        "blocked_unresolved_attempt"
    )
    assert report["conservative_controls"]["changed_input_decision"] == (
        "blocked_representation_mismatch"
    )


def test_operation_store_preserves_distinct_attempts_and_typed_outcomes(tmp_path):
    store = SQLiteOperationStore(tmp_path / "operations.sqlite")
    try:
        logical_id, first_attempt = store.create_attempt(
            session_id="session-a",
            plan_id="plan-a",
            step_id="mean",
            operation_type="calculate_mean",
            planned_inputs={"values": [70, 80, 90]},
            resolved_inputs={"values": [70, 80, 90]},
            dependency_references=[],
        )
        _, second_attempt = store.create_attempt(
            session_id="session-a",
            plan_id="plan-a",
            step_id="percentage",
            operation_type="calculate_percentage_change",
            planned_inputs={"baseline": {"$ref": "mean"}, "value": 92},
            resolved_inputs={"baseline": 80, "value": 92},
            dependency_references=[{"step_id": "mean", "attempt_id": first_attempt}],
        )

        assert logical_id != store.logical_id("session-b", "plan-a", "mean")
        assert first_attempt != second_attempt
        assert (
            store.recovery_decision(
                session_id="session-a",
                plan_id="plan-a",
                step_id="mean",
                operation_type="calculate_mean",
                planned_inputs={"values": [70, 80, 90]},
                resolved_inputs={"values": [70, 80, 90]},
                dependency_references=[],
            )["decision"]
            == "blocked_unresolved_attempt"
        )
        assert store.attempts(logical_id)[0]["resolved_inputs"] == {
            "values": [70, 80, 90]
        }
        assert store.investigation("session-a")[1]["attempt_id"] == second_attempt
    finally:
        store.close()
