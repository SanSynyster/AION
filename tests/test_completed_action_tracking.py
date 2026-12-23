"""Focused checks for the 82C educational operation store."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver

EXAMPLE = Path(__file__).parents[1] / "examples" / "96_completed_action_tracking.py"
spec = importlib.util.spec_from_file_location("completed_action_tracking", EXAMPLE)
tracking = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(tracking)
base = tracking.base


def run_case(tmp_path, name: str, fault_spec=None):
    observed = base.metrics()
    counts = {"attempt_records_created": 0, "terminal_outcomes_recorded": 0}
    store = tracking.OperationStore(tmp_path / f"{name}.sqlite", counts)
    fault = base.Fault(*fault_spec) if fault_spec else None
    graph = base.build_graph(InMemorySaver(), observed, fault, store, name)
    config = tracking._config(name)
    error = base.invoke_catching(graph, config, base.initial_state())
    return graph, config, error, observed, counts, store


def test_success_records_stable_operations_resolved_dependency_and_attempts(tmp_path):
    graph, config, error, observed, counts, store = run_case(tmp_path, "success")
    try:
        assert error is None
        state = graph.get_state(config).values
        assert state["mean_result"] == 80
        assert state["percentage_change_result"] == 15
        records = store.list_investigation("success")
        assert [item["step_id"] for item in records] == ["mean", "percentage_change"]
        assert len({item["logical_operation_id"] for item in records}) == 2
        assert len({item["attempt_id"] for item in records}) == 2
        assert records[1]["planned_inputs"]["old_value"]["step_id"] == "mean"
        assert records[1]["resolved_inputs"] == {"old_value": 80.0, "new_value": 92.0}
        assert (
            records[1]["dependency_references"][0]["source_operation_id"]
            == "success:mean:v1"
        )
        assert isinstance(records[1]["execution_record"], tracking.StepExecutionResult)
        assert records[1]["execution_record"].resources.tool_requests == 1
        assert (
            state["execution_records"][1]["status"]
            == records[1]["execution_record"].status
        )
        assert counts == {"attempt_records_created": 2, "terminal_outcomes_recorded": 2}
        assert observed["operation_attempts"] == {"mean": 1, "percentage_change": 1}
    finally:
        store.close()


@pytest.mark.parametrize(
    ("point", "dispatches", "returns", "terminal"),
    [
        ("before_operation", 0, 0, 0),
        ("after_tool_return_before_outcome", 1, 1, 0),
        ("after_operation", 1, 1, 1),
    ],
)
def test_failure_boundaries_separate_attempt_dispatch_and_outcome(
    tmp_path, point, dispatches, returns, terminal
):
    graph, config, error, observed, counts, store = run_case(
        tmp_path, point, ("percentage_change", point)
    )
    try:
        assert error and "controlled failure" in error["message"]
        record = store.list_operation_attempts(point, "percentage_change")[0]
        assert record["terminal_kind"] == ("completed" if terminal else None)
        assert (record["result"]["value"] if record["result"] else None) == (
            15.0 if terminal else None
        )
        assert observed["operation_attempts"]["percentage_change"] == dispatches
        assert observed["operation_completions"]["percentage_change"] == returns
        assert counts["terminal_outcomes_recorded"] == 1 + terminal
        snapshot = graph.get_state(config)
        assert snapshot.next == ("execute_percentage_change",)
        assert "percentage_change_result" not in snapshot.values
        if terminal:
            assert record["execution_record"].status == "completed"
        else:
            assert record["execution_record"] is None
    finally:
        store.close()


def test_completed_attempt_is_preserved_when_graph_continuation_dispatches_again(
    tmp_path,
):
    graph, config, error, observed, _, store = run_case(
        tmp_path, "duplicate", ("percentage_change", "after_operation")
    )
    try:
        assert error
        before = store.list_operation_attempts("duplicate", "percentage_change")
        assert len(before) == 1 and before[0]["terminal_kind"] == "completed"
        assert base.invoke_catching(graph, config, None) is None
        after = store.list_operation_attempts("duplicate", "percentage_change")
        assert len(after) == 2
        assert after[0]["logical_operation_id"] == after[1]["logical_operation_id"]
        assert after[0]["attempt_id"] != after[1]["attempt_id"]
        assert [record["result"]["value"] for record in after] == [15.0, 15.0]
        assert observed["operation_attempts"]["percentage_change"] == 2
        assert graph.get_state(config).values["percentage_change_result"] == 15
    finally:
        store.close()


def test_confirmed_failure_and_fresh_process_durable_inspection(tmp_path):
    failure = tracking.confirmed_failure_control(tmp_path / "failure.sqlite")
    assert failure["record"]["terminal_kind"] == "confirmed_failure"
    assert failure["record"]["execution_record"].status == "failed"

    durable = tracking.durable_restoration_control()
    saved = durable["worker_a"]
    restored = durable["worker_b"]
    assert saved["snapshot"]["checkpoint_id"] == restored["snapshot"]["checkpoint_id"]
    assert saved["snapshot"]["next"] == restored["snapshot"]["next"]
    assert saved["state"]["mean_result"] == restored["state"]["mean_result"] == 80
    assert "percentage_change_result" not in restored["state"]
    assert restored["metrics"]["operation_attempts"]["percentage_change"] == 0
    assert restored["operation_records"][-1]["result"]["value"] == 15
    assert restored["operation_record_types"] == ["StepExecutionResult"] * 2
    assert saved["pid"] != restored["pid"]
    assert restored["metrics"]["node_entries"] == {
        "prepare": 0,
        "mean": 0,
        "percentage_change": 0,
        "finalise": 0,
    }
    assert durable["cleanup"] is True


def test_investigation_identity_isolates_same_named_operations(tmp_path):
    store = tracking.OperationStore(tmp_path / "isolation.sqlite")
    try:
        first = store.create_attempt(
            "investigation-a", "mean", "calculate_mean", {}, {"values": [1]}, []
        )
        store.create_attempt(
            "investigation-b", "mean", "calculate_mean", {}, {"values": [2]}, []
        )
        assert len(store.list_operation_attempts("investigation-a", "mean")) == 1
        assert len(store.list_operation_attempts("investigation-b", "mean")) == 1
        assert store.get_attempt(first)["investigation_id"] == "investigation-a"
    finally:
        store.close()
