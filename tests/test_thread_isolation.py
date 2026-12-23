"""Deterministic contracts for Experiment 78B thread isolation."""

import importlib.util
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver

EXAMPLE_PATH = Path(__file__).resolve().parents[1] / "examples/79_thread_isolation.py"
SPEC = importlib.util.spec_from_file_location("thread_isolation", EXAMPLE_PATH)
assert SPEC is not None and SPEC.loader is not None
EXPERIMENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPERIMENT)


def make_graph():
    return EXPERIMENT.build_graph(InMemorySaver())


def test_interleaved_threads_keep_independent_histories_and_counts():
    graph = make_graph()
    results = [
        graph.invoke({"activity": activity}, EXPERIMENT.THREAD_CONFIGS[thread])
        for thread, activity in EXPERIMENT.SEQUENCE
    ]
    assert [result["execution_count"] for result in results] == [1, 1, 2, 1, 2, 3]
    for thread, activities in EXPERIMENT.THREAD_ACTIVITIES.items():
        snapshot = graph.get_state(EXPERIMENT.THREAD_CONFIGS[thread])
        assert snapshot.values["history"] == list(activities)
        assert snapshot.values["execution_count"] == len(activities)
        assert snapshot.values["activity"] == activities[-1]
        assert snapshot.next == ()
        assert (
            snapshot.config["configurable"]["thread_id"]
            == (EXPERIMENT.THREAD_CONFIGS[thread]["configurable"]["thread_id"])
        )
        assert snapshot.config["configurable"].get("checkpoint_id")
        assert snapshot.config["configurable"].get("checkpoint_ns") == ""
        assert snapshot.metadata


def test_continuing_thread_does_not_change_other_threads():
    graph = make_graph()
    for thread, activity in EXPERIMENT.SEQUENCE:
        graph.invoke({"activity": activity}, EXPERIMENT.THREAD_CONFIGS[thread])
    before_a = graph.get_state(EXPERIMENT.THREAD_CONFIGS["A"]).values.copy()
    before_c = graph.get_state(EXPERIMENT.THREAD_CONFIGS["C"]).values.copy()
    result = graph.invoke(
        {"activity": "Compare FRN and P300 findings"},
        EXPERIMENT.THREAD_CONFIGS["B"],
    )
    assert result["execution_count"] == 3
    assert len(result["history"]) == 3
    assert graph.get_state(EXPERIMENT.THREAD_CONFIGS["A"]).values == before_a
    assert graph.get_state(EXPERIMENT.THREAD_CONFIGS["C"]).values == before_c


def test_unseen_thread_state_inspection_does_not_create_checkpoint():
    saver = InMemorySaver()
    graph = EXPERIMENT.build_graph(saver)
    config = EXPERIMENT.THREAD_CONFIGS["D"]
    assert saver.get_tuple(config) is None
    snapshot = graph.get_state(config)
    assert snapshot.values == {}
    assert snapshot.next == ()
    assert snapshot.config["configurable"].get("checkpoint_id") is None
    assert snapshot.metadata is None
    assert snapshot.created_at is None
    assert saver.get_tuple(config) is None


def test_accidental_reuse_accumulates_but_fresh_thread_starts_independently():
    graph = make_graph()
    for thread, activity in EXPERIMENT.SEQUENCE:
        graph.invoke({"activity": activity}, EXPERIMENT.THREAD_CONFIGS[thread])
    football = "Investigate football player recruitment metrics"
    reused = graph.invoke({"activity": football}, EXPERIMENT.THREAD_CONFIGS["A"])
    assert reused["execution_count"] == 4
    assert reused["history"][-1] == football
    fresh = graph.invoke({"activity": football}, EXPERIMENT.THREAD_CONFIGS["D"])
    assert fresh["history"] == [football]
    assert fresh["execution_count"] == 1


def test_missing_thread_configuration_raises_value_error():
    graph = make_graph()
    with pytest.raises(ValueError):
        graph.invoke({"activity": "Configuration diagnostic"})
