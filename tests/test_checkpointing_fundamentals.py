"""Deterministic contracts for Experiment 78A."""

import importlib.util
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1] / "examples/78_checkpointing_fundamentals.py"
)
SPEC = importlib.util.spec_from_file_location(
    "checkpointing_fundamentals", EXAMPLE_PATH
)
assert SPEC is not None and SPEC.loader is not None
EXPERIMENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPERIMENT)
ACTIVITIES = EXPERIMENT.ACTIVITIES
THREAD_CONFIG = EXPERIMENT.THREAD_CONFIG
build_graph = EXPERIMENT.build_graph


def test_uncheckpointed_invocations_have_independent_state():
    graph = build_graph()
    results = [
        graph.invoke({"activity": activity, "history": [], "execution_count": 0})
        for activity in ACTIVITIES
    ]
    assert [result["history"] for result in results] == [[item] for item in ACTIVITIES]
    assert [result["execution_count"] for result in results] == [1, 1, 1]


def test_checkpointed_invocations_accumulate_and_replace_activity():
    graph = build_graph(InMemorySaver())
    results = [
        graph.invoke({"activity": activity}, THREAD_CONFIG) for activity in ACTIVITIES
    ]
    assert [result["history"] for result in results] == [
        [ACTIVITIES[0]],
        list(ACTIVITIES[:2]),
        list(ACTIVITIES),
    ]
    assert [result["execution_count"] for result in results] == [1, 2, 3]
    assert [result["activity"] for result in results] == list(ACTIVITIES)


def test_latest_snapshot_has_completed_values_and_no_pending_nodes():
    graph = build_graph(InMemorySaver())
    for activity in ACTIVITIES:
        graph.invoke({"activity": activity}, THREAD_CONFIG)
    snapshot = graph.get_state(THREAD_CONFIG)
    assert snapshot.values == {
        "activity": ACTIVITIES[-1],
        "history": list(ACTIVITIES),
        "execution_count": 3,
    }
    assert snapshot.next == ()
    assert snapshot.config["configurable"]["thread_id"] == "research-001"
    assert snapshot.metadata
    assert snapshot.created_at


def test_fresh_checkpointer_does_not_load_reused_thread_id():
    first_graph = build_graph(InMemorySaver())
    for activity in ACTIVITIES:
        first_graph.invoke({"activity": activity}, THREAD_CONFIG)
    fresh_graph = build_graph(InMemorySaver())
    result = fresh_graph.invoke({"activity": "Fresh storage"}, THREAD_CONFIG)
    assert result["history"] == ["Fresh storage"]
    assert result["execution_count"] == 1
    assert result["activity"] == "Fresh storage"
