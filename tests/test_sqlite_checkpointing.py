"""Deterministic SQLite checkpoint tests using isolated temporary databases."""

import importlib.util
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1] / "examples/82_sqlite_checkpointing.py"
)
SPEC = importlib.util.spec_from_file_location("sqlite_checkpointing", EXAMPLE_PATH)
assert SPEC is not None and SPEC.loader is not None
EXPERIMENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPERIMENT)
build_graph = EXPERIMENT.build_graph


def thread_config():
    return {"configurable": {"thread_id": "sqlite-test-thread"}}


def run_three(graph):
    result = None
    for activity in ("Question", "Literature", "Evidence"):
        result = graph.invoke({"activity": activity}, thread_config())
    return result


def test_sqlite_accumulates_and_restores_with_new_graph_and_saver(tmp_path: Path):
    database = tmp_path / "checkpoints.sqlite"
    with SqliteSaver.from_conn_string(str(database)) as saver:
        graph = build_graph(saver)
        result = run_three(graph)
        latest = graph.get_state(thread_config())
        saved_id = latest.config["configurable"]["checkpoint_id"]
        history = list(graph.get_state_history(thread_config()))
    assert database.exists()
    assert result["history"] == ["Question", "Literature", "Evidence"]
    assert result["execution_count"] == 3

    with SqliteSaver.from_conn_string(str(database)) as reopened_saver:
        reopened_graph = build_graph(reopened_saver)
        restored = reopened_graph.get_state(thread_config())
        assert reopened_saver is not saver
        assert reopened_graph is not graph
        assert restored.values == latest.values
        assert restored.config["configurable"]["checkpoint_id"] == saved_id
        assert len(list(reopened_graph.get_state_history(thread_config()))) == len(
            history
        )
        assert restored.parent_config is not None


def test_continue_after_reopen_and_preserve_earlier_checkpoint(tmp_path: Path):
    database = tmp_path / "continued.sqlite"
    with SqliteSaver.from_conn_string(str(database)) as saver:
        graph = build_graph(saver)
        run_three(graph)
        historical = next(
            item
            for item in graph.get_state_history(thread_config())
            if item.values.get("execution_count") == 3
        )
        historical_config = historical.config

    with SqliteSaver.from_conn_string(str(database)) as saver:
        graph = build_graph(saver)
        before_id = graph.get_state(thread_config()).config["configurable"][
            "checkpoint_id"
        ]
        result = graph.invoke({"activity": "Assess"}, thread_config())
        latest = graph.get_state(thread_config())
        assert result["history"] == ["Question", "Literature", "Evidence", "Assess"]
        assert result["execution_count"] == 4
        assert latest.config["configurable"]["checkpoint_id"] != before_id
        old_state = graph.get_state(historical_config)
        latest_id = latest.config["configurable"]["checkpoint_id"]
        assert old_state.values["execution_count"] == 3
        assert old_state.values["history"] == ["Question", "Literature", "Evidence"]
        assert (
            graph.get_state(thread_config()).config["configurable"]["checkpoint_id"]
            == latest_id
        )

    with SqliteSaver.from_conn_string(str(database)) as saver:
        restored = build_graph(saver).get_state(thread_config())
        assert restored.values["execution_count"] == 4
        assert restored.values["history"][-1] == "Assess"


def test_same_thread_id_in_another_database_has_independent_state(tmp_path: Path):
    original_db = tmp_path / "original.sqlite"
    separate_db = tmp_path / "separate.sqlite"
    with SqliteSaver.from_conn_string(str(original_db)) as saver:
        graph = build_graph(saver)
        run_three(graph)
    with SqliteSaver.from_conn_string(str(separate_db)) as saver:
        graph = build_graph(saver)
        assert graph.get_state(thread_config()).values == {}
        result = graph.invoke({"activity": "Separate"}, thread_config())
        assert result["history"] == ["Separate"]
        assert result["execution_count"] == 1
    with SqliteSaver.from_conn_string(str(original_db)) as saver:
        original = build_graph(saver).get_state(thread_config())
        assert original.values["history"] == ["Question", "Literature", "Evidence"]
        assert original.values["execution_count"] == 3
