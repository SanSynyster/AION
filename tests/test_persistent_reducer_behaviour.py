"""Deterministic contracts for Experiment 78D reducer behaviour."""

import importlib.util
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Overwrite

EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1] / "examples/81_persistent_reducer_behaviour.py"
)
SPEC = importlib.util.spec_from_file_location(
    "persistent_reducer_behaviour", EXAMPLE_PATH
)
assert SPEC is not None and SPEC.loader is not None
EXPERIMENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPERIMENT)


def test_persistent_invocations_replace_scalars_and_accumulate_reducer_fields():
    graph, _ = EXPERIMENT.build_reducer_graph()
    config = EXPERIMENT.thread("test-primary")
    results = []
    for index in range(3):
        results.append(
            graph.invoke(
                {
                    "activity": f"activity-{index + 1}",
                    "status": f"status-{index + 1}",
                    "latest_evidence": [f"evidence-{index + 1}"],
                    "history": [],
                    "execution_count": 0,
                },
                config,
            )
        )
    assert results[-1]["activity"] == "activity-3"
    assert results[-1]["status"] == "status-3"
    assert results[-1]["latest_evidence"] == ["evidence-3"]
    assert results[-1]["history"] == ["activity-1", "activity-2", "activity-3"]
    assert results[-1]["execution_count"] == 3


def test_additive_update_reconstructed_state_duplicates_and_empty_update_preserves():
    graph, _ = EXPERIMENT.build_reducer_graph()
    incremental = EXPERIMENT.thread("test-incremental")
    graph.update_state(incremental, {"history": ["first", "second"]})
    graph.update_state(incremental, {"history": ["third"]})
    assert graph.get_state(incremental).values["history"] == [
        "first",
        "second",
        "third",
    ]

    reconstructed = EXPERIMENT.thread("test-reconstructed")
    graph.update_state(reconstructed, {"history": ["first", "second"]})
    graph.update_state(reconstructed, {"history": ["first", "second", "third"]})
    before_empty = graph.get_state(reconstructed)
    assert before_empty.values["history"] == [
        "first",
        "second",
        "first",
        "second",
        "third",
    ]
    graph.update_state(reconstructed, {"history": []})
    assert len(graph.get_state(reconstructed).values["history"]) == 5
    assert graph.get_state(before_empty.config).values == before_empty.values


def test_update_state_applies_reducers_without_executing_processing_node():
    graph, calls = EXPERIMENT.build_reducer_graph()
    config = EXPERIMENT.thread("test-update-state")
    graph.invoke(
        {
            "activity": "Complete node",
            "status": "done",
            "history": [],
            "execution_count": 0,
            "latest_evidence": [],
        },
        config,
    )
    before = graph.get_state(config)
    calls_before = calls["calls"]
    updated_config = graph.update_state(
        config, {"status": "manual", "history": ["note"], "execution_count": 0}
    )
    after = graph.get_state(updated_config)
    assert after.values["status"] == "manual"
    assert after.values["history"] == ["Complete node", "note"]
    assert after.values["execution_count"] == 1
    assert calls["calls"] == calls_before
    assert (
        before.config["configurable"]["checkpoint_id"]
        != (after.config["configurable"]["checkpoint_id"])
    )
    assert after.metadata["source"] == "update"


def test_repeated_additive_updates_duplicate_without_idempotency():
    graph, _ = EXPERIMENT.build_reducer_graph()
    config = EXPERIMENT.thread("test-duplicate")
    update = {"history": ["same"], "execution_count": 1}
    graph.update_state(config, update)
    before_repeat = graph.get_state(config)
    graph.update_state(config, update)
    assert before_repeat.values["history"] == ["same"]
    assert graph.get_state(config).values["history"] == ["same", "same"]
    assert graph.get_state(config).values["execution_count"] == 2
    assert graph.get_state(before_repeat.config).values == before_repeat.values


def test_message_reducer_replaces_matching_id_and_keeps_historical_version():
    graph = EXPERIMENT.build_message_graph()
    config = EXPERIMENT.thread("test-messages")
    graph.update_state(config, {"messages": [HumanMessage("Question", id="h-1")]})
    graph.update_state(config, {"messages": [AIMessage("Initial", id="a-1")]})
    before_revision = graph.get_state(config)
    graph.update_state(config, {"messages": [AIMessage("Revised", id="a-1")]})
    latest = graph.get_state(config)
    assert [message.id for message in latest.values["messages"]] == ["h-1", "a-1"]
    assert latest.values["messages"][1].content == "Revised"
    assert before_revision.values["messages"][1].content == "Initial"


def test_stable_key_record_reducer_deduplicates_and_replaces_by_id():
    graph = EXPERIMENT.build_record_graph()
    config = EXPERIMENT.thread("test-records")
    updates = [
        {"evidence_id": "E1", "text": "one"},
        {"evidence_id": "E2", "text": "two"},
    ]
    for item in updates:
        graph.update_state(config, {"records": [item]})
    before_revision = graph.get_state(config)
    graph.update_state(config, {"records": [{"evidence_id": "E1", "text": "one"}]})
    assert len(graph.get_state(config).values["records"]) == 2
    graph.update_state(config, {"records": [{"evidence_id": "E2", "text": "revised"}]})
    assert graph.get_state(config).values["records"] == [
        {"evidence_id": "E1", "text": "one"},
        {"evidence_id": "E2", "text": "revised"},
    ]
    assert before_revision.values["records"][1]["text"] == "two"
    graph.update_state(config, {"records": [{"evidence_id": "E3", "text": "three"}]})
    assert [
        item["evidence_id"] for item in graph.get_state(config).values["records"]
    ] == [
        "E1",
        "E2",
        "E3",
    ]


def test_overwrite_bypasses_additive_reducer_and_keeps_old_checkpoint():
    graph, _ = EXPERIMENT.build_reducer_graph()
    config = EXPERIMENT.thread("test-overwrite")
    first_config = graph.update_state(
        config, {"history": ["old"], "execution_count": 1}
    )
    before = graph.get_state(first_config)
    overwritten_config = graph.update_state(
        first_config,
        {"history": Overwrite([]), "execution_count": Overwrite(0)},
    )
    latest = graph.get_state(overwritten_config)
    assert latest.values["history"] == []
    assert latest.values["execution_count"] == 0
    assert graph.get_state(first_config).values == before.values
    assert len(list(graph.get_state_history(config))) >= 2
