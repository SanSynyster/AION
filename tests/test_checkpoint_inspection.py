"""Deterministic contracts for Experiment 78C checkpoint inspection."""

import importlib.util
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1] / "examples/80_checkpoint_inspection.py"
)
SPEC = importlib.util.spec_from_file_location("checkpoint_inspection", EXAMPLE_PATH)
assert SPEC is not None and SPEC.loader is not None
EXPERIMENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPERIMENT)


def run_graph():
    saver = InMemorySaver()
    graph = EXPERIMENT.build_graph(saver)
    config = {"configurable": {"thread_id": "test-checkpoints"}}
    final = graph.invoke({"question": EXPERIMENT.QUESTION}, config)
    return saver, graph, config, final


def test_final_state_and_stage_order_are_correct():
    _, _, _, final = run_graph()
    assert final["completed_stages"] == [
        "define_objective",
        "retrieve_evidence",
        "assess_evidence",
        "synthesise",
    ]
    assert final["execution_count"] == 4
    assert len(final["evidence"]) == 2
    assert final["answer"]


def test_history_shows_progressive_state_and_stage_outputs():
    _, graph, config, _ = run_graph()
    snapshots = list(graph.get_state_history(config))
    chronological = list(reversed(snapshots))
    assert snapshots[0].values["answer"]
    assert chronological[0].metadata["source"] == "input"
    assert chronological[0].next == ("__start__",)
    after_objective = next(
        item for item in chronological if item.next == ("retrieve_evidence",)
    )
    after_retrieval = next(
        item for item in chronological if item.next == ("assess_evidence",)
    )
    before_synthesis = next(
        item for item in chronological if item.next == ("synthesise",)
    )
    assert after_objective.values["completed_stages"] == ["define_objective"]
    assert after_objective.values["evidence"] == []
    assert after_retrieval.values["completed_stages"] == [
        "define_objective",
        "retrieve_evidence",
    ]
    assert len(after_retrieval.values["evidence"]) == 2
    assert "assessment" not in after_retrieval.values
    assert "answer" not in before_synthesis.values
    assert snapshots[0].values["completed_stages"][-1] == "synthesise"


def test_historical_retrieval_matches_selected_checkpoint_without_changing_latest():
    _, graph, config, _ = run_graph()
    snapshots = list(graph.get_state_history(config))
    selected = next(item for item in snapshots if item.next == ("assess_evidence",))
    latest_id = snapshots[0].config["configurable"]["checkpoint_id"]
    retrieved = graph.get_state(selected.config)
    after = graph.get_state(config)
    assert retrieved.values == selected.values
    assert retrieved.next == selected.next
    assert retrieved.values["execution_count"] == 2
    assert len(retrieved.values["evidence"]) == 2
    assert "assessment" not in retrieved.values
    assert "answer" not in retrieved.values
    assert after.config["configurable"]["checkpoint_id"] == latest_id
    assert after.values == snapshots[0].values


def test_observed_parent_references_resolve_for_linear_history():
    _, graph, config, _ = run_graph()
    snapshots = list(graph.get_state_history(config))
    with_parent = [item for item in snapshots if item.parent_config]
    assert with_parent
    assert snapshots[-1].parent_config is None
    assert snapshots[0].parent_config is not None
    for item in with_parent:
        parent = graph.get_state(item.parent_config)
        assert (
            parent.config["configurable"]["checkpoint_id"]
            == (item.parent_config["configurable"]["checkpoint_id"])
        )


def test_invoke_and_both_stream_modes_have_equivalent_final_state():
    _, _, _, invoked = run_graph()
    final_states = []
    event_counts = {}
    for mode in ("updates", "values"):
        graph = EXPERIMENT.build_graph(InMemorySaver())
        config = {"configurable": {"thread_id": f"stream-{mode}"}}
        events = list(
            graph.stream({"question": EXPERIMENT.QUESTION}, config, stream_mode=mode)
        )
        event_counts[mode] = len(events)
        final = graph.get_state(config).values
        assert len(list(graph.get_state_history(config))) >= 5
        assert final["execution_count"] == 4
        assert final["completed_stages"] == invoked["completed_stages"]
        final_states.append(final)
    assert event_counts == {"updates": 4, "values": 5}
    assert final_states[0] == final_states[1] == invoked
