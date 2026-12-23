"""Deterministic tests for Experiment 80A dynamic interrupts."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
spec = importlib.util.spec_from_file_location(
    "aion_dynamic_interrupts", EXAMPLES / "86_dynamic_interrupts.py"
)
assert spec is not None and spec.loader is not None
experiment = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = experiment
spec.loader.exec_module(experiment)


def counters() -> dict[str, int]:
    return {
        "prepare_research": 0,
        "request_decision": 0,
        "finalise_research": 0,
        "before_interrupt": 0,
        "after_interrupt": 0,
    }


def test_interrupt_suspends_and_resume_restarts_only_interrupted_node() -> None:
    calls = counters()
    graph = experiment.build_research_graph(InMemorySaver(), calls)
    config = {"configurable": {"thread_id": "test-approval"}}
    result = graph.invoke({"question": experiment.QUESTION}, config)
    snapshot = graph.get_state(config)

    assert result["__interrupt__"][0].value["kind"] == "research_decision"
    assert snapshot.values["completed_stages"] == ["prepare_research"]
    assert snapshot.values["execution_count"] == 1
    assert "decision" not in snapshot.values
    assert "answer" not in snapshot.values
    assert snapshot.next == ("request_decision",)
    assert snapshot.tasks[0].interrupts[0].value == result["__interrupt__"][0].value

    before_inspection = dict(calls)
    checkpoint_before_inspection = snapshot.config["configurable"]["checkpoint_id"]
    graph.get_state(config)
    assert calls == before_inspection
    assert graph.get_state(config).config["configurable"]["checkpoint_id"] == (
        checkpoint_before_inspection
    )

    final = graph.invoke(Command(resume=True), config)
    assert final["decision"] is True
    assert final["status"] == "completed"
    assert final["completed_stages"] == [
        "prepare_research",
        "request_decision",
        "finalise_research",
    ]
    assert final["execution_count"] == 3
    assert calls == {
        "prepare_research": 1,
        "request_decision": 2,
        "finalise_research": 1,
        "before_interrupt": 2,
        "after_interrupt": 1,
    }
    assert graph.get_state(config).next == ()


def test_false_resume_and_thread_isolation() -> None:
    saver = InMemorySaver()
    approval_calls = counters()
    rejection_calls = counters()
    graph = experiment.build_research_graph(saver, approval_calls)
    reject_graph = experiment.build_research_graph(saver, rejection_calls)
    approval = {"configurable": {"thread_id": "test-isolation-approved"}}
    rejection = {"configurable": {"thread_id": "test-isolation-rejected"}}

    graph.invoke({"question": experiment.QUESTION}, approval)
    approval_state = graph.invoke(Command(resume=True), approval)
    reject_graph.invoke({"question": experiment.QUESTION}, rejection)
    rejected = reject_graph.invoke(Command(resume=False), rejection)

    assert rejected["decision"] is False
    assert rejected["status"] == "cancelled"
    assert "cancelled" in rejected["answer"]
    assert rejected["execution_count"] == 3
    assert graph.get_state(approval).values == approval_state

    isolated = {"configurable": {"thread_id": "test-isolation-third"}}
    graph.invoke({"question": experiment.QUESTION}, isolated)
    assert graph.get_state(isolated).next == ("request_decision",)
    assert graph.get_state(approval).values == approval_state
    assert graph.get_state(rejection).values == rejected

    try:
        graph.invoke(Command(resume=True), {"configurable": {"thread_id": "unseen"}})
    except KeyError as exc:
        assert str(exc) == "'question'"
    else:
        raise AssertionError("Unseen thread unexpectedly resumed")


def test_synthetic_side_effect_repeats_but_separate_node_does_not() -> None:
    repeated_events: list[str] = []
    graph = experiment.build_side_effect_graph(InMemorySaver(), repeated_events)
    config = {"configurable": {"thread_id": "test-synthetic-repeat"}}
    graph.invoke({}, config)
    graph.invoke(Command(resume=True), config)
    assert repeated_events == [
        "operation-before-interrupt",
        "operation-before-interrupt",
        "operation-after-interrupt",
    ]

    separate_events: list[str] = []
    separate = experiment.build_separate_node_graph(InMemorySaver(), separate_events)
    separate_config = {"configurable": {"thread_id": "test-separate-operation"}}
    separate.invoke({}, separate_config)
    separate.invoke(Command(resume=True), separate_config)
    assert separate_events == ["operation-node"]


def test_interrupt_without_checkpointer_observed_behavior() -> None:
    result = experiment.no_checkpointer_control()
    assert "__interrupt__" in result["initial_result"]
    assert result["resume"]["exception_type"] == "RuntimeError"
    assert "without checkpointer" in result["resume"]["message"]
    assert result["state_inspection"]["exception_type"] == "ValueError"
