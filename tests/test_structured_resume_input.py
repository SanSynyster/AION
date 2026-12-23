"""Deterministic structured-resume tests for Experiment 80B."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import ValidationError

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
spec = importlib.util.spec_from_file_location(
    "aion_structured_resume_input", EXAMPLES / "87_structured_resume_input.py"
)
assert spec is not None and spec.loader is not None
experiment = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = experiment
spec.loader.exec_module(experiment)


@pytest.mark.parametrize(
    "response",
    [
        {
            key: value
            for key, value in experiment.valid_focused().items()
            if key != "research_scope"
        },
        {**experiment.valid_focused(), "research_scope": ""},
        {**experiment.valid_focused(), "research_scope": "x" * 501},
        {**experiment.valid_focused(), "strategy": "unknown"},
        {**experiment.valid_focused(), "strategy": "comparative"},
        {
            **experiment.valid_focused(),
            "comparison_metrics": ["one", "two", "three", "four", "five", "six"],
        },
        {**experiment.valid_focused(), "comparison_metrics": ["  "]},
        {**experiment.valid_focused(), "publication_year_from": 1899},
        {**experiment.valid_focused(), "maximum_sources": 21},
        {**experiment.valid_focused(), "maximum_sources": "5"},
        {**experiment.valid_focused(), "peer_reviewed_only": "false"},
        {**experiment.valid_focused(), "unexpected": True},
        "not a dictionary",
    ],
)
def test_explicit_validation_rejects_invalid_inputs(response) -> None:
    assert experiment.concise_validation_errors(response)


def test_valid_routes_preserve_external_data_and_thread_isolation() -> None:
    saver = InMemorySaver()
    comparative_counters = experiment.fresh_counters()
    comparative_graph = experiment.build_clarification_graph(
        saver, comparative_counters
    )
    comparative = experiment.run_valid_case(
        "test-comparative",
        experiment.valid_comparative(),
        comparative_graph,
        comparative_counters,
    )
    focused_counters = experiment.fresh_counters()
    focused_graph = experiment.build_clarification_graph(saver, focused_counters)
    focused = experiment.run_valid_case(
        "test-focused", experiment.valid_focused(), focused_graph, focused_counters
    )

    assert comparative["final"]["input_origin"] == "user_supplied"
    assert comparative["final"]["selected_strategy"] == "comparative"
    assert comparative["final"]["research_plan"]["plan_kind"] == "comparative"
    assert comparative["final"]["research_plan"]["retrieval_performed"] is False
    assert focused["final"]["selected_strategy"] == "focused"
    assert focused["final"]["clarification"]["publication_year_from"] is None
    assert focused["final"]["clarification"]["peer_reviewed_only"] is False
    assert focused["final"]["research_plan"]["plan_kind"] == "focused"
    assert (
        comparative_graph.get_state(comparative["config"]).values
        == comparative["final"]
    )
    assert comparative["final_snapshot"]["next"] == ()
    assert comparative_counters["prepare_entries"] == 1
    assert comparative_counters["clarification_entries"] == 2
    assert comparative_counters["responses_after_interrupt"] == 1
    assert comparative_counters["successful_validations"] == 1
    assert comparative_counters["comparative_plan_entries"] == 1
    assert comparative["final"]["execution_count"] == 3
    assert focused_counters["focused_plan_entries"] == 1


def test_json_schema_is_metadata_but_pydantic_type_validates_resume() -> None:
    counters = {"entries": 0, "after_interrupt": 0}
    graph = experiment.build_schema_probe(InMemorySaver(), counters)
    config = {"configurable": {"thread_id": "test-schema-validation"}}
    first = graph.invoke({}, config)
    pending_interrupt = first["__interrupt__"][0]
    assert pending_interrupt.response_schema["required"] == list(
        experiment.APPLICATION_RESPONSE_SCHEMA["required"]
    )

    with pytest.raises(ValidationError):
        graph.invoke(Command(resume={pending_interrupt.id: {"wrong": True}}), config)
    assert graph.get_state(config).tasks[0].interrupts
    assert counters["after_interrupt"] == 0

    result = graph.invoke(
        Command(resume={pending_interrupt.id: experiment.valid_focused()}), config
    )
    assert result["received"]["publication_year_from"] is None
    assert counters == {"entries": 3, "after_interrupt": 1}


def test_invalid_correction_and_bounded_attempts() -> None:
    saver = InMemorySaver()
    correction_counts = experiment.fresh_counters()
    graph = experiment.build_clarification_graph(saver, correction_counts)
    config = {"configurable": {"thread_id": "test-correction"}}
    graph.invoke({"question": experiment.QUESTION}, config)
    first = graph.get_state(config).tasks[0].interrupts[0]
    rejected = graph.invoke(
        Command(
            resume={
                first.id: {**experiment.valid_comparative(), "maximum_sources": 100}
            }
        ),
        config,
    )
    assert rejected["status"] == "awaiting_clarification"
    assert rejected["__interrupt__"][0].value["attempt"] == 2
    rejected_snapshot = graph.get_state(config)
    second = rejected_snapshot.tasks[0].interrupts[0]
    assert rejected_snapshot.values.get("clarification") is None
    assert rejected_snapshot.values["clarification_attempts"] == 1
    assert (
        rejected_snapshot.values["clarification_errors"][0]["field"]
        == "maximum_sources"
    )
    assert "maximum_sources" in second.value["validation_errors"][0]["field"]
    final = graph.invoke(
        Command(resume={second.id: experiment.valid_comparative()}), config
    )
    assert final["clarification_errors"] == []
    assert final["clarification_attempts"] == 2
    assert final["input_origin"] == "user_supplied"
    assert final["status"] == "completed"
    assert correction_counts["rejected_validations"] == 1
    assert correction_counts["successful_validations"] == 1
    assert correction_counts["clarification_entries"] == 4
    assert final["execution_count"] == 4

    limit_counts = experiment.fresh_counters()
    limit_graph = experiment.build_clarification_graph(saver, limit_counts)
    limit_config = {"configurable": {"thread_id": "test-limit"}}
    limit_graph.invoke({"question": experiment.QUESTION}, limit_config)
    for _ in range(experiment.MAX_INVALID_ATTEMPTS):
        current = limit_graph.get_state(limit_config)
        interrupt_item = current.tasks[0].interrupts[0]
        result = limit_graph.invoke(
            Command(
                resume={
                    interrupt_item.id: {
                        **experiment.valid_focused(),
                        "maximum_sources": 99,
                    }
                }
            ),
            limit_config,
        )
    final_limit = limit_graph.get_state(limit_config)
    assert result["status"] == "clarification_limit"
    assert "clarification" not in final_limit.values
    assert "research_plan" not in final_limit.values
    assert final_limit.values["clarification_attempts"] == 3
    assert final_limit.next == ()
    assert limit_counts["rejected_validations"] == 3
    assert limit_counts["clarification_entries"] == 6
    assert final_limit.values["execution_count"] == 5


def test_historical_inspection_does_not_execute_nodes() -> None:
    counters = experiment.fresh_counters()
    graph = experiment.build_clarification_graph(InMemorySaver(), counters)
    config = {"configurable": {"thread_id": "test-history-structured"}}
    first = graph.invoke({"question": experiment.QUESTION}, config)
    interrupt_item = first["__interrupt__"][0]
    graph.invoke(
        Command(resume={interrupt_item.id: experiment.valid_focused()}), config
    )
    latest = graph.get_state(config)
    calls = dict(counters)
    history = list(graph.get_state_history(config))
    assert any(snapshot.next == ("request_clarification",) for snapshot in history)
    assert any(
        snapshot.values.get("input_origin") == "user_supplied" for snapshot in history
    )
    assert calls == counters
    assert graph.get_state(config).values == latest.values
