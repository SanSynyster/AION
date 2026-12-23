"""Focused tests for Experiment 80C sequential interrupt behavior."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
spec = importlib.util.spec_from_file_location(
    "aion_sequential_interrupts", EXAMPLES / "88_sequential_interrupts.py"
)
assert spec is not None and spec.loader is not None
experiment = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = experiment
spec.loader.exec_module(experiment)


def test_successful_sequential_decisions_and_history() -> None:
    run = experiment.run_successful_workflow()
    final = run["final"]
    assert final["decision_history"] == [
        {
            "plan_version": 1,
            "decision": "approve",
            "revision_note": None,
            "origin": "user_supplied",
        }
    ]
    assert final["input_origin"] == "user_supplied"
    assert final["synthesis_preferences"]["format"] == "detailed"
    assert (
        final["final_report"]["label"]
        == "synthetic educational report; not research findings"
    )
    assert final["execution_count"] == 7
    assert run["metrics"]["synthetic_research_operations"] == 1
    assert run["metrics"]["node_entries"]["prepare_research"] == 1
    assert run["metrics"]["node_entries"]["construct_plan"] == 1
    assert run["metrics"]["node_entries"]["execute_synthetic_research"] == 1
    assert run["metrics"]["node_entries"]["finalise_report"] == 1
    assert run["metrics"]["node_entries"]["request_clarification"] == 2
    assert run["metrics"]["node_entries"]["request_plan_decision"] == 2
    assert run["metrics"]["node_entries"]["request_synthesis_preferences"] == 2
    assert len(set(run["interrupt_ids"])) == 3
    assert run["latest"].next == ()
    assert run["parent_references_resolve"] is True

    stage_decision = run["stage_snapshots"][1]
    assert stage_decision["clarification_present"] is True
    assert stage_decision["decision_history"] == []
    assert stage_decision["synthetic_findings_present"] is False
    stage_preferences = run["stage_snapshots"][2]
    assert stage_preferences["decision_history"][0]["decision"] == "approve"
    assert stage_preferences["synthetic_findings_present"] is True
    assert stage_preferences["final_report_present"] is False

    calls = dict(run["metrics"]["node_entries"])
    latest_id = run["latest"].config["configurable"]["checkpoint_id"]
    list(run["graph"].get_state_history(run["config"]))
    assert calls == run["metrics"]["node_entries"]
    assert (
        run["graph"].get_state(run["config"]).config["configurable"]["checkpoint_id"]
        == latest_id
    )


def test_rejection_revision_and_revision_limit() -> None:
    rejected, rejection_metrics, _, _ = experiment.run_rejection()
    assert rejected["status"] == "cancelled"
    assert rejected["plan_decision"]["decision"] == "reject"
    assert "final_report" not in rejected
    assert rejection_metrics["synthetic_research_operations"] == 0
    assert (
        rejection_metrics["node_entries"].get("request_synthesis_preferences", 0) == 0
    )

    revised, final, metrics = experiment.run_revision()
    assert revised.values["status"] == "completed"
    assert final["plan_version"] == 2
    assert final["revision_count"] == 1
    assert final["decision_history"] == [
        {
            "plan_version": 1,
            "decision": "revise",
            "revision_note": "Include methodological comparability explicitly.",
            "origin": "user_supplied",
        },
        {
            "plan_version": 2,
            "decision": "approve",
            "revision_note": None,
            "origin": "user_supplied",
        },
    ]
    assert "methodological comparability" in final["plan"]["steps"][-1]
    assert final["synthetic_findings"]["plan_version"] == 2
    assert metrics["synthetic_research_operations"] == 1
    assert metrics["plan_revisions"] == 1

    limited, limit_result, limit_metrics = experiment.run_revision("revise")
    assert limited.values["status"] == "revision_limit"
    assert len(limited.values["decision_history"]) == 2
    assert (
        limited.values["decision_history"][-1]["revision_note"]
        == "Request another revision."
    )
    assert "final_report" not in limited.values
    assert limited.next == ()
    assert limit_result["status"] == "revision_limit"
    assert limit_metrics["synthetic_research_operations"] == 0


def test_same_node_and_separate_node_interrupt_semantics() -> None:
    same_observations, same_final, same_trace = experiment.run_multi_interrupt_control(
        False
    )
    separate_observations, separate_final, separate_trace = (
        experiment.run_multi_interrupt_control(True)
    )
    expected = {
        "first": "accepted-first",
        "second": "accepted-second",
        "third": "accepted-third",
    }
    assert same_final == separate_final == expected
    assert same_trace["entries"] == 4
    assert same_trace["calls"] == 9
    assert same_trace["returns"] == 6
    assert same_trace["events"].count("before:first") == 4
    assert same_trace["events"].count("between:first-second:accepted-first") == 3
    assert same_trace["events"].count("between:second-third:accepted-second") == 2
    assert same_trace["events"].count("after:third:accepted-third") == 1
    assert same_observations[0]["state_after"] == {}
    assert same_observations[1]["state_after"] == {}

    assert separate_trace["entries"] == 6
    assert separate_trace["calls"] == 6
    assert separate_trace["returns"] == 3
    assert separate_observations[0]["state_after"] == {"first": "accepted-first"}
    assert separate_observations[1]["state_after"] == {
        "first": "accepted-first",
        "second": "accepted-second",
    }
    assert separate_observations[2]["state_after"] == expected


def test_stage_contracts_and_stale_interrupt_boundary() -> None:
    outcomes = experiment.validate_stage_contracts()
    assert all(result.startswith("rejected:") for result in outcomes.values())

    trace = {"entries": 0, "calls": 0, "returns": 0, "events": []}
    graph = experiment.build_same_node_graph(InMemorySaver(), trace)
    config = {"configurable": {"thread_id": "test-stale-id"}}
    graph.invoke({}, config)
    old_id = experiment.current_interrupt(graph, config).id
    graph.invoke(Command(resume={old_id: "first-ok"}), config)
    active_id = experiment.current_interrupt(graph, config).id
    assert active_id != old_id
    boundary = experiment.resume_at_expected_identity(graph, config, old_id, "stale")
    assert boundary == {
        "accepted": False,
        "current_id": active_id,
        "reason": "stale interrupt id",
    }

    stale_result = graph.invoke(Command(resume={old_id: "stale"}), config)
    pending = experiment.current_interrupt(graph, config)
    assert stale_result["__interrupt__"]
    # Installed behavior consumed the stale mapping value at the next positional call.
    assert pending.value["step"] == "third"
    assert "between:second-third:stale" in trace["events"]
    assert graph.get_state(config).values == {}
