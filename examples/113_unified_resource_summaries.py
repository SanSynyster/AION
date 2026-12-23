"""Demonstrate read-only resource summaries over deterministic AION results."""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path

from aion.iterative_investigation import InvestigationBudgets
from aion.observability import (
    ResourceSummary,
    format_resource_summary,
    summarise_plan_execution,
    summarise_research_run,
    summarise_research_session,
)

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load fixture {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixture111 = _load(
    "aion_resource_fixture_111", "examples/111_production_execution_traces.py"
)
fixture100 = fixture111.fixtures


def _synthetic_mixed_usage(result):
    """Explicit synthetic leaf rows plus one overlapping authoritative aggregate."""
    outcome = dict(result.investigation_outcome or {})
    resource_rows = dict(outcome.get("resources", {}))
    resource_rows["model_call_records"] = [
        {
            "purpose": "synthetic-call-a",
            "execution": "actual",
            "status": "completed",
            "input_tokens": 1200,
            "output_tokens": 300,
        },
        {
            "purpose": "synthetic-call-b",
            "execution": "actual",
            "status": "completed",
            "input_tokens": 800,
            "output_tokens": 400,
        },
    ]
    outcome["resources"] = resource_rows
    return result.model_copy(
        update={
            "investigation_outcome": outcome,
            "resource_measurements": result.resource_measurements.model_copy(
                update={
                    "model_call_attempts": 2,
                    "actual_model_calls": 2,
                    "simulated_model_calls": 0,
                    "input_tokens": 2000,
                    "output_tokens": 700,
                    "total_tokens": 2700,
                }
            ),
        }
    )


def _synthetic_partial_usage(timeout_result):
    """Keep the timeout fixture's shape and add one labelled known usage row."""
    outcome = dict(timeout_result.investigation_outcome or {})
    resource_rows = dict(outcome.get("resources", {}))
    resource_rows["model_call_records"] = [
        {
            "purpose": "synthetic-known-call",
            "execution": "actual",
            "status": "completed",
            "input_tokens": 1200,
            "output_tokens": 500,
        },
        {
            "purpose": "fixture-timeout-call",
            "execution": "actual",
            "status": "caller_wait_timeout",
            "client_wait_expired": True,
            "server_execution_status": "unknown",
            "input_tokens": None,
            "output_tokens": None,
            "error_type": "TimeoutError",
        },
    ]
    outcome["resources"] = resource_rows
    return timeout_result.model_copy(
        update={
            "investigation_outcome": outcome,
            "resource_measurements": timeout_result.resource_measurements.model_copy(
                update={
                    "model_call_attempts": 2,
                    "actual_model_calls": 2,
                    "simulated_model_calls": 0,
                    "input_tokens": None,
                    "output_tokens": None,
                    "total_tokens": None,
                }
            ),
        }
    )


def main() -> None:
    # A — direct run uses actual production result contracts with injected fixtures.
    direct = fixture111._nonpersistent("direct", "resource-111-direct")
    direct_summary = summarise_research_run(direct)
    assert (
        direct_summary.metric("model_invocation_attempts").complete_total
        == direct.resource_measurements.model_call_attempts
    )
    assert direct_summary.metric("registered_sources").completeness == "not_applicable"
    assert direct_summary.metric("simulated_input_tokens").known_subtotal == (
        direct.direct_invocation_outcome.get("input_tokens")
        if direct.direct_invocation_outcome
        else None
    )
    print("A direct deterministic research; no retrieval/document work")
    print(format_resource_summary(direct_summary))

    # B — production plan execution of two dependent calculations.
    dependencies = fixture100.make_dependencies("numerical")
    runtime = dependencies.investigation_factory(
        question=fixture100.NUMERICAL_QUESTION,
        run_id="resource-111-numerical",
        model=dependencies.model,
        budgets=InvestigationBudgets(),
        overall_deadline=time.monotonic() + 30,
        model_execution_kind="simulated",
    )
    plan_result = runtime.invoke().execution
    numeric_summary = summarise_plan_execution(plan_result)
    assert numeric_summary.metric("numerical_operations").complete_total == 2
    assert (
        numeric_summary.metric("action_dispatches").complete_total
        == plan_result.resources.handler_dispatches
    )
    assert {
        item.step_id: item.numerical_value
        for item in plan_result.output_summaries
        if item.numerical_value is not None
    } == {"mean": 80.0, "percentage_change": 15.0}
    print("\nB actual numerical plan (synthetic fixture values: 80 and 15%)")
    print(format_resource_summary(numeric_summary))

    # C — deterministic evidence workflow and workspace/ledger counts.
    evidence = fixture111._nonpersistent("evidence", "resource-111-evidence")
    evidence_summary = summarise_research_run(evidence)
    outcome = evidence.investigation_outcome or {}
    assert evidence_summary.metric("registered_sources").complete_total == len(
        outcome["source_workspace"]["sources"]
    )
    assert evidence_summary.metric("evidence_passages").complete_total == len(
        outcome["evidence_ledger"]["evidence"]
    )
    assert (
        evidence_summary.metric("action_dispatches").complete_total
        == evidence.resource_measurements.production_dispatches
    )
    counters = outcome["source_workspace"]["counters"]
    assert (
        evidence_summary.metric("source_inspection_operations").complete_total
        == counters["inspections_requested"]
    )
    assert (
        evidence_summary.metric("document_attempts").complete_total
        == counters["document_acquisition_attempts"]
    )
    assert (
        evidence_summary.metric("provider_requests").complete_total
        == evidence.resource_measurements.external_provider_operations
    )
    assert evidence_summary.metric("inspected_sources").completeness == "unavailable"
    print("\nC evidence-backed workflow; counts are result snapshots")
    print(format_resource_summary(evidence_summary))

    # D — timeout remains uncertain; partial known token subtotal is synthetic.
    timeout = _synthetic_partial_usage(fixture111._timeout_result())
    partial_summary = summarise_research_run(timeout)
    assert partial_summary.metric("input_tokens").known_subtotal == 1200
    assert partial_summary.metric("input_tokens").complete_total is None
    assert partial_summary.metric("output_tokens").known_subtotal == 500
    assert (
        partial_summary.metric("uncertain_model_invocation_outcomes").known_subtotal
        == 1
    )
    print(
        "\nD mixed timeout usage (one known call plus one uncertain timeout; known row synthetic)"
    )
    print(format_resource_summary(partial_summary))

    # E — explicit overlapping aggregate/leaf arithmetic control, labelled synthetic.
    overlap = summarise_research_run(_synthetic_mixed_usage(evidence))
    assert overlap.metric("input_tokens").complete_total == 2000
    assert overlap.metric("input_tokens").complete_total != 4000
    print("\nE overlapping aggregate and individual rows (synthetic control)")
    print(
        "input_tokens=2000 tokens (aggregate selected once; leaf rows are provenance, not additive)"
    )

    # F — persistent state and supplied store rows; projection itself is read-only.
    session, operation_rows, _trace = fixture111._persistent_complete(
        "resource-111-session"
    )
    rows_before = tuple(operation_rows)
    persistent_summary = summarise_research_session(
        session, operation_history=operation_rows
    )
    no_history = summarise_research_session(session)
    assert tuple(operation_rows) == rows_before
    assert persistent_summary.metric(
        "physical_operation_attempts"
    ).complete_total == len({row["attempt_id"] for row in operation_rows})
    request_counters = session.source_workspace.counters
    assert persistent_summary.metric("provider_requests").complete_total == sum(
        request_counters[name]
        for name in (
            "search_http_requests",
            "inspection_http_requests",
            "document_http_requests",
        )
    )
    assert (
        no_history.metric("physical_operation_attempts").completeness == "unavailable"
    )
    synthetic_progress = {
        **session.progress,
        "resource_consumption": {
            "model_calls": 2,
            "action_dispatches": 3,
            "document_attempts": 1,
        },
        "proposed_resource_estimate": {
            "model_calls": 1,
            "action_dispatches": 1,
            "document_attempts": 0,
        },
    }
    with_supplied = session.model_copy(update={"progress": synthetic_progress})
    supplied_summary = summarise_research_session(
        with_supplied, operation_history=operation_rows
    )
    assert (
        supplied_summary.metric("supplied_prior_action_dispatches").basis == "supplied"
    )
    assert (
        supplied_summary.metric("estimated_next_action_dispatches").basis == "estimated"
    )
    print(
        "\nF persistent summary (operation history supplied; no-history counts remain unavailable)"
    )
    print(format_resource_summary(persistent_summary))

    # Typed construction is exposed for callers that want a narrow return annotation.
    assert isinstance(direct_summary, ResourceSummary)


if __name__ == "__main__":
    main()
