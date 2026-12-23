import importlib.util
from pathlib import Path

from aion.observability import (
    ResourceMetric,
    format_resource_summary,
    summarise_plan_execution,
    summarise_research_run,
    summarise_research_session,
)

ROOT = Path(__file__).parents[1]


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


example113 = _load(
    "resource_example_113_test", "examples/113_unified_resource_summaries.py"
)
fixture111 = example113.fixture111
fixture100 = example113.fixture100


def test_complete_zero_and_unavailable_are_distinct():
    zero = ResourceMetric(
        name="model_invocations",
        unit="count",
        known_subtotal=0,
        complete_total=0,
        completeness="complete",
        basis="measured",
        source="fixture",
    )
    unavailable = ResourceMetric(
        name="physical_attempts",
        unit="count",
        completeness="unavailable",
        basis="unknown",
        source="not supplied",
    )
    assert zero.complete_total == 0
    assert unavailable.known_subtotal is None


def test_plan_summary_counts_only_dispatched_numerical_operations_and_zero_calls():
    import time

    from aion.iterative_investigation import InvestigationBudgets

    dependencies = fixture100.make_dependencies("numerical")
    runtime = dependencies.investigation_factory(
        question=fixture100.NUMERICAL_QUESTION,
        run_id="resource-summary-test",
        model=dependencies.model,
        budgets=InvestigationBudgets(),
        overall_deadline=time.monotonic() + 30,
        model_execution_kind="simulated",
    )
    result = runtime.invoke().execution
    summary = summarise_plan_execution(result)
    assert summary.metric("numerical_operations").complete_total == 2
    assert summary.metric("model_invocation_attempts").complete_total == 0
    assert summary.metric("input_tokens").completeness == "not_applicable"
    assert (
        summary.metric("action_dispatches").complete_total
        == result.resources.handler_dispatches
    )


def test_incomplete_usage_preserves_independent_known_subtotals_and_uncertainty():
    mixed = example113._synthetic_partial_usage(fixture111._timeout_result())
    summary = summarise_research_run(mixed)
    assert summary.metric("input_tokens").known_subtotal == 1200
    assert summary.metric("input_tokens").complete_total is None
    assert summary.metric("output_tokens").known_subtotal == 500
    assert summary.metric("total_tokens").known_subtotal == 1700
    assert summary.metric("uncertain_model_invocation_outcomes").known_subtotal == 1
    rendered = format_resource_summary(summary)
    assert "known subtotal=1200 tokens; total=unknown" in rendered


def test_input_and_output_token_completeness_are_independent():
    mixed = example113._synthetic_partial_usage(fixture111._timeout_result())
    outcome = dict(mixed.investigation_outcome or {})
    resources = dict(outcome["resources"])
    rows = [dict(row) for row in resources["model_call_records"]]
    rows[0]["output_tokens"] = None
    resources["model_call_records"] = rows
    outcome["resources"] = resources
    mixed = mixed.model_copy(update={"investigation_outcome": outcome})
    summary = summarise_research_run(mixed)
    assert summary.metric("input_tokens").known_subtotal == 1200
    assert summary.metric("output_tokens").known_subtotal is None
    assert summary.metric("total_tokens").known_subtotal == 1200


def test_aggregate_and_individual_usage_are_not_added_twice():
    result = fixture111._nonpersistent("evidence", "resource-summary-overlap")
    mixed = example113._synthetic_mixed_usage(result)
    summary = summarise_research_run(mixed)
    assert summary.metric("input_tokens").complete_total == 2000
    assert summary.metric("output_tokens").complete_total == 700
    assert summary.metric("total_tokens").complete_total == 2700


def test_session_summary_distinguishes_history_supplied_from_missing_and_is_read_only():
    session, rows, _trace = fixture111._persistent_complete("resource-summary-session")
    state_before = session.to_json()
    rows_before = tuple(rows)
    with_history = summarise_research_session(session, operation_history=rows)
    without_history = summarise_research_session(session)
    assert with_history.metric("physical_operation_attempts").complete_total == len(
        {row["attempt_id"] for row in rows}
    )
    assert with_history.metric("logical_operations").complete_total <= len(rows)
    duplicated = summarise_research_session(
        session, operation_history=(*rows, *rows[:1])
    )
    assert duplicated.metric("physical_operation_attempts").complete_total == (
        with_history.metric("physical_operation_attempts").complete_total
    )
    assert (
        without_history.metric("physical_operation_attempts").completeness
        == "unavailable"
    )
    assert session.to_json() == state_before
    assert tuple(rows) == rows_before

    synthetic = session.model_copy(
        update={
            "progress": {
                **session.progress,
                "resource_consumption": {"action_dispatches": 3},
                "proposed_resource_estimate": {"action_dispatches": 1},
            }
        }
    )
    supplied = summarise_research_session(synthetic, operation_history=rows)
    assert supplied.metric("supplied_prior_action_dispatches").basis == "supplied"
    assert supplied.metric("estimated_next_action_dispatches").basis == "estimated"
    assert supplied.metric("supplied_prior_action_dispatches").complete_total == 3


def test_completed_result_reuse_does_not_inflate_physical_attempt_count():
    fixture112 = _load(
        "trace_recovery_fixture_112", "examples/112_trace_continuation_and_recovery.py"
    )
    recovered = fixture112.scenario_d()
    summary = summarise_research_session(
        recovered["session"], operation_history=recovered["rows"]
    )
    assert summary.metric("physical_operation_attempts").complete_total == len(
        {row["attempt_id"] for row in recovered["rows"] if row["dispatched_at"]}
    )
    assert summary.metric("reused_completed_outcomes").complete_total == 1


def test_unresolved_store_row_is_visible_without_becoming_completed():
    fixture112 = _load(
        "trace_unresolved_fixture_112",
        "examples/112_trace_continuation_and_recovery.py",
    )
    unresolved = fixture112.scenario_e()
    summary = summarise_research_session(
        unresolved["session"], operation_history=unresolved["rows"]
    )
    assert summary.metric("physical_operation_attempts").complete_total == 1
    assert summary.metric("completed_operation_outcomes").complete_total == 0
    assert summary.metric("unresolved_operation_attempts").complete_total == 1


def test_human_intervention_summary_uses_history_and_pending_request_separately():
    fixture112 = _load(
        "trace_intervention_fixture_112",
        "examples/112_trace_continuation_and_recovery.py",
    )
    scenario = fixture112.scenario_c()
    completed = summarise_research_session(scenario["session"])
    assert completed.metric("intervention_decisions").complete_total == 1
    assert completed.metric("pending_interventions").complete_total == 0
    assert completed.metric("intervention_requests").complete_total == 1
