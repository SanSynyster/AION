"""Demonstrate latency summaries over deterministic AION execution records."""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path

from aion.iterative_investigation import InvestigationBudgets
from aion.observability import (
    LatencyMetric,
    format_latency_summary,
    summarise_plan_latency,
    summarise_research_latency,
    summarise_session_latency,
)

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load fixture {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixture = _load(
    "aion_latency_fixture_111", "examples/111_production_execution_traces.py"
)
numeric_fixtures = fixture.fixtures


def main() -> None:
    # A — actual direct-answer production path with deterministic injected model.
    direct = fixture._nonpersistent("direct", "latency-114-direct")
    direct_summary = summarise_research_latency(direct)
    assert direct_summary.metric("overall_execution").complete_total is not None
    assert (
        direct_summary.metric("investigation_provider_reported_duration").known_subtotal
        is None
    )
    print("A direct research (local end-to-end timing; fixture response)")
    print(format_latency_summary(direct_summary))

    # B — actual dependent numerical plan. Action timings are locally measured.
    dependencies = numeric_fixtures.make_dependencies("numerical")
    runtime = dependencies.investigation_factory(
        question=numeric_fixtures.NUMERICAL_QUESTION,
        run_id="latency-114-numerical",
        model=dependencies.model,
        budgets=InvestigationBudgets(),
        overall_deadline=time.monotonic() + 30,
        model_execution_kind="simulated",
    )
    plan = runtime.invoke().execution
    plan_summary = summarise_plan_latency(plan)
    assert {
        item.step_id: item.numerical_value
        for item in plan.output_summaries
        if item.numerical_value is not None
    } == {
        "mean": 80.0,
        "percentage_change": 15.0,
    }
    print(
        "\nB numerical execution (recorded operation-duration sum, not elapsed plan time)"
    )
    print(format_latency_summary(plan_summary))

    # C — actual deterministic evidence workflow.
    evidence = fixture._nonpersistent("evidence", "latency-114-evidence")
    evidence_summary = summarise_research_latency(evidence)
    print("\nC evidence-backed research (no reconstructed continuous timeline)")
    print(format_latency_summary(evidence_summary))

    # D — timeout fixture plus a labelled synthetic caller-wait value.
    timeout = fixture._timeout_result()
    outcome = dict(timeout.investigation_outcome or {})
    resources = dict(outcome.get("resources", {}))
    records = [dict(row) for row in resources.get("model_call_records", [])]
    records[0]["caller_wait_ms"] = 4000
    records[0]["server_execution_duration_ms"] = None
    resources["model_call_records"] = records
    timeout = timeout.model_copy(
        update={"investigation_outcome": {**outcome, "resources": resources}}
    )
    timeout_summary = summarise_research_latency(timeout)
    assert (
        timeout_summary.metric("investigation_caller_wait_duration").known_subtotal == 4
    )
    assert (
        timeout_summary.metric(
            "investigation_provider_reported_duration"
        ).known_subtotal
        is None
    )
    print(
        "\nD timeout (fixture status; 4s caller-wait value is synthetic; provider remains unknown)"
    )
    print(format_latency_summary(timeout_summary))

    # E — arithmetic controls are synthetic, not AION performance measurements.
    parent = LatencyMetric(
        name="parent",
        scope="end_to_end_elapsed",
        known_subtotal=30,
        complete_total=30,
        completeness="complete",
        basis="supplied",
        source="synthetic control",
    )
    child_sum = sum((10, 12, 8))
    overlap_sum, overlap_elapsed = sum((5, 4, 3)), 5
    partial = LatencyMetric(
        name="partial_operations",
        scope="operation_duration_sum",
        known_subtotal=5,
        completeness="incomplete",
        basis="measured",
        source="synthetic control",
    )
    assert parent.complete_total == 30 and child_sum == 30
    assert overlap_sum == 12 and overlap_elapsed == 5 and partial.complete_total is None
    print(
        f"\nE synthetic controls: parent=30s (children sum={child_sum}s); overlapping operation sum={overlap_sum}s, elapsed={overlap_elapsed}s; partial subtotal=5s, total=unknown"
    )

    # F — persistent production execution with supplied operation history.
    session, operation_rows, _trace = fixture._persistent_complete(
        "latency-114-session"
    )
    before = session.model_dump(mode="json")
    persistent = summarise_session_latency(session, operation_rows)
    assert session.model_dump(mode="json") == before
    print(
        "\nF persistent session (lifetime includes suspension/wait; operation time is original action time)"
    )
    print(format_latency_summary(persistent))
    print(
        "All latency scenarios passed; fixture providers/models were deterministic and local."
    )


if __name__ == "__main__":
    main()
