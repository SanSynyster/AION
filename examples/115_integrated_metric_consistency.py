"""Evaluate resource and latency-summary consistency with deterministic AION paths."""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from aion.iterative_investigation import InvestigationBudgets
from aion.observability import (
    LatencyMetric,
    ResourceMetric,
    deserialize_trace,
    format_latency_summary,
    format_resource_summary,
    format_trace,
    project_plan_execution,
    project_research_run,
    project_research_session,
    serialize_trace,
    summarise_plan_execution,
    summarise_plan_latency,
    summarise_research_latency,
    summarise_research_run,
    summarise_research_session,
    summarise_session_latency,
)
from aion.session_manager import ResearchSessionManager

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, filename: str):
    path = ROOT / "examples" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load fixture {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixture100 = _load("integrated_metric_fixture_100", "100_persistent_research_graph.py")
fixture101 = _load(
    "integrated_metric_fixture_101", "101_resumable_research_investigation.py"
)
fixture107 = _load(
    "integrated_metric_fixture_107", "107_integrated_operation_recovery_evaluation.py"
)
fixture111 = _load(
    "integrated_metric_fixture_111", "111_production_execution_traces.py"
)


def _plan_numeric():
    deps = fixture100.make_dependencies("numerical")
    runtime = deps.investigation_factory(
        question=fixture100.NUMERICAL_QUESTION,
        run_id="metric-115-plan",
        model=deps.model,
        budgets=InvestigationBudgets(),
        overall_deadline=time.monotonic() + 30,
        model_execution_kind="simulated",
    )
    return runtime.invoke().execution, runtime.plan


def _metric_difference(
    left: ResourceMetric, right: ResourceMetric
) -> int | float | None:
    """Compare complete resource totals only when names and units agree."""
    if left.name != right.name or left.unit != right.unit:
        return None
    if left.basis != right.basis:
        return None
    if left.completeness != "complete" or right.completeness != "complete":
        return None
    if left.complete_total is None or right.complete_total is None:
        return None
    return right.complete_total - left.complete_total


def _latency_difference(left: LatencyMetric, right: LatencyMetric) -> float | None:
    if left.name != right.name or left.scope != right.scope or left.unit != right.unit:
        return None
    if left.basis != right.basis:
        return None
    if left.completeness != "complete" or right.completeness != "complete":
        return None
    if left.complete_total is None or right.complete_total is None:
        return None
    return right.complete_total - left.complete_total


def _numerical_persistent():
    with TemporaryDirectory(prefix="aion-115-numeric-") as directory:
        root = Path(directory)
        sid = "metric-115-persistent-numeric"
        template = fixture100._session(fixture100.NUMERICAL_QUESTION, sid, "numerical")
        with ResearchSessionManager(
            checkpoint_path=root / "checkpoints.sqlite",
            operation_path=root / "operations.sqlite",
            dependencies_factory=lambda: fixture100.make_dependencies("numerical"),
        ) as manager:
            created = manager.create_session(
                fixture100.NUMERICAL_QUESTION,
                session_id=sid,
                configuration=template.configuration,
            )
            session = manager.execute(created.session_id)
            rows = manager.get_operation_history(sid)
            trace = project_research_session(session, operation_history=rows)
            return session, rows, trace


def _continuation_measurements():
    with TemporaryDirectory(prefix="aion-115-continuation-") as directory:
        root = Path(directory)
        checkpoints, operations = root / "c.sqlite", root / "o.sqlite"
        sid = "metric-115-continuation"
        with ResearchSessionManager(
            checkpoint_path=checkpoints,
            operation_path=operations,
            dependencies_factory=fixture101.make_dependencies,
        ) as manager:
            manager.create_session(
                fixture101.QUESTION,
                session_id=sid,
                configuration=fixture101.make_session(sid).configuration,
            )
            suspended = manager.execute(sid)
            first_rows = manager.get_operation_history(sid)
            first_resource = summarise_research_session(
                suspended, operation_history=first_rows
            )
            first_latency = summarise_session_latency(suspended, first_rows)
            first_trace = project_research_session(
                suspended, operation_history=first_rows
            )
            first_session_json = suspended.to_json()
        with ResearchSessionManager(
            checkpoint_path=checkpoints,
            operation_path=operations,
            dependencies_factory=fixture101.make_dependencies,
        ) as manager:
            restored = (
                manager.inspect_session(sid)
                if hasattr(manager, "inspect_session")
                else None
            )
            restored = restored or _load_session(manager, sid)
            restored_rows = manager.get_operation_history(sid)
            restored_resource = summarise_research_session(
                restored, operation_history=restored_rows
            )
            restored_latency = summarise_session_latency(restored, restored_rows)
            restored_trace = project_research_session(
                restored, operation_history=restored_rows
            )
            assert manager.inspect(sid).lifecycle == "awaiting_continuation"
            while manager.inspect(sid).lifecycle == "awaiting_continuation":
                completed = manager.resume(sid)
            final_rows = manager.get_operation_history(sid)
            final_resource = summarise_research_session(
                completed, operation_history=final_rows
            )
            final_latency = summarise_session_latency(completed, final_rows)
            final_trace = project_research_session(
                completed, operation_history=final_rows
            )
        assert first_trace.trace_id == restored_trace.trace_id == final_trace.trace_id
        assert first_session_json != completed.to_json()
        return (
            suspended,
            first_rows,
            first_resource,
            first_latency,
            first_trace,
            restored,
            restored_rows,
            restored_resource,
            restored_latency,
            completed,
            final_rows,
            final_resource,
            final_latency,
            final_trace,
        )


def _load_session(manager, session_id: str):
    from aion.sessions import ResearchSession

    snapshot = manager.checkpointer.get_tuple(
        {"configurable": {"thread_id": session_id}}
    )
    if snapshot is None:
        raise KeyError(session_id)
    serialized = snapshot.checkpoint.get("channel_values", {}).get("session_json")
    return ResearchSession.from_json(serialized)


def _recovery_measurements():
    with TemporaryDirectory(prefix="aion-115-recovery-") as directory:
        root = Path(directory)
        holder: dict = {}
        factory, fired = fixture107._dependency_factory(
            holder, fail_on="search_scholarly_literature"
        )
        sid = "metric-115-recovery"
        with ResearchSessionManager(
            checkpoint_path=root / "c.sqlite",
            operation_path=root / "o.sqlite",
            dependencies_factory=factory,
        ) as manager:
            holder["manager"] = manager
            created = manager.create_session(
                fixture107.QUESTION,
                session_id=sid,
                configuration=fixture107._configuration(sid),
            )
            interrupted = manager.execute(created.session_id)
            before_rows = manager.get_operation_history(sid)
            before_resource = summarise_research_session(
                interrupted, operation_history=before_rows
            )
            before_latency = summarise_session_latency(interrupted, before_rows)
            before_trace = project_research_session(
                interrupted, operation_history=before_rows
            )
            recovered = manager.recover(sid)
            while manager.inspect(sid).lifecycle == "awaiting_continuation":
                recovered = manager.resume(sid)
            after_rows = manager.get_operation_history(sid)
            after_resource = summarise_research_session(
                recovered, operation_history=after_rows
            )
            after_latency = summarise_session_latency(recovered, after_rows)
            after_trace = project_research_session(
                recovered, operation_history=after_rows
            )
        assert fired["value"]
        return (
            interrupted,
            before_rows,
            before_resource,
            before_latency,
            before_trace,
            recovered,
            after_rows,
            after_resource,
            after_latency,
            after_trace,
        )


def main() -> None:
    # A — matched numerical plan and persistent session.
    plan, executable_plan = _plan_numeric()
    plan_trace = project_plan_execution(plan, plan=executable_plan)
    plan_resources = summarise_plan_execution(plan)
    plan_latency = summarise_plan_latency(plan)
    numeric_session, numeric_rows, numeric_trace = _numerical_persistent()
    session_resources = summarise_research_session(
        numeric_session, operation_history=numeric_rows
    )
    session_latency = summarise_session_latency(numeric_session, numeric_rows)
    assert plan_latency.metric("action_duration_sum").completeness == "complete"
    assert (
        session_latency.metric("session_lifetime").scope
        == "session_lifetime_including_wait"
    )
    assert numeric_trace.session_id == numeric_session.session_id
    values = {
        item.step_id: item.numerical_value
        for item in plan.output_summaries
        if item.numerical_value is not None
    }
    assert values == {"mean": 80.0, "percentage_change": 15.0}
    assert numeric_session.numerical_results["mean"].value == 80.0
    assert numeric_session.numerical_results["percentage_change"].value == 15.0
    assert plan_resources.metric("numerical_operations").complete_total == 2
    assert any(
        "mean" in event.related_record_ids
        for event in plan_trace.events
        if event.name == "calculate_percentage_change"
    )
    print(
        "A matched numerical result: both paths produce mean 80 and relative change 15%; plan and persistent traces retained"
    )
    print(
        "  plan action dispatches:",
        plan_resources.metric("action_dispatches").complete_total,
        "plan model invocations:",
        plan_resources.metric("model_invocation_attempts").complete_total,
        "plan input-token status:",
        plan_resources.metric("input_tokens").completeness,
        "persistent logical operations:",
        session_resources.metric("logical_operations").complete_total,
        "persistent plan model invocations:",
        session_resources.metric("model_invocation_attempts").complete_total,
        "persistent plan input-token status:",
        session_resources.metric("input_tokens").completeness,
        "persistent physical attempts:",
        session_resources.metric("physical_operation_attempts").complete_total,
        "plan physical-attempt metric:",
        plan_resources.metric("physical_operation_attempts").completeness,
    )

    # B — same deterministic evidence objective through nonpersistent and persistent paths.
    run = fixture111._nonpersistent("evidence", "metric-115-run-evidence")
    run_trace = project_research_run(run)
    run_resources = summarise_research_run(run)
    run_latency = summarise_research_latency(run)
    evidence_session, evidence_rows, evidence_trace = fixture111._persistent_complete(
        "metric-115-session-evidence"
    )
    persistent_resources = summarise_research_session(
        evidence_session, operation_history=evidence_rows
    )
    persistent_latency = summarise_session_latency(evidence_session, evidence_rows)
    assert run_latency.metric("overall_execution").complete_total is not None
    assert persistent_latency.metric("session_lifetime").complete_total is not None
    for metric_name in ("registered_sources", "evidence_passages"):
        assert (
            run_resources.metric(metric_name).complete_total
            == persistent_resources.metric(metric_name).complete_total
        )
    print(
        "\nB matched evidence fixtures: sources/evidence agree; provider and invocation coverage remain architecture-specific"
    )
    print(
        "  run: sources",
        run_resources.metric("registered_sources").complete_total,
        "evidence",
        run_resources.metric("evidence_passages").complete_total,
        "provider requests",
        run_resources.metric("provider_requests").complete_total,
    )
    print(
        "  session: sources",
        persistent_resources.metric("registered_sources").complete_total,
        "evidence",
        persistent_resources.metric("evidence_passages").complete_total,
        "provider requests",
        persistent_resources.metric("provider_requests").complete_total,
    )

    # C — committed suspension, SQLite restoration, then continuation.
    (
        suspended,
        first_rows,
        first_resource,
        first_latency,
        first_trace,
        restored_session,
        restored_rows,
        restored_resource,
        restored_latency,
        completed,
        final_rows,
        final_resource,
        final_latency,
        final_trace,
    ) = _continuation_measurements()
    assert first_resource.metric("physical_operation_attempts").complete_total == len(
        first_rows
    )
    assert first_rows == restored_rows
    assert restored_resource.metric(
        "physical_operation_attempts"
    ).complete_total == len(restored_rows)
    assert (
        first_resource.metric("investigation_action_dispatches").complete_total
        == restored_resource.metric("investigation_action_dispatches").complete_total
    )
    assert restored_session.session_id == suspended.session_id
    assert final_resource.metric("physical_operation_attempts").complete_total == len(
        final_rows
    )
    assert len(final_rows) >= len(first_rows)
    initial_attempt_ids = {row["attempt_id"] for row in first_rows}
    final_attempt_ids = {row["attempt_id"] for row in final_rows}
    assert initial_attempt_ids <= final_attempt_ids
    assert len(final_attempt_ids) == len(final_rows)
    assert (
        final_resource.metric("investigation_action_dispatches").complete_total
        >= first_resource.metric("investigation_action_dispatches").complete_total
    )
    print(
        "\nC continuation: suspended/restored measurements agree; completed history grows only with resumed work"
    )
    print(
        "  attempts initial/restored/final:",
        len(first_rows),
        len(restored_rows),
        len(final_rows),
        "session lifetime scope:",
        final_latency.metric("session_lifetime").scope,
        "suspended/restored lifetime values:",
        first_latency.metric("session_lifetime").complete_total,
        restored_latency.metric("session_lifetime").complete_total,
    )

    # D — durable completion before graph commit and reuse after recovery.
    (
        interrupted,
        before_rows,
        before_resource,
        before_latency,
        before_trace,
        recovered,
        after_rows,
        after_resource,
        after_latency,
        after_trace,
    ) = _recovery_measurements()
    assert before_rows[0]["terminal_kind"] == "completed"
    assert (
        before_latency.metric("operation_attempt_duration_sum").complete_total
        is not None
    )
    assert (
        sum(row["attempt_id"] == before_rows[0]["attempt_id"] for row in after_rows)
        == 1
    )
    assert after_resource.metric("physical_operation_attempts").complete_total == len(
        after_rows
    )
    assert after_resource.metric("reused_completed_outcomes").complete_total >= 1

    def action_duration(row):
        stored = row.get("outcome")
        if stored is None:
            return None
        if hasattr(stored, "action_outcome"):
            stored = stored.model_dump(mode="json")
        return stored["action_outcome"]["resources"].get("elapsed_ms")

    original_duration = action_duration(before_rows[0])
    final_known_ms = sum(
        action_duration(row) for row in after_rows if action_duration(row) is not None
    )
    assert original_duration is not None
    assert (
        after_latency.metric("operation_attempt_duration_sum").known_subtotal
        == final_known_ms / 1000
    )
    assert original_duration == action_duration(
        next(
            row
            for row in after_rows
            if row["attempt_id"] == before_rows[0]["attempt_id"]
        )
    )
    print(
        "\nD recovery: original search attempt retained once; reuse did not add another attempt or recovery duration"
    )
    print(
        "  physical attempts before/after:",
        before_resource.metric("physical_operation_attempts").complete_total,
        after_resource.metric("physical_operation_attempts").complete_total,
        "original action duration:",
        original_duration / 1000,
        "s; final unique-attempt duration subtotal:",
        after_latency.metric("operation_attempt_duration_sum").known_subtotal,
        "s; recovery overhead unavailable",
    )

    # E — uncertain model and unresolved durable operation.
    timeout = fixture111._timeout_result()
    timeout_resources = summarise_research_run(timeout)
    timeout_latency = summarise_research_latency(timeout)
    unresolved_result = _load(
        "integrated_metric_fixture_112", "112_trace_continuation_and_recovery.py"
    ).scenario_e()
    unresolved_resource = summarise_research_session(
        unresolved_result["session"], operation_history=unresolved_result["rows"]
    )
    unresolved_latency = summarise_session_latency(
        unresolved_result["session"], unresolved_result["rows"]
    )
    assert (
        timeout_resources.metric("uncertain_model_invocation_outcomes").complete_total
        == 1
    )
    assert timeout_resources.metric("input_tokens").complete_total is None
    assert (
        timeout_latency.metric(
            "investigation_provider_reported_duration"
        ).known_subtotal
        is None
    )
    assert (
        unresolved_resource.metric("unresolved_operation_attempts").complete_total == 1
    )
    assert (
        unresolved_latency.metric("operation_attempt_duration_sum").complete_total
        is None
    )
    unresolved_trace = project_research_session(
        unresolved_result["session"], operation_history=unresolved_result["rows"]
    )
    assert any(
        event.status == "unresolved" and event.attempt_id
        for event in unresolved_trace.events
    )
    timeout_trace = project_research_run(timeout)
    assert any(event.execution_outcome_uncertain for event in timeout_trace.events)
    print(
        "\nE uncertain execution: model usage/provider duration incomplete; durable dispatched attempt unresolved with unknown duration"
    )

    # F — summary contracts and comparison compatibility controls.
    complete_a = ResourceMetric(
        name="input_tokens",
        unit="tokens",
        known_subtotal=100,
        complete_total=100,
        completeness="complete",
        basis="measured",
        source="matched scope",
    )
    complete_b = complete_a.model_copy(
        update={"known_subtotal": 120, "complete_total": 120}
    )
    partial = complete_a.model_copy(
        update={
            "known_subtotal": 90,
            "complete_total": None,
            "completeness": "incomplete",
        }
    )
    assert _metric_difference(complete_a, complete_b) == 20
    assert _metric_difference(complete_a, partial) is None
    assert (
        _metric_difference(
            complete_a, complete_a.model_copy(update={"basis": "supplied"})
        )
        is None
    )
    assert (
        _metric_difference(
            complete_a, complete_a.model_copy(update={"basis": "estimated"})
        )
        is None
    )
    actions_a = ResourceMetric(
        name="action_dispatches",
        known_subtotal=4,
        complete_total=4,
        completeness="complete",
        basis="measured",
        source="same definition",
    )
    actions_b = actions_a.model_copy(update={"known_subtotal": 5, "complete_total": 5})
    logical = actions_a.model_copy(update={"name": "logical_operations"})
    assert _metric_difference(actions_a, actions_b) == 1
    assert _metric_difference(actions_a, logical) is None
    elapsed_a = LatencyMetric(
        name="overall_execution",
        scope="end_to_end_elapsed",
        known_subtotal=2,
        complete_total=2,
        completeness="complete",
        basis="measured",
        source="same boundaries",
    )
    elapsed_b = elapsed_a.model_copy(update={"known_subtotal": 3, "complete_total": 3})
    lifetime = elapsed_a.model_copy(update={"scope": "session_lifetime_including_wait"})
    operation_sum = elapsed_a.model_copy(update={"scope": "operation_duration_sum"})
    caller_wait = elapsed_a.model_copy(update={"scope": "caller_wait"})
    provider = elapsed_a.model_copy(update={"scope": "provider_reported_execution"})
    assert _latency_difference(elapsed_a, elapsed_b) == 1
    assert all(
        _latency_difference(elapsed_a, metric) is None
        for metric in (lifetime, operation_sum, caller_wait, provider)
    )
    supplied = complete_a.model_copy(
        update={"basis": "supplied", "source": "caller prior consumption"}
    )
    estimate = complete_a.model_copy(
        update={"basis": "estimated", "source": "future estimate"}
    )
    missing = complete_a.model_copy(
        update={
            "known_subtotal": None,
            "complete_total": None,
            "completeness": "unavailable",
            "basis": "unknown",
        }
    )
    zero = complete_a.model_copy(update={"known_subtotal": 0, "complete_total": 0})
    assert supplied.basis != "measured" and estimate.basis != "measured"
    assert missing.complete_total is None and zero.complete_total == 0
    assert _metric_difference(missing, zero) is None
    print(
        "\nF controls: complete tokens delta=20; incomplete comparison refused; equivalent action counts compare; distinct definitions/scopes refuse comparison"
    )
    print(
        "  supplied and estimated values remain non-measured; unavailable remains distinct from confirmed zero"
    )

    # Cross-view consistency and no-interference snapshots.
    assert project_plan_execution(plan, plan=executable_plan) == plan_trace
    assert project_research_run(run) == run_trace
    assert (
        project_research_session(evidence_session, operation_history=evidence_rows)
        == evidence_trace
    )
    assert deserialize_trace(serialize_trace(plan_trace)) == plan_trace
    assert deserialize_trace(serialize_trace(run_trace)) == run_trace
    assert deserialize_trace(serialize_trace(evidence_trace)) == evidence_trace
    operation_event_attempts = {
        event.attempt_id
        for event in evidence_trace.events
        if event.source_record_type == "OperationAttempt" and event.attempt_id
    }
    assert (
        len(operation_event_attempts)
        == persistent_resources.metric("physical_operation_attempts").complete_total
    )
    before_session, before_rows = (
        evidence_session.model_dump(mode="json"),
        tuple(evidence_rows),
    )
    summarise_research_session(evidence_session, operation_history=evidence_rows)
    summarise_session_latency(evidence_session, evidence_rows)
    format_resource_summary(persistent_resources)
    format_latency_summary(persistent_latency)
    format_trace(evidence_trace)
    assert (
        evidence_session.model_dump(mode="json") == before_session
        and tuple(evidence_rows) == before_rows
    )
    assert (
        final_trace.trace_id == completed.session_id
        and after_trace.trace_id == recovered.session_id
    )
    assert (
        before_trace.trace_id == interrupted.session_id
        and first_trace.trace_id == suspended.session_id
    )
    print(
        "\nTrace/resource/latency projections are read-only and retain their distinct coverage."
    )


if __name__ == "__main__":
    main()
