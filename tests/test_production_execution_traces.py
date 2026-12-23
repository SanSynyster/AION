import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory

from aion.observability import (
    deserialize_trace,
    format_trace,
    project_plan_execution,
    project_research_run,
    project_research_session,
    serialize_trace,
)
from aion.research_run import run_research
from aion.session_manager import ResearchSessionManager

ROOT = Path(__file__).parents[1]


def _example_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixture100 = _example_module(
    "trace_fixture_100", "examples/100_persistent_research_graph.py"
)
fixture101 = _example_module(
    "trace_fixture_101", "examples/101_resumable_research_investigation.py"
)
example111 = _example_module(
    "trace_example_111", "examples/111_production_execution_traces.py"
)


def _run(kind: str, run_id: str):
    question = {
        "direct": fixture100.DIRECT_QUESTION,
        "evidence": fixture100.EVIDENCE_QUESTION,
    }[kind]
    config = fixture100._session(question, run_id, kind).configuration
    return run_research(question, config, fixture100.make_dependencies(kind))


def test_nonpersistent_direct_projection_is_stable_and_does_not_fabricate_retrieval():
    result = _run("direct", "trace-direct-test")
    first = project_research_run(result)
    second = project_research_run(result)

    assert first == second
    assert first.events[0].status == "succeeded"
    assert any(event.kind == "classification" for event in first.events)
    assert any(event.kind == "model_invocation" for event in first.events)
    assert not any(
        event.kind in {"retrieval", "document_reading"} for event in first.events
    )
    assert deserialize_trace(serialize_trace(first)) == first


def test_nonpersistent_evidence_projection_preserves_acquisition_and_evidence_refs():
    trace = project_research_run(_run("evidence", "trace-evidence-test"))

    names = [event.name for event in trace.events]
    assert "search_scholarly_literature" in names
    assert "inspect_source" in names
    assert "read_source_sections" in names
    evidence = next(
        event for event in trace.events if event.kind == "evidence_registration"
    )
    assert evidence.source_record_type == "EvidenceRecord"
    assert evidence.source_record_id.startswith("ev:")
    search = next(
        event for event in trace.events if event.name == "search_scholarly_literature"
    )
    assert "openalex:fixture-work-1" in search.related_record_ids
    assert any(event.kind == "synthesis" for event in trace.events)
    assert any(event.kind == "verification" for event in trace.events)
    assert "document coverage" not in " ".join(
        event.name or "" for event in trace.events
    )


def test_actual_nonpersistent_numerical_plan_preserves_dependency_without_parent_edge():
    import time

    from aion.iterative_investigation import InvestigationBudgets

    dependencies = fixture100.make_dependencies("numerical")
    runtime = dependencies.investigation_factory(
        question=fixture100.NUMERICAL_QUESTION,
        run_id="trace-numeric-test",
        model=dependencies.model,
        budgets=InvestigationBudgets(),
        overall_deadline=time.monotonic() + 30,
        model_execution_kind="simulated",
    )
    production_result = runtime.invoke()
    original_values = {
        item.step_id: item.numerical_value
        for item in production_result.execution.output_summaries
    }
    trace = project_plan_execution(production_result.execution, plan=runtime.plan)
    mean, percentage = trace.events[1:]

    assert original_values == {"mean": 80.0, "percentage_change": 15.0}
    assert percentage.related_record_ids == ("mean",)
    assert mean.parent_event_id == percentage.parent_event_id
    assert mean.event_id != percentage.event_id


def test_persistent_session_projection_uses_authoritative_state_and_operation_history():
    question = fixture100.EVIDENCE_QUESTION
    run_id = "trace-persistent-test"
    with TemporaryDirectory(prefix="aion-trace-test-") as directory:
        root = Path(directory)
        with ResearchSessionManager(
            checkpoint_path=root / "checkpoint.sqlite",
            operation_path=root / "operation.sqlite",
            dependencies_factory=lambda: fixture100.make_dependencies("evidence"),
        ) as manager:
            session = manager.create_session(
                question,
                session_id=run_id,
                configuration=fixture100._session(
                    question, run_id, "evidence"
                ).configuration,
            )
            session = manager.execute(session.session_id)
            operation_rows = manager.get_operation_history(session.session_id)
            supplied_rows = [*operation_rows, *operation_rows[:1]]
            before = len(manager.get_operation_history(session.session_id))
            trace = project_research_session(session, operation_history=supplied_rows)
            repeated = project_research_session(
                session, operation_history=supplied_rows
            )
            after = len(manager.get_operation_history(session.session_id))

    assert trace == repeated
    assert trace.session_id == run_id
    assert before > 0 and before == after
    attempts = [
        event
        for event in trace.events
        if event.source_record_type == "OperationAttempt"
    ]
    assert attempts
    assert all(event.attempt_id and event.logical_operation_id for event in attempts)
    assert len({event.attempt_id for event in attempts}) == len(attempts)
    assert any(event.kind == "synthesis" for event in trace.events)
    assert deserialize_trace(serialize_trace(trace)) == trace


def test_projection_formatter_discloses_unavailable_parent_and_has_no_payloads():
    result = _run("evidence", "trace-format-test")
    rendered = format_trace(project_research_run(result))

    assert "research_execution: research run" in rendered
    assert "retrieval: search_scholarly_literature" in rendered
    assert "input_tokens=unknown" in rendered
    assert result.original_question not in rendered


def test_incomplete_continuation_and_uncertain_timeout_remain_incomplete():
    from aion.research_session_graph import start_persistent_research_unit

    session, _graph = start_persistent_research_unit(
        fixture101.make_session("trace-continuation-test"),
        fixture101.make_dependencies(),
    )
    pending_trace = project_research_session(session)
    assert session.termination_reason == "awaiting_continuation"
    assert any(event.kind == "continuation" for event in pending_trace.events)
    assert not any(
        event.kind == "synthesis" and event.status == "succeeded"
        for event in pending_trace.events
    )

    timed_out = example111._timeout_result()
    timeout_trace = project_research_run(timed_out)
    uncertain = [
        event for event in timeout_trace.events if event.execution_outcome_uncertain
    ]
    assert len(uncertain) == 1
    assert uncertain[0].status == "unresolved"
    assert uncertain[0].server_execution_status == "unknown"
    assert all(item.value is None for item in uncertain[0].resources)
    assert any(event.name == "calculate_mean" for event in timeout_trace.events)
    assert not any(
        event.kind == "synthesis" and event.status == "succeeded"
        for event in timeout_trace.events
    )
