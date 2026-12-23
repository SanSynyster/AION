"""Project deterministic AION production executions into local trace views."""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from aion.iterative_investigation import InvestigationBudgets
from aion.observability import (
    format_trace,
    project_plan_execution,
    project_research_run,
    project_research_session,
)
from aion.research_run import ResearchDependencies, ResearchRunConfig, run_research
from aion.research_session_graph import start_persistent_research_unit
from aion.session_manager import ResearchSessionManager

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixtures = _load("aion_trace_fixture_100", "examples/100_persistent_research_graph.py")
continuation_fixture = _load(
    "aion_trace_fixture_101", "examples/101_resumable_research_investigation.py"
)
synthesis_fixture = _load(
    "aion_trace_fixture_64", "examples/64_synthesis_foundations.py"
)


def _nonpersistent(kind: str, run_id: str):
    question = (
        fixtures.DIRECT_QUESTION if kind == "direct" else fixtures.EVIDENCE_QUESTION
    )
    config = fixtures._session(question, run_id, kind).configuration
    return run_research(question, config, fixtures.make_dependencies(kind))


def _persistent_complete(run_id: str):
    question = fixtures.EVIDENCE_QUESTION
    with TemporaryDirectory(prefix="aion-111-persistent-") as directory:
        root = Path(directory)
        with ResearchSessionManager(
            checkpoint_path=root / "checkpoints.sqlite",
            operation_path=root / "operations.sqlite",
            dependencies_factory=lambda: fixtures.make_dependencies("evidence"),
        ) as manager:
            session = manager.create_session(
                question,
                session_id=run_id,
                configuration=fixtures._session(
                    question, run_id, "evidence"
                ).configuration,
            )
            session = manager.execute(session.session_id)
            rows = manager.get_operation_history(session.session_id)
            trace = project_research_session(session, operation_history=rows)
            assert manager.get_operation_history(session.session_id) == rows
            return session, rows, trace


def _pending_intervention(run_id: str):
    session, _graph = start_persistent_research_unit(
        continuation_fixture.make_session(run_id),
        continuation_fixture.make_dependencies(),
    )
    return session


def _timeout_result():
    state = synthesis_fixture.fixture(
        "trace-timeout",
        (("evidence", "Retained synthetic passage after a timeout.", None),),
    )
    state["resources"] = {
        "model_call_records": [
            {
                "purpose": "research_assessment",
                "status": "caller_wait_timeout",
                "deadline_outcome": "timeout",
                "server_execution_status": "unknown",
                "input_tokens": None,
                "output_tokens": None,
                "error_type": "TimeoutError",
            }
        ],
        "model_invocations": 1,
    }
    state["initial_execution"] = {
        "numerical_results": [
            {
                "result_id": "mean-committed",
                "operation": "calculate_mean",
                "value": 80.0,
                "status": "completed",
            }
        ]
    }

    class PreservedStateRuntime:
        def invoke(self):
            return state

        def close(self):
            return None

    dependencies = ResearchDependencies(
        model=object(),  # The uncertain upstream result prevents another invocation.
        investigation_factory=lambda **_: PreservedStateRuntime(),
        classify_route=lambda _: "research",
        model_execution_kind="simulated",
    )
    return run_research(
        state["original_question"],
        ResearchRunConfig(
            run_id="trace-timeout",
            response_path="research",
            verification_mode="none",
        ),
        dependencies,
    )


def main() -> None:
    # A — direct path: no retrieval is run or projected.
    direct = _nonpersistent("direct", "trace-111-direct")
    direct_trace = project_research_run(direct)
    assert direct_trace.events[0].status == "succeeded"
    assert direct_trace.events[0].domain_status == "not_started"
    assert not any(
        event.kind in {"retrieval", "document_reading"} for event in direct_trace.events
    )
    print("A nonpersistent direct research")
    print(format_trace(direct_trace))

    # B — existing ProductionResearchRuntime plan executor, with local calculations.
    numeric_question = fixtures.NUMERICAL_QUESTION
    deps = fixtures.make_dependencies("numerical")
    runtime = deps.investigation_factory(
        question=numeric_question,
        run_id="trace-111-numerical",
        model=deps.model,
        budgets=InvestigationBudgets(),
        overall_deadline=time.monotonic() + 30,
        model_execution_kind="simulated",
    )
    production_result = runtime.invoke()
    numeric_trace = project_plan_execution(
        production_result.execution, plan=runtime.plan
    )
    values = {
        item.step_id: item.numerical_value
        for item in production_result.execution.output_summaries
    }
    assert values == {"mean": 80.0, "percentage_change": 15.0}
    mean, change = numeric_trace.events[1:]
    assert mean.related_record_ids == ()
    assert change.related_record_ids == ("mean",)
    assert mean.parent_event_id == change.parent_event_id
    print("B nonpersistent numerical plan")
    print(format_trace(numeric_trace))

    # C — actual run_research path with injected deterministic providers/models.
    evidence = _nonpersistent("evidence", "trace-111-evidence")
    evidence_trace = project_research_run(evidence)
    assert any(
        event.name == "search_scholarly_literature" for event in evidence_trace.events
    )
    assert any(event.name == "inspect_source" for event in evidence_trace.events)
    assert any(event.name == "read_source_sections" for event in evidence_trace.events)
    assert any(event.kind == "evidence_registration" for event in evidence_trace.events)
    assert any(event.kind == "synthesis" for event in evidence_trace.events)
    assert any(event.kind == "verification" for event in evidence_trace.events)
    print("C nonpersistent evidence-backed research")
    print(format_trace(evidence_trace))

    # D — persistent completed workflow; projection only reads supplied state/rows.
    session, _operation_rows, persistent_trace = _persistent_complete(
        "trace-111-session"
    )
    assert persistent_trace.session_id == session.session_id
    assert any(
        event.source_record_type == "OperationAttempt"
        for event in persistent_trace.events
    )
    print("D completed persistent session")
    print(format_trace(persistent_trace))

    # E — graph pauses at the existing proposal approval boundary; no response is sent.
    pending = _pending_intervention("trace-111-pending")
    pending_trace = project_research_session(pending)
    assert pending.investigation_continuation is not None
    assert pending.termination_reason == "awaiting_continuation"
    assert any(event.status == "pending_continuation" for event in pending_trace.events)
    print("E incomplete persistent session")
    print(format_trace(pending_trace))

    # F — established synthetic timeout shape, run through run_research.
    timed_out = _timeout_result()
    timeout_trace = project_research_run(timed_out)
    uncertain = [
        event for event in timeout_trace.events if event.execution_outcome_uncertain
    ]
    assert uncertain and uncertain[0].status == "unresolved"
    assert uncertain[0].server_execution_status == "unknown"
    assert all(item.value is None for item in uncertain[0].resources)
    assert timed_out.synthesis_outcome.status == "skipped_uncertain_upstream_invocation"
    assert not any(
        event.kind == "synthesis" and event.status == "succeeded"
        for event in timeout_trace.events
    )
    print("F uncertain model execution")
    print(format_trace(timeout_trace))


if __name__ == "__main__":
    main()
