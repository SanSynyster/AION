"""Validate production trace projections across continuation and recovery.

All providers and models are deterministic in-repository fixtures. No external
inference or retrieval is performed.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory

from aion.observability import (
    deserialize_trace,
    format_trace,
    project_research_session,
    serialize_trace,
)
from aion.session_manager import ResearchSessionManager
from aion.sessions import InteractionPolicy

ROOT = Path(__file__).resolve().parents[1]


def _fixture(name: str):
    path = ROOT / "examples" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"trace110d_{name}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load deterministic fixture {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixture100 = _fixture("100_persistent_research_graph")
fixture101 = _fixture("101_resumable_research_investigation")
fixture102 = _fixture("102_human_in_the_loop_research")
fixture107 = _fixture("107_integrated_operation_recovery_evaluation")


def _manager(checkpoints: Path, operations: Path, factory):
    return ResearchSessionManager(
        checkpoint_path=checkpoints,
        operation_path=operations,
        dependencies_factory=factory,
    )


def _event_ids(trace):
    return {event.event_id for event in trace.events}


def _load_session(manager, session_id: str):
    item = manager.checkpointer.get_tuple({"configurable": {"thread_id": session_id}})
    if item is None:
        raise KeyError(session_id)
    value = item.checkpoint.get("channel_values", {}).get("session_json")
    if not isinstance(value, str):
        raise TypeError("checkpoint has no serialized ResearchSession")
    from aion.sessions import ResearchSession

    return ResearchSession.from_json(value)


def scenario_a() -> dict:
    """Repeatedly inspect an unchanged, completed evidence session."""
    with TemporaryDirectory(prefix="aion-110d-a-") as directory:
        root = Path(directory)
        sid = "110d-repeat"
        with _manager(
            root / "c.sqlite",
            root / "o.sqlite",
            lambda: fixture100.make_dependencies("evidence"),
        ) as manager:
            created = manager.create_session(
                fixture100.EVIDENCE_QUESTION,
                session_id=sid,
                configuration=fixture100._session(
                    fixture100.EVIDENCE_QUESTION, sid, "evidence"
                ).configuration,
            )
            completed = manager.execute(created.session_id)
            history_before = manager.get_operation_history(sid)
            first = project_research_session(
                completed, operation_history=history_before
            )
            second = project_research_session(
                completed, operation_history=history_before
            )
            assert first == second
            assert deserialize_trace(serialize_trace(first)) == first
            assert history_before == manager.get_operation_history(sid)
            return {
                "session": completed,
                "trace": first,
                "operation_history": history_before,
            }


def scenario_b() -> dict:
    """Restore a checkpoint using a fresh manager and continue it."""
    with TemporaryDirectory(prefix="aion-110d-b-") as directory:
        root = Path(directory)
        checkpoint, operations = root / "c.sqlite", root / "o.sqlite"
        sid = "110d-continuation"
        configuration = fixture101.make_session(sid).configuration
        with _manager(checkpoint, operations, fixture101.make_dependencies) as manager:
            manager.create_session(
                fixture101.QUESTION, session_id=sid, configuration=configuration
            )
            suspended = manager.execute(sid)
            initial_rows = manager.get_operation_history(sid)
            first = project_research_session(suspended, operation_history=initial_rows)
            assert suspended.termination_reason == "awaiting_continuation"
        with _manager(checkpoint, operations, fixture101.make_dependencies) as manager:
            restored = _load_session(manager, sid)
            before = project_research_session(
                restored, operation_history=manager.get_operation_history(sid)
            )
            assert before.trace_id == first.trace_id
            assert _event_ids(first) <= _event_ids(before)
            states = [suspended, restored]
            while manager.inspect(sid).lifecycle == "awaiting_continuation":
                states.append(manager.resume(sid))
            completed = states[-1]
            final_rows = manager.get_operation_history(sid)
            final = project_research_session(completed, operation_history=final_rows)
            final_ids = _event_ids(final)
            stable_prior_ids = {
                event.event_id
                for event in before.events
                if event.kind != "continuation"
            }
            assert stable_prior_ids <= final_ids
            assert len({row["attempt_id"] for row in final_rows}) == len(final_rows)
            assert deserialize_trace(serialize_trace(final)) == final
            return {
                "session": completed,
                "initial": first,
                "restored": before,
                "trace": final,
                "rows": final_rows,
            }


def scenario_c() -> dict:
    """Project a pending accuracy clarification and its completed response."""
    with TemporaryDirectory(prefix="aion-110d-c-") as directory:
        root = Path(directory)
        sid = "110d-clarification"
        template = fixture102.make_session(sid)
        with _manager(
            root / "c.sqlite", root / "o.sqlite", fixture102.accuracy_dependencies
        ) as manager:
            manager.create_session(
                template.original_question,
                session_id=sid,
                configuration=template.configuration,
                interaction_policy=InteractionPolicy(profile="autonomous"),
                initial_progress=template.progress,
            )
            pending = manager.execute(sid)
            before = project_research_session(
                pending, operation_history=manager.get_operation_history(sid)
            )
            assert pending.pending_intervention is not None
            assert not any(
                event.kind == "numerical_execution" and event.status == "succeeded"
                for event in before.events
            )
            request = pending.pending_intervention
            completed = manager.respond(
                sid,
                request.request_id,
                {
                    "decision": "provide",
                    "request_id": request.request_id,
                    "values": {"total_predictions": 100},
                },
            )
            after = project_research_session(
                completed, operation_history=manager.get_operation_history(sid)
            )
            assert completed.pending_intervention is None
            assert completed.numerical_results["accuracy"].value == 80.0
            assert (
                completed.progress["clarification_provenance"]["total_predictions"]
                == "user_clarification"
            )
            assert any(
                event.source_record_id == request.request_id for event in before.events
            )
            assert any(
                event.kind == "human_intervention"
                and event.source_record_id == request.request_id
                for event in after.events
            )
            assert any(
                event.kind == "numerical_execution" and event.status == "succeeded"
                for event in after.events
            )
            return {"pending": before, "trace": after, "session": completed}


def scenario_d() -> dict:
    """Observe one durable completion before graph commit, then recover it."""
    with TemporaryDirectory(prefix="aion-110d-d-") as directory:
        root = Path(directory)
        holder: dict = {}
        factory, fired = fixture107._dependency_factory(
            holder, fail_on="search_scholarly_literature"
        )
        sid = "110d-recovery"
        with _manager(root / "c.sqlite", root / "o.sqlite", factory) as manager:
            holder["manager"] = manager
            created = manager.create_session(
                fixture107.QUESTION,
                session_id=sid,
                configuration=fixture107._configuration(sid),
            )
            interrupted = manager.execute(created.session_id)
            before_rows = manager.get_operation_history(sid)
            before = project_research_session(
                interrupted, operation_history=before_rows
            )
            attempt = before_rows[0]
            assert fired["value"] and interrupted.progress.get(
                "operation_recovery_pending"
            )
            assert attempt["terminal_kind"] == "completed"
            assert any(
                event.attempt_id == attempt["attempt_id"]
                and event.status == "succeeded"
                for event in before.events
            )
            recovered = manager.recover(sid)
            while manager.inspect(sid).lifecycle == "awaiting_continuation":
                recovered = manager.resume(sid)
            after_rows = manager.get_operation_history(sid)
            after = project_research_session(recovered, operation_history=after_rows)
            assert (
                sum(row["attempt_id"] == attempt["attempt_id"] for row in after_rows)
                == 1
            )
            assert len({row["attempt_id"] for row in after_rows}) == len(after_rows)
            attempt_events = [
                event
                for event in after.events
                if event.source_record_type == "OperationAttempt"
                and event.attempt_id == attempt["attempt_id"]
            ]
            reuse_events = [
                event
                for event in after.events
                if event.attempt_id == attempt["attempt_id"]
                and event.status == "reused"
            ]
            assert len(attempt_events) == 1 and reuse_events
            assert deserialize_trace(serialize_trace(after)) == after
            return {
                "before": before,
                "trace": after,
                "session": recovered,
                "rows": after_rows,
            }


def scenario_e() -> dict:
    """Expose an unresolved dispatched operation without retrying it."""
    with TemporaryDirectory(prefix="aion-110d-e-") as directory:
        root = Path(directory)
        sid = "110d-unresolved"
        with _manager(
            root / "c.sqlite", root / "o.sqlite", fixture101.make_dependencies
        ) as manager:
            manager.create_session(
                fixture101.QUESTION,
                session_id=sid,
                configuration=fixture101.make_session(sid).configuration,
            )
            _logical_id, attempt_id = manager.operation_store.create_attempt(
                session_id=sid,
                plan_id=f"{sid}:g1",
                step_id="g1",
                operation_type="search_scholarly_literature",
                planned_inputs={"query": "synthetic fixture method"},
                resolved_inputs={"query": "synthetic fixture method"},
                dependency_references=[],
            )
            manager.operation_store.mark_dispatched(attempt_id)
            blocked = manager.execute(sid)
            rows_before = manager.get_operation_history(sid)
            trace = project_research_session(blocked, operation_history=rows_before)
            rows_after = manager.get_operation_history(sid)
            unresolved = next(
                event for event in trace.events if event.attempt_id == attempt_id
            )
            assert (
                unresolved.status == "unresolved"
                and unresolved.execution_outcome_uncertain
            )
            assert rows_before == rows_after and rows_before[0]["terminal_kind"] is None
            assert not unresolved.resources or all(
                item.value is None for item in unresolved.resources
            )
            return {"session": blocked, "trace": trace, "rows": rows_before}


def scenario_f() -> dict:
    """Keep identical independent sessions and their operation rows isolated."""
    with TemporaryDirectory(prefix="aion-110d-f-") as directory:
        root = Path(directory)
        traces = {}
        with _manager(
            root / "c.sqlite",
            root / "o.sqlite",
            lambda: fixture100.make_dependencies("evidence"),
        ) as manager:
            for sid in ("110d-isolation-a", "110d-isolation-b"):
                template = fixture100._session(
                    fixture100.EVIDENCE_QUESTION, sid, "evidence"
                )
                created = manager.create_session(
                    fixture100.EVIDENCE_QUESTION,
                    session_id=sid,
                    configuration=template.configuration,
                )
                completed = manager.execute(created.session_id)
                rows = manager.get_operation_history(sid)
                traces[sid] = project_research_session(
                    completed, operation_history=rows
                )
                assert all(
                    event.session_id in {None, sid} for event in traces[sid].events
                )
            assert (
                traces["110d-isolation-a"].trace_id
                != traces["110d-isolation-b"].trace_id
            )
            assert not (
                _event_ids(traces["110d-isolation-a"])
                & _event_ids(traces["110d-isolation-b"])
            )
            foreign = manager.get_operation_history("110d-isolation-a")
            if foreign:
                foreign = [{**foreign[0], "session_id": "110d-isolation-b"}]
                try:
                    session_a = _load_session(manager, "110d-isolation-a")
                    project_research_session(session_a, operation_history=foreign)
                except ValueError:
                    pass
                else:
                    raise AssertionError("cross-session operation history was accepted")
            return traces


def evaluate_trace(trace, session) -> bool:
    """Check a trace against the existing accuracy result contract."""
    observed = any(
        event.kind == "numerical_execution"
        and event.status == "succeeded"
        and event.name == "calculate_accuracy"
        for event in trace.events
    )
    result = session.numerical_results.get("accuracy")
    return observed and result is not None and result.value == 80.0


def main() -> None:
    a = scenario_a()
    b = scenario_b()
    c = scenario_c()
    d = scenario_d()
    e = scenario_e()
    f = scenario_f()
    evaluation = evaluate_trace(c["trace"], c["session"])
    assert evaluation
    print("A repeated inspection: stable identity/content; JSON round-trip passed")
    print("B continuation: restored stable trace; committed execution advanced")
    print("C intervention: pending request then 80% accuracy calculation")
    print("D recovery: one original physical search attempt reused after recovery")
    print("E unresolved operation: uncertain dispatched attempt remains unresolved")
    print("F session isolation: distinct traces; cross-session rows rejected")
    print(
        f"evaluation adapter: trace agrees with authoritative numerical result={evaluation}"
    )
    for label, trace in (
        ("suspended", b["initial"]),
        ("continued", b["trace"]),
        ("recovered", d["trace"]),
        ("unresolved", e["trace"]),
    ):
        print(f"\n[{label}]\n{format_trace(trace)}")
    assert a["trace"].session_id == a["session"].session_id
    assert f["110d-isolation-a"].session_id != f["110d-isolation-b"].session_id


if __name__ == "__main__":
    main()
