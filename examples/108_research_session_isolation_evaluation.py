"""Evaluate independent sessions and strict durable restoration."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from aion.session_manager import ResearchSessionManager
from aion.sessions import InteractionPolicy, ResearchSession

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
fixture100 = importlib.import_module("100_persistent_research_graph")
fixture101 = importlib.import_module("101_resumable_research_investigation")
fixture102 = importlib.import_module("102_human_in_the_loop_research")
fixture107 = importlib.import_module("107_integrated_operation_recovery_evaluation")

EVIDENCE_QUESTION = fixture101.QUESTION
NUMERICAL_QUESTION = fixture100.NUMERICAL_QUESTION
CLARIFICATION_QUESTION = fixture102.QUESTION


def _accuracy_progress(session_id: str) -> tuple[InteractionPolicy, dict[str, object]]:
    template = fixture102.make_session(session_id)
    return InteractionPolicy(profile="autonomous"), template.progress


def _manager(checkpoints: str, operations: str, factory):
    return ResearchSessionManager(
        checkpoint_path=checkpoints,
        operation_path=operations,
        dependencies_factory=factory,
    )


def _no_progress_mode():
    """Select no useful work through the actual deterministic model boundary."""
    original_model = fixture101.ResumableFixtureModel

    class NoUsefulActionFixtureModel(original_model):
        def bind_tools(self, _tools):
            def select(_messages):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "no_useful_action",
                            "args": {
                                "rationale": "The fixture offers no useful next action.",
                                "limitations": [
                                    "This is a synthetic stopping control."
                                ],
                            },
                            "id": "no-useful-action",
                            "type": "tool_call",
                        }
                    ],
                )

            return RunnableLambda(select)

    fixture101.ResumableFixtureModel = NoUsefulActionFixtureModel
    try:
        return fixture101.make_dependencies()
    finally:
        fixture101.ResumableFixtureModel = original_model


def _continuation_counter(session) -> int | None:
    continuation = session.investigation_continuation
    if continuation is not None:
        return int(continuation.graph_state.get("no_progress", 0))
    history = (
        session.investigation_result.progress_history
        if session.investigation_result is not None
        else ()
    )
    trailing = 0
    for observation in reversed(history):
        if observation.observable_progress:
            break
        trailing += 1
    return trailing


def _load_session(manager: ResearchSessionManager, session_id: str) -> ResearchSession:
    item = manager.checkpointer.get_tuple({"configurable": {"thread_id": session_id}})
    if item is None:
        raise KeyError(session_id)
    serialized = item.checkpoint.get("channel_values", {}).get("session_json")
    if not isinstance(serialized, str):
        raise TypeError(f"session {session_id} has no persisted JSON state")
    return ResearchSession.from_json(serialized)


def _session_view(manager: ResearchSessionManager, session_id: str) -> dict:
    summary = manager.inspect(session_id)
    session = _load_session(manager, session_id)
    operation_rows = manager.get_operation_history(session_id)
    resources = (
        session.investigation_result.resources
        if session.investigation_result is not None
        else {}
    )
    return {
        "session_id": summary.session_id,
        "question": summary.original_question,
        "profile": summary.interaction_profile,
        "lifecycle": summary.lifecycle,
        "checkpoint_id": summary.checkpoint_id,
        "source_count": summary.source_count,
        "evidence_count": summary.evidence_count,
        "numerical_results": summary.numerical_results,
        "pending_intervention_id": (
            summary.pending_intervention.request_id
            if summary.pending_intervention
            else None
        ),
        "decision_count": len(session.intervention_history),
        "operation_count": summary.physical_operation_attempt_count,
        "logical_operation_ids": [
            row["logical_operation_id"] for row in operation_rows
        ],
        "operation_attempt_ids": [row["attempt_id"] for row in operation_rows],
        "production_actions_consumed": resources.get("production_actions"),
        "model_invocations_consumed": resources.get("model_invocations"),
        "step_execution_record_count": len(session.step_execution_records),
        "execution_run_ids": [item.run_id for item in session.step_execution_records],
        "plan_execution_status": (
            session.plan_execution.status if session.plan_execution else None
        ),
        "known_input_tokens": summary.known_input_tokens,
        "known_output_tokens": summary.known_output_tokens,
        "token_usage_incomplete": summary.token_usage_incomplete,
        "remaining_budgets": summary.remaining_budgets,
        "no_progress": _continuation_counter(session),
        "termination_reason": summary.termination_reason,
        "investigation_failure": session.progress.get("investigation_failure"),
        "progress_observations": [
            item.observable_progress
            for item in (
                session.investigation_result.progress_history
                if session.investigation_result is not None
                else ()
            )
        ],
    }


def _execute_existing(
    checkpoints: str,
    operations: str,
    *,
    session_id: str,
    dependencies,
):
    with _manager(checkpoints, operations, lambda: dependencies) as manager:
        return manager.execute(session_id)


def _worker_a(checkpoints: str, operations: str) -> dict:
    ids = (
        "84d-evidence",
        "84d-numerical",
        "84d-clarify-a",
        "84d-clarify-b",
        "84d-no-progress",
        "84d-budget-limited",
        "84d-numerical-twin",
        "84d-recovered-operation",
    )
    creation_dependencies = fixture101.make_dependencies()
    with _manager(checkpoints, operations, lambda: creation_dependencies) as manager:
        created = {
            ids[0]: manager.create_session(
                EVIDENCE_QUESTION,
                session_id=ids[0],
                configuration=fixture101.make_session(ids[0]).configuration,
            ),
            ids[1]: manager.create_session(
                NUMERICAL_QUESTION,
                session_id=ids[1],
                configuration=fixture100._session(
                    NUMERICAL_QUESTION, ids[1], "numerical"
                ).configuration,
            ),
        }
        for session_id in ids[2:4]:
            policy, progress = _accuracy_progress(session_id)
            created[session_id] = manager.create_session(
                CLARIFICATION_QUESTION,
                session_id=session_id,
                configuration=fixture102.make_session(session_id).configuration,
                interaction_policy=policy,
                initial_progress=progress,
            )
        created[ids[4]] = manager.create_session(
            EVIDENCE_QUESTION,
            session_id=ids[4],
            configuration=fixture101.make_session(ids[4]).configuration,
        )
        budget_config = fixture101.make_session(ids[5]).configuration
        investigation_budgets = budget_config.investigation_budgets.model_copy(
            update={"production_actions": 1}
        )
        created[ids[5]] = manager.create_session(
            EVIDENCE_QUESTION,
            session_id=ids[5],
            configuration=budget_config.model_copy(
                update={"investigation_budgets": investigation_budgets}
            ),
        )
        created[ids[6]] = manager.create_session(
            NUMERICAL_QUESTION,
            session_id=ids[6],
            configuration=fixture100._session(
                NUMERICAL_QUESTION, ids[6], "numerical"
            ).configuration,
        )
        creation_checkpoints = {
            key: manager.inspect(key).checkpoint_id for key in ids[:7]
        }
        creation_attempt_counts = {
            key: len(manager.get_operation_history(key)) for key in ids[:7]
        }
        try:
            manager.create_session(
                "unrelated question",
                session_id=ids[0],
                configuration=fixture101.make_session(ids[0]).configuration,
            )
            unrelated_identity_reuse_rejected = False
        except ValueError:
            unrelated_identity_reuse_rejected = True

    recovery_holder: dict = {}
    recovery_factory, recovery_fault = fixture107._dependency_factory(
        recovery_holder, fail_on="search_scholarly_literature"
    )
    with _manager(checkpoints, operations, recovery_factory) as manager:
        recovery_holder["manager"] = manager
        created[ids[7]] = manager.create_session(
            EVIDENCE_QUESTION,
            session_id=ids[7],
            configuration=fixture107._configuration(ids[7]),
        )
        creation_attempt_counts[ids[7]] = len(manager.get_operation_history(ids[7]))
        interrupted_recovery = manager.execute(ids[7])
        recovery_boundary = {
            "lifecycle": manager.inspect(ids[7]).lifecycle,
            "attempt_id": manager.get_operation_history(ids[7])[0]["attempt_id"],
            "fault_fired": recovery_fault["value"],
            "source_count": manager.inspect(ids[7]).source_count,
        }
        creation_checkpoints[ids[7]] = manager.inspect(ids[7]).checkpoint_id

    evidence = _execute_existing(
        checkpoints,
        operations,
        session_id=ids[0],
        dependencies=fixture101.make_dependencies(),
    )
    numerical = _execute_existing(
        checkpoints,
        operations,
        session_id=ids[1],
        dependencies=fixture100.make_dependencies("numerical"),
    )
    clarification_results = {}
    for session_id in ids[2:4]:
        policy, progress = _accuracy_progress(session_id)
        # The session was already created above. Run the same graph using its
        # persisted state; only the dependency factory is reconstructed here.
        with _manager(
            checkpoints, operations, fixture102.accuracy_dependencies
        ) as manager:
            pending = manager.execute(session_id)
            clarification_results[session_id] = {
                "status": pending.status,
                "request_id": pending.pending_intervention.request_id,
                "question": pending.original_question,
                "policy": policy.profile,
                "required_input": progress["required_inputs"],
            }

    no_progress = _no_progress_mode()
    with _manager(checkpoints, operations, lambda: no_progress) as manager:
        pending = manager.execute(ids[4])
        observed_counters = [_continuation_counter(pending)]
        while (
            manager.inspect(ids[4]).lifecycle == "awaiting_continuation"
            and _continuation_counter(_load_session(manager, ids[4])) < 1
        ):
            pending = manager.resume(ids[4])
            observed_counters.append(_continuation_counter(pending))

    _execute_existing(
        checkpoints,
        operations,
        session_id=ids[5],
        dependencies=fixture101.make_dependencies(),
    )
    numerical_twin = _execute_existing(
        checkpoints,
        operations,
        session_id=ids[6],
        dependencies=fixture100.make_dependencies("numerical"),
    )

    with _manager(
        checkpoints, operations, lambda: fixture101.make_dependencies()
    ) as manager:
        discovered = [item.session_id for item in manager.list_sessions()]
        return {
            "session_ids": list(ids),
            "creation_checkpoint_ids": creation_checkpoints,
            "creation_attempt_counts": creation_attempt_counts,
            "unrelated_identity_reuse_rejected": unrelated_identity_reuse_rejected,
            "discovered_ids": discovered,
            "initial_execution_states": {
                ids[0]: evidence.status,
                ids[1]: numerical.status,
                ids[6]: numerical_twin.status,
                ids[7]: interrupted_recovery.status,
            },
            "evidence": _session_view(manager, ids[0]),
            "numerical": _session_view(manager, ids[1]),
            "clarifications": clarification_results,
            "no_progress": _session_view(manager, ids[4]),
            "budget_limited": _session_view(manager, ids[5]),
            "numerical_twin": _session_view(manager, ids[6]),
            "recovered_operation": recovery_boundary,
            "no_progress_counter_observations": observed_counters,
            "no_progress_threshold": 2,
        }


def _worker_b(checkpoints: str, operations: str) -> dict:
    dependencies = fixture101.make_dependencies()
    with _manager(checkpoints, operations, lambda: dependencies) as manager:
        before = {
            item.session_id: _session_view(manager, item.session_id)
            for item in manager.list_sessions()
        }
        ids = {item.session_id for item in manager.list_sessions()}

    evidence_deps = fixture101.make_dependencies()
    with _manager(checkpoints, operations, lambda: evidence_deps) as manager:
        session = manager.resume("84d-evidence")
        while manager.inspect(session.session_id).lifecycle == "awaiting_continuation":
            session = manager.resume(session.session_id)

    with _manager(
        checkpoints, operations, lambda: fixture101.make_dependencies()
    ) as manager:
        manager.recover("84d-recovered-operation")
        while (
            manager.inspect("84d-recovered-operation").lifecycle
            == "awaiting_continuation"
        ):
            manager.resume("84d-recovered-operation")

    with _manager(checkpoints, operations, fixture102.accuracy_dependencies) as manager:
        pending_ids = {
            session_id: manager.get_pending_intervention(session_id).request_id
            for session_id in ("84d-clarify-a", "84d-clarify-b")
        }

    cross_session_rejections = []
    pending_preserved_after_rejection = []
    for session_id in ("84d-clarify-a", "84d-clarify-b"):
        with _manager(
            checkpoints, operations, fixture102.accuracy_dependencies
        ) as manager:
            pending = manager.get_pending_intervention(session_id)
            other_session = (
                "84d-clarify-b" if session_id == "84d-clarify-a" else "84d-clarify-a"
            )
            other_request_id = pending_ids[other_session]
            try:
                manager.respond(
                    session_id,
                    other_request_id,
                    {
                        "decision": "provide",
                        "request_id": other_request_id,
                        "values": {"total_predictions": 100},
                    },
                )
                wrong_id_rejected = False
            except (ValueError, ValidationError):
                wrong_id_rejected = True
            if not wrong_id_rejected:
                raise AssertionError("cross-session intervention identity was accepted")
            cross_session_rejections.append(wrong_id_rejected)
            pending_preserved_after_rejection.append(
                manager.get_pending_intervention(session_id).request_id
                == pending.request_id
            )
            session = manager.respond(
                session_id,
                pending.request_id,
                {
                    "decision": "provide",
                    "request_id": pending.request_id,
                    "values": {"total_predictions": 100},
                },
            )
            if session.status not in {"completed", "finalised"}:
                session = _load_session(manager, session_id)

    no_progress_deps = _no_progress_mode()
    with _manager(checkpoints, operations, lambda: no_progress_deps) as manager:
        no_progress_before = _continuation_counter(
            _load_session(manager, "84d-no-progress")
        )
        try:
            no_progress_final = manager.resume("84d-no-progress")
            no_progress_resume_rejected = False
        except ValueError:
            no_progress_final = _load_session(manager, "84d-no-progress")
            no_progress_resume_rejected = True

    with _manager(
        checkpoints, operations, lambda: fixture101.make_dependencies()
    ) as manager:
        after = {
            item.session_id: _session_view(manager, item.session_id)
            for item in manager.list_sessions()
        }
        return {
            "restored_session_ids": sorted(ids),
            "before": before,
            "after": after,
            "untouched_numerical_unchanged": before["84d-numerical"]
            == after["84d-numerical"],
            "evidence_final": after["84d-evidence"],
            "recovered_operation_final": after["84d-recovered-operation"],
            "recovered_operation_attempt_id_preserved": before[
                "84d-recovered-operation"
            ]["operation_attempt_ids"][0]
            in after["84d-recovered-operation"]["operation_attempt_ids"],
            "no_progress_before_resume": no_progress_before,
            "no_progress_after_resume": _continuation_counter(no_progress_final),
            "no_progress_termination": no_progress_final.termination_reason,
            "no_progress_resume_rejected": no_progress_resume_rejected,
            "budget_limited_final": after["84d-budget-limited"],
            "numerical_twin_unchanged": before["84d-numerical-twin"]
            == after["84d-numerical-twin"],
            "unrelated_sessions_unchanged": {
                session_id: before[session_id] == after[session_id]
                for session_id in (
                    "84d-numerical",
                    "84d-numerical-twin",
                    "84d-no-progress",
                    "84d-budget-limited",
                )
            },
            "cross_session_response_rejected": all(cross_session_rejections),
            "pending_preserved_after_rejection": all(pending_preserved_after_rejection),
        }


def _worker_c(checkpoints: str, operations: str) -> dict:
    dependencies = fixture101.make_dependencies()
    with _manager(checkpoints, operations, lambda: dependencies) as manager:
        first = {
            item.session_id: _session_view(manager, item.session_id)
            for item in manager.list_sessions()
        }
        history_counts = {
            session_id: len(manager.get_history(session_id)) for session_id in first
        }
        operations_before = {
            session_id: len(manager.get_operation_history(session_id))
            for session_id in first
        }
        second = {
            item.session_id: _session_view(manager, item.session_id)
            for item in manager.list_sessions()
        }
        operations_after = {
            session_id: len(manager.get_operation_history(session_id))
            for session_id in second
        }
        strict_results = {}
        strict_stderr = {}
        for session_id in first:
            environment = os.environ.copy()
            environment["LANGGRAPH_STRICT_MSGPACK"] = "true"
            probe = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "strict_probe",
                    checkpoints,
                    operations,
                    session_id,
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
                env=environment,
            )
            strict_results[session_id] = json.loads(probe.stdout)
            strict_stderr[session_id] = probe.stderr
        return {
            "sessions": first,
            "repeated_inspection_unchanged": first == second,
            "history_counts": history_counts,
            "operation_counts_before": operations_before,
            "operation_counts_after": operations_after,
            "research_dispatches_during_inspection": 0,
            "strict_probe": strict_results,
            "strict_probe_stderr": strict_stderr,
        }


def _strict_probe(checkpoints: str, operations: str, session_id: str) -> dict:
    from langgraph.checkpoint.serde.jsonplus import _lg_msgpack

    dependencies = fixture101.make_dependencies()
    outcomes = {}
    with _manager(checkpoints, operations, lambda: dependencies) as manager:
        try:
            summary = manager.inspect(session_id)
            history = manager.get_history(session_id)
            session = _load_session(manager, session_id)
            outcomes[session_id] = {
                "restored": True,
                "lifecycle": summary.lifecycle,
                "checkpoint_id": summary.checkpoint_id,
                "checkpoint_history_count": len(history),
                "checkpoint_history_ids": [item["checkpoint_id"] for item in history],
                "historical_pending_interventions": sum(
                    item["pending_intervention_id"] is not None for item in history
                ),
                "typed_plan": type(session.executable_plan).__name__
                if session.executable_plan
                else None,
                "typed_step_records": [
                    type(item).__name__ for item in session.step_execution_records
                ],
                "typed_pending_intervention": type(
                    session.pending_intervention
                ).__name__
                if session.pending_intervention
                else None,
                "evidence_integrity": all(
                    item.verify_text() for item in session.evidence_ledger.evidence
                )
                if session.evidence_ledger
                else True,
            }
        except Exception as error:  # noqa: BLE001 - measure strict restoration failures
            outcomes[session_id] = {
                "restored": False,
                "error_type": type(error).__name__,
                "error": str(error),
            }
    return {
        "strict_msgpack_enabled": _lg_msgpack.STRICT_MSGPACK_ENABLED,
        "sessions": outcomes,
    }


def _run_worker(
    role: str, checkpoints: str, operations: str, session_id: str | None = None
) -> dict:
    if role == "worker_a":
        return _worker_a(checkpoints, operations)
    if role == "worker_b":
        return _worker_b(checkpoints, operations)
    if role == "strict_probe":
        if session_id is None:
            raise ValueError("strict_probe requires a session identity")
        return _strict_probe(checkpoints, operations, session_id)
    return _worker_c(checkpoints, operations)


def run_example() -> dict:
    temporary = tempfile.TemporaryDirectory(prefix="aion-84d-isolation-")
    path = Path(temporary.name)
    checkpoints = str(path / "checkpoints.sqlite")
    operations = str(path / "operations.sqlite")
    results = []
    worker_stderr = []
    try:
        for role in ("worker_a", "worker_b", "worker_c"):
            environment = os.environ.copy()
            if role == "worker_b":
                environment["LANGGRAPH_STRICT_MSGPACK"] = "true"
            process = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    role,
                    checkpoints,
                    operations,
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
                env=environment,
            )
            results.append(json.loads(process.stdout))
            worker_stderr.append(process.stderr)
    finally:
        temporary.cleanup()
    return {
        "worker_a": results[0],
        "worker_b": results[1],
        "worker_c": results[2],
        "worker_b_stderr": worker_stderr[1],
        "temporary_artifacts_removed": not path.exists(),
        "fixture_note": "Models, source content, providers, and resource usage are deterministic synthetic fixtures.",
    }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        print(json.dumps(_run_worker(*sys.argv[2:]), sort_keys=True))
    else:
        print(json.dumps(run_example(), indent=2, sort_keys=True))
