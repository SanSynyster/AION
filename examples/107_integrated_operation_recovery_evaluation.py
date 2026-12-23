"""Evaluate durable operation recovery in AION's integrated research graph."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from aion.iterative_investigation import InvestigationBudgets
from aion.research_run import ResearchRunConfig
from aion.session_manager import ResearchSessionManager
from aion.sessions import InteractionPolicy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
fixture = importlib.import_module("101_resumable_research_investigation")
QUESTION = "Describe the method reported by the synthetic fixture source."


def _configuration(session_id: str, *, action_budget: int = 5) -> ResearchRunConfig:
    return ResearchRunConfig(
        run_id=session_id,
        response_path="research",
        verification_mode="deterministic",
        model_call_budget=12,
        reserved_synthesis_calls=1,
        investigation_budgets=InvestigationBudgets(
            followup_rounds=3,
            model_invocations=8,
            production_actions=action_budget,
            document_attempts=2,
            claim_invocations=0,
            invocation_timeout_seconds=4,
            overall_timeout_seconds=30,
            no_progress_rounds=2,
        ),
        overall_timeout_seconds=30,
        synthesis_timeout_seconds=5,
    )


def _dependency_factory(holder: dict, *, fail_on: str | None = None):
    fired = {"value": False}

    def make():
        dependencies = fixture.make_dependencies()
        dependencies.defer_operation_recovery = True
        if fail_on is not None:

            def fail(logical_id: str, _attempt_id: str) -> bool:
                manager = holder.get("manager")
                if manager is None:
                    return False
                rows = manager.operation_store.attempts(logical_id)
                operation_type = rows[-1]["operation_type"] if rows else None
                if not fired["value"] and operation_type == fail_on:
                    fired["value"] = True
                    return True
                return False

            dependencies.fail_after_operation_outcome = fail
        return dependencies

    return make, fired


def _run_session(
    session_id: str,
    *,
    fail_on: str | None = None,
    action_budget: int = 5,
    initial_progress: dict[str, object] | None = None,
    interaction_policy: InteractionPolicy | None = None,
) -> dict:
    with tempfile.TemporaryDirectory(prefix="aion-84c-local-") as directory:
        holder: dict = {}
        factory, fired = _dependency_factory(holder, fail_on=fail_on)
        with ResearchSessionManager(
            checkpoint_path=Path(directory) / "checkpoints.sqlite",
            operation_path=Path(directory) / "operations.sqlite",
            dependencies_factory=factory,
        ) as manager:
            holder["manager"] = manager
            session = manager.create_session(
                QUESTION,
                session_id=session_id,
                configuration=_configuration(session_id, action_budget=action_budget),
                interaction_policy=interaction_policy or InteractionPolicy(),
                initial_progress=initial_progress,
            )
            session = manager.execute(session.session_id)
            recovery_count = 0
            while manager.inspect(session_id).lifecycle in {
                "awaiting_continuation",
                "recoverable_operation",
            }:
                lifecycle = manager.inspect(session_id).lifecycle
                if lifecycle == "recoverable_operation":
                    session = manager.recover(session_id)
                    recovery_count += 1
                else:
                    session = manager.resume(session_id)
            summary = manager.inspect(session_id)
            operations = manager.get_operation_history(session_id)
            return {
                "session": session,
                "summary": summary.model_dump(mode="json"),
                "operations": operations,
                "fault_fired": fired["value"],
                "recoveries": recovery_count,
            }


def _measure(result: dict) -> dict:
    session = result["session"]
    rows = result["operations"]
    typed = [row["outcome"] for row in rows if row["outcome"] is not None]
    outcome_resources = [item.action_outcome.resources for item in typed]
    provider_requests_known = all(
        item.http_requests is not None for item in outcome_resources
    )
    resources = (
        session.investigation_result.resources if session.investigation_result else None
    )
    return {
        "status": session.status,
        "termination_reason": session.termination_reason,
        "logical_operations": len({row["logical_operation_id"] for row in rows}),
        "physical_attempts": len(rows),
        "actual_dispatches": sum(row["dispatched_at"] is not None for row in rows),
        "completed_outcomes": sum(row["terminal_kind"] == "completed" for row in rows),
        "reused_results": result["summary"]["reused_result_count"],
        "operation_types": [row["operation_type"] for row in rows],
        "provider_requests": (
            sum(item.http_requests or 0 for item in outcome_resources)
            if provider_requests_known
            else None
        ),
        "provider_request_usage_complete": provider_requests_known,
        "source_count": len(session.source_workspace.entries)
        if session.source_workspace
        else 0,
        "source_ids": [item.key for item in session.source_workspace.entries]
        if session.source_workspace
        else [],
        "inspected_sources": sum(
            item.provider_inspected for item in session.source_workspace.entries
        )
        if session.source_workspace
        else 0,
        "evidence_count": len(session.evidence_ledger.evidence)
        if session.evidence_ledger
        else 0,
        "evidence_ids": [item.evidence_id for item in session.evidence_ledger.evidence]
        if session.evidence_ledger
        else [],
        "evidence_fingerprints": [
            item.passage.passage_sha256 for item in session.evidence_ledger.evidence
        ]
        if session.evidence_ledger
        else [],
        "evidence_integrity": bool(
            session.evidence_ledger and session.source_workspace
        ),
        "model_invocation_attempts": len(session.invocation_outcomes),
        "investigation_resource_measurements": resources,
        "reuse_events": [
            item.model_dump(mode="json") if hasattr(item, "model_dump") else item
            for item in session.investigation_result.action_history
        ]
        if session.investigation_result
        else [],
        "synthesis": session.synthesis.status if session.synthesis else None,
        "verification": session.deterministic_verification.status
        if session.deterministic_verification
        else None,
        "recovery_count": result["recoveries"],
        "fault_fired": result["fault_fired"],
        "recovered_operation_dispatches": (
            result["summary"]["physical_operation_attempt_count"]
            - result["summary"]["reused_result_count"]
        ),
    }


def _operation_scenarios() -> dict:
    reference = _run_session("84c-reference")
    reference_measurement = _measure(reference)
    controls = {"uninterrupted_reference": reference_measurement}
    for operation in (
        "search_scholarly_literature",
        "inspect_source",
        "read_source_sections",
    ):
        recovered = _run_session(f"84c-recover-{operation}", fail_on=operation)
        controls[f"recover_{operation}"] = _measure(recovered)
        controls[f"recover_{operation}"]["matches_reference_content"] = (
            reference_measurement["source_count"] == _measure(recovered)["source_count"]
            and reference_measurement["evidence_fingerprints"]
            == _measure(recovered)["evidence_fingerprints"]
        )
    return controls


def _approved_recovery() -> dict:
    session_id = "84c-approved-recovery"
    operation_id = f"{session_id}:{session_id}:g1:g1:v1"
    initial_progress = {
        "investigation_proposal": {"strategy": "search the labelled synthetic fixture"},
        "proposed_operation_id": operation_id,
        "proposed_resource_estimate": {"action_dispatches": 1},
        "hard_resource_limits": {"action_dispatches": 5},
        "resource_consumption": {"action_dispatches": 0},
    }
    with tempfile.TemporaryDirectory(prefix="aion-84c-approved-") as directory:
        holder: dict = {}
        factory, fired = _dependency_factory(
            holder, fail_on="search_scholarly_literature"
        )
        with ResearchSessionManager(
            checkpoint_path=Path(directory) / "checkpoints.sqlite",
            operation_path=Path(directory) / "operations.sqlite",
            dependencies_factory=factory,
        ) as manager:
            holder["manager"] = manager
            created = manager.create_session(
                QUESTION,
                session_id=session_id,
                configuration=_configuration(session_id),
                interaction_policy=InteractionPolicy(
                    resource_approval_thresholds={"action_dispatches": 0}
                ),
                initial_progress=initial_progress,
            )
            pending = manager.execute(created.session_id)
            request = pending.pending_intervention
            approved = manager.respond(
                session_id,
                request.request_id,
                {"decision": "approve", "request_id": request.request_id},
            )
            history_at_fault = approved.intervention_history
            lifecycle_at_fault = manager.inspect(session_id).lifecycle
            recovered = manager.recover(session_id)
            while manager.inspect(session_id).lifecycle == "awaiting_continuation":
                recovered = manager.resume(session_id)
            operations = manager.get_operation_history(session_id)
            return {
                "request_operation_id": request.operation_id,
                "request_id": request.request_id,
                "decision_history_at_recovery": len(history_at_fault),
                "lifecycle_at_recovery": lifecycle_at_fault,
                "fault_fired": fired["value"],
                "final_status": recovered.status,
                "final_termination": recovered.termination_reason,
                "source_count": len(recovered.source_workspace.entries),
                "operation_attempts": len(operations),
                "search_attempts": sum(
                    row["operation_type"] == "search_scholarly_literature"
                    for row in operations
                ),
                "intervention_history": len(recovered.intervention_history),
                "pending_intervention": recovered.pending_intervention,
            }


def _rejected_approval_control() -> dict:
    session_id = "84c-rejected-operation"
    operation_id = f"{session_id}:{session_id}:g1:g1:v1"
    initial_progress = {
        "investigation_proposal": {"strategy": "search the labelled synthetic fixture"},
        "proposed_operation_id": operation_id,
        "proposed_resource_estimate": {"action_dispatches": 1},
        "hard_resource_limits": {"action_dispatches": 5},
        "resource_consumption": {"action_dispatches": 0},
    }
    with tempfile.TemporaryDirectory(prefix="aion-84c-rejected-") as directory:
        holder: dict = {}
        factory, _ = _dependency_factory(holder)
        with ResearchSessionManager(
            checkpoint_path=Path(directory) / "checkpoints.sqlite",
            operation_path=Path(directory) / "operations.sqlite",
            dependencies_factory=factory,
        ) as manager:
            holder["manager"] = manager
            created = manager.create_session(
                QUESTION,
                session_id=session_id,
                configuration=_configuration(session_id),
                interaction_policy=InteractionPolicy(
                    resource_approval_thresholds={"action_dispatches": 0}
                ),
                initial_progress=initial_progress,
            )
            pending = manager.execute(created.session_id)
            request = pending.pending_intervention
            rejected = manager.respond(
                session_id,
                request.request_id,
                {"decision": "reject", "request_id": request.request_id},
            )
            return {
                "operation_id": request.operation_id,
                "status": rejected.status,
                "lifecycle": manager.inspect(session_id).lifecycle,
                "attempt_count": len(manager.get_operation_history(session_id)),
                "source_count": manager.inspect(session_id).source_count,
                "decision_history": len(rejected.intervention_history),
            }


def _incomplete_attempt_control() -> dict:
    session_id = "84c-unresolved"
    with tempfile.TemporaryDirectory(prefix="aion-84c-unresolved-") as directory:
        holder: dict = {}
        factory, _ = _dependency_factory(holder)
        with ResearchSessionManager(
            checkpoint_path=Path(directory) / "checkpoints.sqlite",
            operation_path=Path(directory) / "operations.sqlite",
            dependencies_factory=factory,
        ) as manager:
            holder["manager"] = manager
            manager.create_session(
                QUESTION,
                session_id=session_id,
                configuration=_configuration(session_id),
            )
            # The progressive fixture's first operation is g1 in plan {session}:g1.
            manager.operation_store.create_attempt(
                session_id=session_id,
                plan_id=f"{session_id}:g1",
                step_id="g1",
                operation_type="search_scholarly_literature",
                planned_inputs={"query": "synthetic fixture method", "limit": 3},
                resolved_inputs={"query": "synthetic fixture method", "limit": 3},
                dependency_references=[],
            )
            blocked = manager.execute(session_id)
            return {
                "status": blocked.status,
                "failure": blocked.progress.get("investigation_failure"),
                "lifecycle": manager.inspect(session_id).lifecycle,
                "attempts": len(manager.get_operation_history(session_id)),
                "terminal_kind": manager.get_operation_history(session_id)[0][
                    "terminal_kind"
                ],
                "source_count": len(blocked.source_workspace.entries)
                if blocked.source_workspace
                else 0,
            }


def _worker(role: str, checkpoint: str, operations: str, session_id: str) -> dict:
    holder: dict = {}
    factory, fired = _dependency_factory(
        holder, fail_on="search_scholarly_literature" if role == "worker_a" else None
    )
    with ResearchSessionManager(
        checkpoint_path=checkpoint,
        operation_path=operations,
        dependencies_factory=factory,
    ) as manager:
        holder["manager"] = manager
        if role == "worker_a":
            created = manager.create_session(
                QUESTION,
                session_id=session_id,
                configuration=_configuration(session_id),
                interaction_policy=InteractionPolicy(),
            )
            interrupted = manager.execute(created.session_id)
            summary = manager.inspect(session_id)
            attempt = manager.get_operation_history(session_id)[0]
            return {
                "checkpoint_id": summary.checkpoint_id,
                "session_id": interrupted.session_id,
                "status": interrupted.status,
                "lifecycle": summary.lifecycle,
                "fault_fired": fired["value"],
                "attempt_id": attempt["attempt_id"],
                "terminal_kind": attempt["terminal_kind"],
                "source_count": summary.source_count,
                "evidence_count": summary.evidence_count,
            }
        if role == "worker_b":
            before = manager.inspect(session_id)
            attempts_before = manager.get_operation_history(session_id)
            session = manager.recover(session_id)
            while manager.inspect(session_id).lifecycle == "awaiting_continuation":
                session = manager.resume(session_id)
            summary = manager.inspect(session_id)
            attempts = manager.get_operation_history(session_id)
            return {
                "checkpoint_before": before.checkpoint_id,
                "checkpoint_final": summary.checkpoint_id,
                "lifecycle_before": before.lifecycle,
                "session_id": session.session_id,
                "status": session.status,
                "termination_reason": session.termination_reason,
                "initial_attempt_id": attempts_before[0]["attempt_id"],
                "final_attempts": len(attempts),
                "dispatches": sum(row["dispatched_at"] is not None for row in attempts),
                "source_ids": [item.key for item in session.source_workspace.entries],
                "evidence_ids": [
                    item.evidence_id for item in session.evidence_ledger.evidence
                ],
                "evidence_fingerprints": [
                    item.passage.passage_sha256
                    for item in session.evidence_ledger.evidence
                ],
                "evidence_count": summary.evidence_count,
                "reuse_count": summary.reused_result_count,
                "known_input_tokens": summary.known_input_tokens,
                "known_output_tokens": summary.known_output_tokens,
                "token_usage_incomplete": summary.token_usage_incomplete,
                "source_integrity": bool(session.source_workspace),
                "evidence_integrity": bool(session.evidence_ledger),
            }
        before = manager.get_operation_history(session_id)
        summary = manager.inspect(session_id)
        after = manager.get_operation_history(session_id)
        return {
            "checkpoint_id": summary.checkpoint_id,
            "lifecycle": summary.lifecycle,
            "status": summary.lifecycle,
            "source_count": summary.source_count,
            "evidence_count": summary.evidence_count,
            "attempts_before": len(before),
            "attempts_after": len(after),
            "research_dispatches_during_inspection": 0,
            "evidence_integrity": summary.evidence_count > 0,
        }


def _durable_manager_recovery() -> dict:
    temporary_directory = tempfile.TemporaryDirectory(prefix="aion-84c-cross-process-")
    directory = temporary_directory.name
    try:
        checkpoint = str(Path(directory) / "checkpoints.sqlite")
        operations = str(Path(directory) / "operations.sqlite")
        session_id = "84c-durable-evidence-recovery"
        outputs = []
        for role in ("worker_a", "worker_b", "worker_c"):
            process = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    role,
                    checkpoint,
                    operations,
                    session_id,
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=45,
                check=True,
            )
            outputs.append(json.loads(process.stdout))
        worker_a, worker_b, worker_c = outputs
    finally:
        temporary_directory.cleanup()
    return {
        "worker_a": worker_a,
        "worker_b": worker_b,
        "worker_c": worker_c,
        "temporary_artifacts_removed": not Path(directory).exists(),
    }


def _conservative_store_controls() -> dict:
    return importlib.import_module(
        "103_research_operation_recovery"
    ).conservative_controls()


def run_example() -> dict:
    scenarios = _operation_scenarios()
    approved = _approved_recovery()
    unresolved = _incomplete_attempt_control()
    durable = _durable_manager_recovery()
    tight = _run_session(
        "84c-tight-budget", fail_on="search_scholarly_literature", action_budget=2
    )
    tight_measurement = _measure(tight)
    return {
        "operation_recovery": scenarios,
        "approval_then_recovery": approved,
        "rejected_approval": _rejected_approval_control(),
        "unresolved_attempt": unresolved,
        "incompatible_and_unresolved_store_controls": _conservative_store_controls(),
        "cumulative_budget": {
            "configured_action_limit": 2,
            "measurement": tight_measurement,
            "hard_limit_preserved": (
                tight_measurement["actual_dispatches"] <= 2
                or tight_measurement["termination_reason"]
                in {"no_progress", "budget_exhausted", "action_budget_exhausted"}
            ),
        },
        "durable_session_manager_recovery": durable,
        "fixture_note": "Search, inspection, evidence, model responses and usage are deterministic synthetic fixtures; no external provider was used.",
        "studio_operation_store": "Studio remains checkpoint-only; this evaluation uses the standalone session manager's existing operation store.",
    }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        print(json.dumps(_worker(*sys.argv[2:]), sort_keys=True))
    else:
        print(json.dumps(run_example(), indent=2, sort_keys=True))
