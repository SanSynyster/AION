"""Read-only projections from AION research records into execution traces."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from aion.observability.contracts import ExecutionEvent, ExecutionTrace, ResourceValue
from aion.plan_executor import (
    AdaptiveRetrievalOutput,
    CanonicalIngestionOutput,
    CorpusRetrievalCandidatesOutput,
    PlanExecutionResult,
    PreparedRetrievalResourcesOutput,
    RegisteredRetrievalEvidenceOutput,
)
from aion.research_plans import ExecutableResearchPlan
from aion.research_run import ResearchRunResult
from aion.sessions import ResearchSession

_MISSING = object()


def _event_id(trace_id: str, role: str, source_type: str, source_id: str) -> str:
    material = f"{trace_id}\0{role}\0{source_type}\0{source_id}"
    digest = hashlib.sha256(material.encode()).hexdigest()[:20]
    return f"projection:{role}:{digest}"


def _mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return value if isinstance(value, Mapping) else {}


def _source_datetime(value: Any) -> datetime | None:
    if value is None or isinstance(value, datetime):
        return value
    if isinstance(value, str):
        return datetime.fromisoformat(value)
    raise ValueError("source timestamp must be a datetime or ISO 8601 string")


def _status(value: Any, *, default: str = "unknown") -> str:
    text = str(value or default).casefold()
    if text in {
        "success",
        "succeeded",
        "valid",
        "provisionally_covered",
        "partially_covered",
        "completed",
        "response_received",
        "direct_completed",
        "action_done",
        "requirements_completed",
        "provisional_coverage_achieved",
        "known_procedural_requirements_completed",
        "selected",
    }:
        return "succeeded"
    if text in {
        "failed",
        "failure",
        "execution_failed",
        "invocation_failure",
        "transport_failure",
        "transport_timeout",
        "timeout",
        "caller_wait_timeout",
        "structured_output_failure",
        "grounding_failure",
        "invalid_structured_output",
        "investigation_failure",
        "invalid",
    }:
        return "failed"
    if text in {
        "rejected",
        "proposal_rejected",
        "invalid_decision",
        "invalid_tool_calls",
    }:
        return "rejected"
    if text in {
        "blocked",
        "budget_exhausted",
        "tool_limit",
        "model_limit",
        "skipped",
        "skipped_uncertain_upstream_invocation",
    }:
        return "blocked"
    if text in {"interrupted", "cancelled", "canceled"}:
        return "interrupted"
    if text in {
        "awaiting_continuation",
        "pending",
        "pending_continuation",
        "in_progress",
        "created",
        "interpreted",
        "planned",
        "running",
    }:
        return "pending_continuation"
    if text in {"reused", "completed_result_reused"}:
        return "reused"
    if text in {"unresolved", "unknown", "not_reported", "not_individually_recorded"}:
        return "unresolved" if text == "unresolved" else "unknown"
    return default if default in {"unknown", "unresolved"} else "unknown"


def _resource(
    name: str,
    value: Any,
    unit: str | None = None,
    *,
    basis: str = "measured",
) -> ResourceValue:
    return ResourceValue(
        name=name,
        value=value
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else None,
        unit=unit,
        basis=basis
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else "unknown",
    )


def _event(
    trace_id: str,
    *,
    role: str,
    source_type: str,
    source_id: str,
    source_record_id: str | None | object = _MISSING,
    kind: str,
    name: str,
    status: str = "unknown",
    parent_id: str | None = None,
    parent_state: str | None = None,
    session_id: str | None = None,
    execution_id: str | None = None,
    logical_operation_id: str | None = None,
    attempt_id: str | None = None,
    domain_status: str | None = None,
    error_category: str | None = None,
    error_type: str | None = None,
    uncertain: bool = False,
    server_execution_status: str | None = None,
    duration_ms: Any = None,
    attributes: Mapping[str, object] | None = None,
    start_time: Any = None,
    end_time: Any = None,
    sequence: int | None = None,
    ordering_scope: str | None = None,
    resources: Sequence[ResourceValue] = (),
    related_record_ids: Sequence[str] = (),
) -> ExecutionEvent:
    normalized = _status(status)
    if uncertain:
        normalized = "unresolved"
    return ExecutionEvent(
        event_id=_event_id(trace_id, role, source_type, source_id),
        trace_id=trace_id,
        kind=kind,
        name=name,
        provenance="reconstructed",
        parent_event_id=parent_id,
        parent_state=parent_state or ("known" if parent_id else "not_recorded"),
        session_id=session_id,
        execution_id=execution_id,
        logical_operation_id=logical_operation_id,
        attempt_id=attempt_id,
        source_record_type=source_type,
        source_record_id=(
            source_id if source_record_id is _MISSING else source_record_id
        ),
        related_record_ids=tuple(related_record_ids),
        status=normalized,
        domain_status=str(domain_status) if domain_status is not None else None,
        error_category=error_category,
        error_type=error_type,
        execution_outcome_uncertain=uncertain,
        server_execution_status=server_execution_status,
        start_time=start_time,
        end_time=end_time,
        duration_seconds=(float(duration_ms) / 1000)
        if isinstance(duration_ms, (int, float)) and not isinstance(duration_ms, bool)
        else None,
        attributes=dict(attributes or {}),
        sequence=sequence,
        ordering_scope=ordering_scope,
        resources=tuple(resources),
    )


def _invocation_event(
    trace_id: str,
    row: Mapping[str, Any],
    *,
    source_id: str,
    index: int,
    session_id: str | None,
    parent_id: str | None,
) -> ExecutionEvent:
    domain_status = row.get("status")
    server_status = row.get(
        "server_generation_status", row.get("server_execution_status")
    )
    status = str(domain_status or "unknown")
    timeout_signal = (
        "timeout" in status.casefold()
        or "timeout" in str(row.get("error_type") or "").casefold()
        or bool(row.get("client_wait_expired"))
    )
    transport_failure = status.casefold() in {
        "transport_failure",
        "invocation_failure",
    }
    server_status_text = str(server_status or "").casefold()
    uncertain = bool(
        (timeout_signal or transport_failure)
        and server_status_text in {"", "unknown", "not_reported"}
        and row.get("server_cancellation_confirmed") is not True
    )
    if uncertain:
        status = "unresolved"
    model = row.get("model_identity")
    purpose = str(row.get("purpose") or "model invocation")
    return _event(
        trace_id,
        role=f"invocation-{index}",
        source_type="ModelInvocationRecord",
        source_id=source_id,
        source_record_id=None,
        kind="model_invocation",
        name=f"{purpose} ({model})" if model else purpose,
        status=status,
        parent_id=parent_id,
        session_id=session_id,
        execution_id=trace_id,
        domain_status=str(domain_status) if domain_status is not None else None,
        error_category="timeout"
        if timeout_signal
        else "transport_failure"
        if transport_failure
        else None,
        error_type=str(row["error_type"]) if row.get("error_type") else None,
        uncertain=uncertain,
        server_execution_status=(
            str(server_status)
            if server_status is not None
            else "unknown"
            if uncertain
            else None
        ),
        duration_ms=row.get(
            "elapsed_ms",
            row.get("elapsed_seconds", None) * 1000
            if isinstance(row.get("elapsed_seconds"), (int, float))
            else row.get("latency_ms", row.get("caller_wait_ms")),
        ),
        resources=(
            _resource("input_tokens", row.get("input_tokens"), "tokens"),
            _resource("output_tokens", row.get("output_tokens"), "tokens"),
            _resource("total_tokens", row.get("total_tokens"), "tokens"),
        ),
    )


def _evidence_events(
    trace_id: str,
    ledger: Any,
    *,
    session_id: str | None,
    parent_id: str | None,
) -> list[ExecutionEvent]:
    data = _mapping(ledger)
    rows = data.get("evidence", ())
    events = []
    for index, item in enumerate(rows if isinstance(rows, (tuple, list)) else (), 1):
        row = _mapping(item)
        evidence_id = row.get("evidence_id")
        if not evidence_id:
            continue
        passage = _mapping(row.get("passage"))
        source_id = passage.get("source_id")
        events.append(
            _event(
                trace_id,
                role=f"evidence-{evidence_id}",
                source_type="EvidenceRecord",
                source_id=str(evidence_id),
                kind="evidence_registration",
                name="registered evidence",
                status="succeeded",
                parent_id=parent_id,
                parent_state="known" if parent_id else "not_recorded",
                session_id=session_id,
                execution_id=trace_id,
                domain_status=f"source_id={source_id}" if source_id else None,
                related_record_ids=(str(source_id),) if source_id else (),
                sequence=index,
                ordering_scope="evidence_ledger",
            )
        )
    claims = data.get("claims", ())
    for index, item in enumerate(
        claims if isinstance(claims, (tuple, list)) else (), 1
    ):
        row = _mapping(item)
        claim_id = row.get("claim_id")
        if not claim_id:
            continue
        evidence_ids = tuple(
            str(link.get("evidence_id"))
            for link in data.get("relationships", ())
            if isinstance(link, Mapping)
            and link.get("claim_id") == claim_id
            and link.get("evidence_id")
        )
        events.append(
            _event(
                trace_id,
                role=f"claim-{claim_id}",
                source_type="ClaimRecord",
                source_id=str(claim_id),
                kind="evidence_registration",
                name="registered claim",
                status="succeeded",
                parent_id=parent_id,
                parent_state="known" if parent_id else "not_recorded",
                session_id=session_id,
                execution_id=trace_id,
                related_record_ids=evidence_ids,
                sequence=index,
                ordering_scope="evidence_ledger.claims",
            )
        )
    return events


def _project_investigation(
    trace_id: str,
    data: Mapping[str, Any],
    *,
    session_id: str | None,
    root_id: str,
) -> list[ExecutionEvent]:
    events: list[ExecutionEvent] = []
    resources = _mapping(data.get("resources"))
    rows = resources.get("model_call_records", resources.get("invocations", ()))
    for index, value in enumerate(rows if isinstance(rows, (tuple, list)) else (), 1):
        row = _mapping(value)
        events.append(
            _invocation_event(
                trace_id,
                row,
                source_id=f"{row.get('purpose', 'invocation')}:{index}",
                index=index,
                session_id=session_id,
                parent_id=root_id,
            )
        )

    initial = _mapping(data.get("initial_execution"))
    initial_events = initial.get("events", ())
    numeric_rows = initial.get("numerical_results", ())
    numeric_rows = numeric_rows if isinstance(numeric_rows, (tuple, list)) else ()
    for index, value in enumerate(
        initial_events if isinstance(initial_events, (tuple, list)) else (), 1
    ):
        row = _mapping(value)
        stage = str(row.get("stage") or "")
        action = row.get("action")
        if stage == "production_action":
            if not action:
                continue
            action_name = str(action)
            referenced_results = {
                str(_mapping(item).get("result_id"))
                for item in numeric_rows
                if _mapping(item).get("status") == "completed"
                and _mapping(item).get("result_id") is not None
            }
            if action_name.startswith("calculate_") and referenced_results.intersection(
                str(item) for item in row.get("output_references", ())
            ):
                continue
            if action_name.startswith("search_"):
                kind = "retrieval"
            elif action_name == "inspect_source":
                kind = "source_inspection"
            elif action_name in {
                "retrieve_document",
                "read_source_sections",
                "list_source_sections",
            }:
                kind = "document_reading"
            elif action_name.startswith("calculate_"):
                kind = "numerical_execution"
            elif action_name == "generate_structured_claims":
                kind = "evidence_registration"
            else:
                kind = "tool_action"
            name = action_name
        elif stage == "classification":
            kind = "classification"
            name = "question classification"
        elif stage == "model_decision":
            kind = "planning"
            name = f"action selection: {action}" if action else "action selection"
        else:
            continue
        source_id = str(row.get("sequence", index - 1))
        elapsed_ms = row.get("elapsed_ms")
        reused_match = re.search(
            r"original physical attempt ([A-Za-z0-9_-]+)",
            str(row.get("detail") or ""),
        )
        events.append(
            _event(
                trace_id,
                role=f"initial-{source_id}",
                source_type="InitialExecutionEvent",
                source_id=source_id,
                source_record_id=None,
                kind=kind,
                name=name,
                status=str(row.get("status", "unknown")),
                parent_id=root_id,
                session_id=session_id,
                execution_id=str(initial.get("run_id") or trace_id),
                attempt_id=reused_match.group(1) if reused_match else None,
                domain_status=str(row.get("status")) if row.get("status") else None,
                duration_ms=elapsed_ms,
                sequence=row.get("sequence")
                if isinstance(row.get("sequence"), int)
                else index - 1,
                ordering_scope=f"initial_execution:{initial.get('run_id') or trace_id}",
                related_record_ids=tuple(
                    str(item)
                    for item in row.get("output_references", ())
                    if isinstance(item, str)
                ),
            )
        )

    trajectory = data.get("trajectory", ())
    trajectory_rows = trajectory if isinstance(trajectory, (tuple, list)) else ()
    for index, value in enumerate(trajectory_rows, 1):
        row = _mapping(value)
        stage = str(row.get("stage") or "")
        action = row.get("action")
        if stage == "assessment":
            kind = "assessment"
        elif action:
            action_name = str(action)
            kind = (
                "retrieval"
                if action_name.startswith("search_")
                else "source_inspection"
                if action_name == "inspect_source"
                else "document_reading"
                if action_name
                in {"retrieve_document", "read_source_sections", "list_source_sections"}
                else "numerical_execution"
                if action_name.startswith("calculate_")
                else "tool_action"
            )
        elif "proposal" in stage or "decision" in stage:
            kind = "planning"
        else:
            continue
        sequence = row.get("sequence")
        source_id = (
            str(sequence) if isinstance(sequence, int) else f"trajectory-{index}"
        )
        events.append(
            _event(
                trace_id,
                role=f"trajectory-{source_id}",
                source_type="InvestigationEvent",
                source_id=source_id,
                source_record_id=None,
                kind=kind,
                name=str(action) if action else stage or "investigation event",
                status=str(row.get("status", "unknown")),
                session_id=session_id,
                execution_id=str(data.get("run_id") or trace_id),
                logical_operation_id=str(row["logical_operation_id"])
                if row.get("logical_operation_id")
                else None,
                attempt_id=str(row.get("reused_attempt_id") or row.get("attempt_id"))
                if row.get("reused_attempt_id") or row.get("attempt_id")
                else None,
                sequence=sequence if isinstance(sequence, int) else index,
                ordering_scope=f"investigation.trajectory:{data.get('run_id') or trace_id}",
            )
        )

    if not any(_mapping(item).get("stage") == "assessment" for item in trajectory_rows):
        assessment_rows = data.get("assessment_history", ())
        for index, value in enumerate(
            assessment_rows if isinstance(assessment_rows, (tuple, list)) else (), 1
        ):
            row = _mapping(value)
            assessment_status = row.get(
                "status", row.get("structural_validity", "unknown")
            )
            events.append(
                _event(
                    trace_id,
                    role=f"assessment-{index}",
                    source_type="ResearchAssessment",
                    source_id=str(row.get("context_id") or index),
                    source_record_id=None,
                    kind="assessment",
                    name="investigation assessment",
                    status=str(assessment_status),
                    parent_id=root_id,
                    session_id=session_id,
                    execution_id=str(data.get("run_id") or trace_id),
                    duration_ms=row.get("latency_ms"),
                    sequence=index,
                    ordering_scope="investigation.assessment_history",
                )
            )

    action_rows = data.get("action_history", ())
    if not isinstance(action_rows, (tuple, list)) or not action_rows:
        action_rows = data.get("execution_outcomes", ())
    for index, value in enumerate(
        action_rows if isinstance(action_rows, (tuple, list)) else (), 1
    ):
        row = _mapping(value)
        action = row.get("action")
        if not action:
            continue
        action_name = str(action)
        kind = (
            "retrieval"
            if action_name.startswith("search_")
            else "source_inspection"
            if action_name == "inspect_source"
            else "document_reading"
            if action_name
            in {"retrieve_document", "read_source_sections", "list_source_sections"}
            else "numerical_execution"
            if action_name.startswith("calculate_")
            else "tool_action"
        )
        events.append(
            _event(
                trace_id,
                role=f"investigation-action-{index}",
                source_type="InvestigationActionHistory"
                if data.get("action_history")
                else "InvestigationExecutionOutcome",
                source_id=f"{index}:{action_name}",
                source_record_id=None,
                kind=kind,
                name=action_name,
                status=str(row.get("status", "unknown")),
                session_id=session_id,
                execution_id=str(data.get("run_id") or trace_id),
                logical_operation_id=str(row["logical_operation_id"])
                if row.get("logical_operation_id")
                else None,
                attempt_id=str(row["reused_attempt_id"])
                if row.get("reused_attempt_id")
                else None,
                sequence=index,
                ordering_scope="investigation.action_history",
            )
        )

    for index, value in enumerate(numeric_rows, 1):
        row = _mapping(value)
        operation = row.get("operation")
        result_id = row.get("result_id")
        if not operation or not result_id or row.get("status") != "completed":
            continue
        events.append(
            _event(
                trace_id,
                role=f"numeric-{result_id}",
                source_type="InitialExecutionNumericalResult",
                source_id=str(result_id),
                kind="numerical_execution",
                name=str(operation),
                status="succeeded",
                parent_id=root_id,
                session_id=session_id,
                execution_id=trace_id,
                sequence=index,
                ordering_scope="initial_execution.numerical_results",
                related_record_ids=tuple(
                    str(item)
                    for item in row.get("dependency_result_ids", ())
                    if isinstance(item, str)
                ),
            )
        )
    return events


def _terminal_status(value: str | None) -> str:
    if value in {"completed", "finalised"}:
        return "succeeded"
    if value in {
        "awaiting_continuation",
        "in_progress",
        "created",
        "interpreted",
        "planned",
    }:
        return "pending_continuation"
    if value == "blocked":
        return "blocked"
    if value == "stopped":
        return "interrupted"
    return "unknown"


def project_research_run(result: ResearchRunResult) -> ExecutionTrace:
    """Project a completed/nonpersistent research result without executing work."""
    trace_id = result.run_id
    root_id = _event_id(trace_id, "run", "ResearchRunResult", trace_id)
    status = (
        "failed"
        if result.failure_diagnostics
        or result.termination_information.get("investigation")
        in {"investigation_failure", "expected_execution_failure"}
        else "succeeded"
    )
    events = [
        _event(
            trace_id,
            role="run",
            source_type="ResearchRunResult",
            source_id=trace_id,
            kind="research_execution",
            name="research run",
            status=status,
            parent_state="not_applicable",
            execution_id=trace_id,
            domain_status=str(result.termination_information.get("investigation")),
            duration_ms=result.resource_measurements.elapsed_seconds * 1000,
            resources=(
                _resource(
                    "actual_model_calls",
                    result.resource_measurements.actual_model_calls,
                    "calls",
                    basis="derived",
                ),
                _resource(
                    "simulated_model_calls",
                    result.resource_measurements.simulated_model_calls,
                    "calls",
                    basis="derived",
                ),
                _resource(
                    "input_tokens",
                    result.resource_measurements.input_tokens,
                    "tokens",
                    basis="derived",
                ),
                _resource(
                    "output_tokens",
                    result.resource_measurements.output_tokens,
                    "tokens",
                    basis="derived",
                ),
            ),
        )
    ]
    events.append(
        _event(
            trace_id,
            role="route",
            source_type="ResearchRunResult",
            source_id=f"{trace_id}:route",
            source_record_id=None,
            kind="classification",
            name="selected research route",
            status="succeeded",
            parent_id=root_id,
            execution_id=trace_id,
            domain_status=result.response_path,
        )
    )
    if result.direct_invocation_outcome is not None:
        row = result.direct_invocation_outcome
        event = _invocation_event(
            trace_id,
            row,
            source_id=f"{trace_id}:direct-answer",
            index=1,
            session_id=None,
            parent_id=root_id,
        )
        events.append(event)

    data = result.investigation_outcome
    if data is not None:
        events.extend(
            _project_investigation(trace_id, data, session_id=None, root_id=root_id)
        )
        events.extend(
            _evidence_events(
                trace_id,
                data.get("evidence_ledger"),
                session_id=None,
                parent_id=root_id,
            )
        )

    if result.synthesis_outcome is not None:
        synth = result.synthesis_outcome
        uncertain = not synth.server_cancellation_confirmed and (
            synth.caller_wait_timed_out
            or (
                synth.error_type is not None
                and "timeout" in synth.error_type.casefold()
            )
        )
        events.append(
            _event(
                trace_id,
                role="synthesis",
                source_type="SynthesisRunResult",
                source_id=trace_id,
                source_record_id=None,
                kind="synthesis",
                name="synthesis",
                status="unresolved" if uncertain else synth.status,
                parent_id=root_id,
                execution_id=trace_id,
                domain_status=synth.status,
                error_type=synth.error_type,
                uncertain=uncertain,
                attributes={
                    "supplied_evidence_ids": list(synth.supplied_evidence_ids),
                    "evidence_presentation_status": synth.evidence_presentation_status,
                    "provider_receipt_status": synth.provider_receipt_status,
                    "serialized_context_characters": synth.serialized_context_characters,
                    "actual_model_invocations": synth.actual_model_invocations,
                },
                server_execution_status=(
                    "cancelled" if synth.server_cancellation_confirmed else "unknown"
                )
                if uncertain or synth.server_cancellation_confirmed
                else None,
                duration_ms=synth.elapsed_ms,
                resources=(
                    _resource("input_tokens", synth.input_tokens, "tokens"),
                    _resource("output_tokens", synth.output_tokens, "tokens"),
                    _resource(
                        "actual_model_invocations",
                        synth.actual_model_invocations,
                        "calls",
                    ),
                ),
            )
        )
    if result.deterministic_finding_verification is not None:
        verification = result.deterministic_finding_verification
        events.append(
            _event(
                trace_id,
                role="deterministic-verification",
                source_type="DeterministicVerificationRunResult",
                source_id=trace_id,
                source_record_id=None,
                kind="verification",
                name="deterministic finding verification",
                status=verification.status,
                parent_id=root_id,
                execution_id=trace_id,
                domain_status=verification.status,
            )
        )
    if result.semantic_finding_verification is not None:
        verification = result.semantic_finding_verification
        verification_id = _event_id(
            trace_id, "semantic-verification", "HybridVerificationRunResult", trace_id
        )
        events.append(
            _event(
                trace_id,
                role="semantic-verification",
                source_type="HybridVerificationRunResult",
                source_id=trace_id,
                source_record_id=None,
                kind="verification",
                name="semantic finding verification",
                status=verification.status,
                parent_id=root_id,
                execution_id=trace_id,
                domain_status=verification.status,
                duration_ms=verification.total_elapsed_ms,
                resources=(
                    _resource(
                        "input_tokens", verification.total_input_tokens, "tokens"
                    ),
                    _resource(
                        "output_tokens", verification.total_output_tokens, "tokens"
                    ),
                ),
            )
        )
        for index, invocation in enumerate(verification.invocations, 1):
            row = invocation.model_dump(mode="json")
            uncertain = (
                invocation.status == "timeout"
                and not invocation.server_cancellation_confirmed
            )
            events.append(
                _event(
                    trace_id,
                    role=f"semantic-verification-invocation-{index}",
                    source_type="HybridVerificationInvocation",
                    source_id=f"{trace_id}:{invocation.finding_id}:{index}",
                    source_record_id=None,
                    kind="model_invocation",
                    name=f"semantic verification ({invocation.model_identity})",
                    status="unresolved" if uncertain else invocation.status,
                    parent_id=verification_id,
                    execution_id=trace_id,
                    error_category="timeout" if uncertain else None,
                    error_type=(
                        str(invocation.diagnostic.get("error_type"))
                        if invocation.diagnostic.get("error_type")
                        else None
                    ),
                    uncertain=uncertain,
                    server_execution_status=(
                        "cancelled"
                        if invocation.server_cancellation_confirmed
                        else "unknown"
                    )
                    if uncertain or invocation.server_cancellation_confirmed
                    else None,
                    duration_ms=invocation.elapsed_ms,
                    resources=(
                        _resource("input_tokens", invocation.input_tokens, "tokens"),
                        _resource("output_tokens", invocation.output_tokens, "tokens"),
                    ),
                )
            )
    if result.procedural_verification is not None:
        events.append(
            _event(
                trace_id,
                role="procedural-verification",
                source_type="ProceduralVerificationReport",
                source_id=trace_id,
                source_record_id=None,
                kind="verification",
                name="procedural verification",
                parent_id=root_id,
                execution_id=trace_id,
                domain_status=result.procedural_verification.requirement_inventory_status,
            )
        )
    return ExecutionTrace(
        trace_id=trace_id, execution_id=trace_id, events=tuple(events)
    )


def project_plan_execution(
    result: PlanExecutionResult,
    *,
    plan: ExecutableResearchPlan | None = None,
    action_outputs: Mapping[str, Any] | None = None,
) -> ExecutionTrace:
    """Project a plan result and optional actual typed action outputs."""
    trace_id = result.run_id
    root_id = _event_id(trace_id, "plan", "PlanExecutionResult", result.plan_id)
    events = [
        _event(
            trace_id,
            role="plan",
            source_type="PlanExecutionResult",
            source_id=result.plan_id,
            kind="planning",
            name="executable research plan",
            status=result.status,
            parent_state="not_applicable",
            execution_id=result.run_id,
            duration_ms=result.resources.action_elapsed_ms,
            resources=(
                _resource(
                    "handler_dispatches",
                    result.resources.handler_dispatches,
                    "calls",
                    basis="derived",
                ),
                _resource(
                    "completed_actions",
                    result.resources.completed_actions,
                    "calls",
                    basis="derived",
                ),
                _resource(
                    "failed_actions",
                    result.resources.failed_actions,
                    "calls",
                    basis="derived",
                ),
            ),
        )
    ]
    order = {step_id: index for index, step_id in enumerate(result.dispatch_order)}
    reused_steps = {
        item.step_id
        for item in result.history
        if item.event == "completed_result_reused" and item.step_id is not None
    }
    for step in result.step_results:
        output = (action_outputs or {}).get(step.step_id)
        attributes: dict[str, object] = {
            "physical_attempt_reused": step.step_id in reused_steps,
            "resource_provenance": (
                "recovered_historical"
                if step.step_id in reused_steps
                else "current_execution"
            ),
        }
        if isinstance(output, CorpusRetrievalCandidatesOutput):
            attributes = {
                "requested_profile": output.requested_profile,
                "effective_profile": output.effective_profile,
                "effective_configuration_identity": output.effective_configuration_identity,
                "effective_configuration": output.effective_configuration,
                "canonical_state_identity": output.canonical_state_identity,
                "collection_id": output.result.request.collection_id,
                "retrieval_level": output.retrieval_level,
                "index_identity": output.result.index_identity
                if hasattr(output.result, "index_identity")
                else None,
            }
        elif isinstance(output, AdaptiveRetrievalOutput):
            attributes = {
                "adaptive_request_id": output.adaptive_request_id,
                "exact_input_id": output.exact_input_id,
                "requirement_set_identity": output.requirement_set_identity,
                "requirement_completeness": output.requirement_completeness,
                "effective_configuration_identity": output.effective_configuration_identity,
                "canonical_state_identity": output.canonical_state_identity,
                "collection_id": output.collection_id,
                "terminal_outcome": output.terminal_outcome,
                "sufficiency_decision": output.sufficiency_decision,
                "selected_context_evidence_ids": [
                    span.canonical_evidence_id for span in output.selected_context_spans
                ],
            }
        elif isinstance(output, CanonicalIngestionOutput):
            attributes = {
                "collection_id": output.collection_id,
                "document_id": output.document_id,
                "revision_id": output.revision_id,
                "metadata_snapshot_id": output.metadata_snapshot_id,
                "content_availability": output.content_availability,
                "chunking_configuration_id": output.chunking_configuration_id,
            }
        elif isinstance(output, PreparedRetrievalResourcesOutput):
            attributes = {
                "collection_id": output.collection_id,
                "retrieval_mode": output.retrieval_mode,
                "chunking_configuration_id": output.chunking_configuration_id,
                "lexical_configuration_id": output.lexical_configuration_id,
                "lexical_index_identity": output.lexical_index_identity,
                "dense_configuration_id": output.dense_configuration_id,
                "dense_index_identity": output.dense_index_identity,
                "lexical_index_reused": output.lexical_index_reused,
                "dense_index_reused": output.dense_index_reused,
            }
        elif isinstance(output, RegisteredRetrievalEvidenceOutput):
            attributes = {
                "registered_evidence_ids": list(output.evidence_ids),
                "source_references": [
                    {
                        "document_id": item.document_id,
                        "revision_id": item.revision_id,
                        "section_id": item.section_id,
                        "start_offset": item.start_offset,
                        "end_offset": item.end_offset,
                        "evidence_id": item.evidence_id,
                    }
                    for item in output.acquisitions
                ],
            }
        attributes = {
            "physical_attempt_reused": step.step_id in reused_steps,
            "resource_provenance": (
                "recovered_historical"
                if step.step_id in reused_steps
                else "current_execution"
            ),
            **attributes,
        }
        dependencies = (
            plan.dependencies_of(step.step_id)
            if plan is not None and plan.plan_id == result.plan_id
            else ()
        )
        events.append(
            _event(
                trace_id,
                role=f"step-{step.step_id}",
                source_type="StepExecutionResult",
                source_id=f"{result.plan_id}:{step.step_id}",
                kind="numerical_execution"
                if step.action.startswith("calculate_")
                else "tool_action",
                name=step.action,
                status=step.status,
                parent_id=root_id,
                execution_id=step.run_id or result.run_id,
                domain_status=step.status,
                error_category=step.failure_category,
                attributes=attributes,
                duration_ms=step.resources.elapsed_ms,
                sequence=order.get(step.step_id),
                ordering_scope=f"plan:{result.plan_id}:dispatch_order"
                if step.step_id in order
                else None,
                related_record_ids=dependencies,
                resources=(
                    _resource(
                        "model_invocations", step.resources.model_invocations, "calls"
                    ),
                    _resource(
                        "tool_requests", step.resources.tool_requests, "requests"
                    ),
                    _resource(
                        "http_requests", step.resources.http_requests, "requests"
                    ),
                    _resource("input_tokens", step.resources.input_tokens, "tokens"),
                    _resource("output_tokens", step.resources.output_tokens, "tokens"),
                    _resource(
                        "retrieval_streams", step.resources.retrieval_streams, "streams"
                    ),
                    _resource(
                        "backend_retrieval_operations",
                        step.resources.backend_retrieval_operations,
                        "operations",
                    ),
                    _resource(
                        "query_embedding_operations",
                        step.resources.query_embedding_operations,
                        "operations",
                    ),
                    _resource(
                        "requested_candidate_occurrences",
                        step.resources.requested_candidate_occurrences,
                        "candidates",
                        basis="supplied",
                    ),
                    _resource(
                        "returned_candidate_occurrences",
                        step.resources.returned_candidate_occurrences,
                        "candidates",
                    ),
                    _resource(
                        "unique_canonical_candidates",
                        step.resources.unique_canonical_candidates,
                        "candidates",
                    ),
                    _resource(
                        "observed_reranking_pairs",
                        step.resources.observed_reranking_pairs,
                        "pairs",
                    ),
                    _resource(
                        "reranker_invocations",
                        step.resources.reranker_invocations,
                        "calls",
                    ),
                    _resource(
                        "document_embedding_provider_invocations",
                        step.resources.document_embedding_provider_invocations,
                        "calls",
                    ),
                    _resource(
                        "reused_cached_embeddings",
                        step.resources.reused_cached_embeddings,
                        "vectors",
                    ),
                    _resource(
                        "serialized_context_characters",
                        step.resources.serialized_context_characters,
                        "characters",
                    ),
                    _resource(
                        "evidence_records_registered",
                        step.resources.evidence_records_registered,
                        "records",
                    ),
                ),
            )
        )
    return ExecutionTrace(
        trace_id=trace_id, execution_id=result.run_id, events=tuple(events)
    )


def project_research_session(
    session: ResearchSession,
    *,
    operation_history: Sequence[Mapping[str, Any]] = (),
) -> ExecutionTrace:
    """Project authoritative application session state and supplied operation rows."""
    trace_id = session.session_id
    execution_id = (
        session.configuration.run_id if session.configuration is not None else None
    )
    root_id = _event_id(trace_id, "session", "ResearchSession", session.session_id)
    events = [
        _event(
            trace_id,
            role="session",
            source_type="ResearchSession",
            source_id=session.session_id,
            kind="research_execution",
            name="research session",
            status=_terminal_status(session.status),
            parent_state="not_applicable",
            session_id=session.session_id,
            execution_id=execution_id,
            domain_status=session.status,
            end_time=session.updated_at
            if session.status in {"completed", "finalised", "blocked", "stopped"}
            else None,
            start_time=session.created_at,
            duration_ms=(session.updated_at - session.created_at).total_seconds() * 1000
            if session.updated_at >= session.created_at
            else None,
        )
    ]

    if session.route:
        events.append(
            _event(
                trace_id,
                role="session-route",
                source_type="ResearchSession",
                source_id=f"{session.session_id}:route",
                kind="classification",
                name="selected research route",
                status="succeeded",
                parent_id=root_id,
                session_id=session.session_id,
                execution_id=execution_id,
                domain_status=session.route,
            )
        )

    plan = session.plan_execution
    if plan is not None:
        plan_parent = root_id
        plan_event_id = _event_id(trace_id, "plan", "PlanExecutionResult", plan.plan_id)
        events.append(
            _event(
                trace_id,
                role="plan",
                source_type="PlanExecutionResult",
                source_id=plan.plan_id,
                kind="planning",
                name="executable research plan",
                status=plan.status,
                parent_id=plan_parent,
                session_id=session.session_id,
                execution_id=execution_id or plan.run_id,
                duration_ms=plan.resources.action_elapsed_ms,
            )
        )
        step_ids: dict[str, str] = {}
        for index, step in enumerate(plan.step_results, 1):
            source_id = f"{plan.plan_id}:{step.step_id}"
            event_id = _event_id(
                trace_id,
                f"step-{step.step_id}",
                "StepExecutionResult",
                source_id,
            )
            step_ids[step.step_id] = event_id
            events.append(
                _event(
                    trace_id,
                    role=f"step-{step.step_id}",
                    source_type="StepExecutionResult",
                    source_id=source_id,
                    source_record_id=step.step_id,
                    kind="numerical_execution"
                    if step.action.startswith("calculate_")
                    else "tool_action",
                    name=step.action,
                    status=step.status,
                    parent_id=plan_event_id,
                    session_id=session.session_id,
                    execution_id=step.run_id or execution_id or plan.run_id,
                    duration_ms=step.resources.elapsed_ms,
                    sequence=index,
                    ordering_scope=f"plan:{plan.plan_id}:step_results",
                    error_category=step.failure_category,
                    resources=(
                        _resource(
                            "model_invocations",
                            step.resources.model_invocations,
                            "calls",
                        ),
                        _resource(
                            "http_requests", step.resources.http_requests, "requests"
                        ),
                        _resource(
                            "input_tokens", step.resources.input_tokens, "tokens"
                        ),
                        _resource(
                            "output_tokens", step.resources.output_tokens, "tokens"
                        ),
                    ),
                    related_record_ids=(
                        session.executable_plan.dependencies_of(step.step_id)
                        if session.executable_plan is not None
                        and session.executable_plan.plan_id == plan.plan_id
                        else ()
                    ),
                )
            )
    else:
        step_ids = {}

    investigation = session.investigation_result
    if investigation is not None:
        # Result action_history is the canonical per-action list. execution_outcomes
        # often describes the same logical action, so it is intentionally not emitted
        # as a second execution row.
        events.extend(
            _project_investigation(
                trace_id,
                investigation.model_dump(mode="json"),
                session_id=session.session_id,
                root_id=root_id,
            )
        )
        events.extend(
            _evidence_events(
                trace_id,
                investigation.evidence_ledger,
                session_id=session.session_id,
                parent_id=root_id,
            )
        )
        if investigation.continuation_state is not None:
            events.append(
                _event(
                    trace_id,
                    role="continuation",
                    source_type="InvestigationContinuationState",
                    source_id=f"{investigation.run_id}:continuation:{investigation.continuation_state.graph_state.get('round_number', 0)}",
                    kind="continuation",
                    name="committed investigation continuation",
                    status="pending_continuation",
                    parent_id=root_id,
                    session_id=session.session_id,
                    execution_id=investigation.run_id,
                    domain_status="committed_boundary",
                )
            )
    elif session.step_execution_records and plan is None:
        for index, step in enumerate(session.step_execution_records, 1):
            source_id = (
                f"{step.run_id or execution_id or session.session_id}:{step.step_id}"
            )
            events.append(
                _event(
                    trace_id,
                    role=f"step-{step.step_id}",
                    source_type="StepExecutionResult",
                    source_id=source_id,
                    kind="numerical_execution"
                    if step.action.startswith("calculate_")
                    else "tool_action",
                    name=step.action,
                    status=step.status,
                    parent_id=root_id,
                    session_id=session.session_id,
                    execution_id=step.run_id or execution_id,
                    duration_ms=step.resources.elapsed_ms,
                    sequence=index,
                    ordering_scope="session.step_execution_records",
                )
            )

    if investigation is None and session.evidence_ledger is not None:
        events.extend(
            _evidence_events(
                trace_id,
                session.evidence_ledger,
                session_id=session.session_id,
                parent_id=root_id,
            )
        )
    if investigation is None and session.investigation_continuation is not None:
        continuation = session.investigation_continuation
        events.append(
            _event(
                trace_id,
                role="continuation",
                source_type="InvestigationContinuationState",
                source_id=f"{continuation.run_id}:continuation:{continuation.graph_state.get('round_number', 0)}",
                source_record_id=None,
                kind="continuation",
                name="committed investigation continuation",
                status="pending_continuation",
                parent_id=root_id,
                session_id=session.session_id,
                execution_id=continuation.run_id,
                domain_status="committed_boundary",
            )
        )

    invocation_rows = session.progress.get("model_invocation_records", ())
    if not session.investigation_result and isinstance(invocation_rows, (list, tuple)):
        for index, value in enumerate(invocation_rows, 1):
            events.append(
                _invocation_event(
                    trace_id,
                    _mapping(value),
                    source_id=f"{session.session_id}:invocation:{index}",
                    index=index,
                    session_id=session.session_id,
                    parent_id=root_id,
                )
            )
    if session.investigation_result is None:
        for index, outcome in enumerate(session.invocation_outcomes, 1):
            row = outcome.model_dump(mode="json")
            events.append(
                _invocation_event(
                    trace_id,
                    row,
                    source_id=f"{session.session_id}:invocation-outcome:{index}",
                    index=index,
                    session_id=session.session_id,
                    parent_id=root_id,
                )
            )
    if session.direct_invocation_outcome is not None:
        events.append(
            _invocation_event(
                trace_id,
                session.direct_invocation_outcome,
                source_id=f"{session.session_id}:direct-answer",
                index=1,
                session_id=session.session_id,
                parent_id=root_id,
            )
        )

    for index, decision in enumerate(session.intervention_history, 1):
        request = decision.request
        events.append(
            _event(
                trace_id,
                role=f"intervention-{request.request_id}",
                source_type="HumanDecisionRecord",
                source_id=request.request_id,
                kind="human_intervention",
                name=request.intervention_type,
                status="succeeded"
                if decision.outcome == "accepted"
                else "rejected"
                if decision.outcome == "rejected"
                else "unknown",
                parent_id=root_id,
                session_id=session.session_id,
                execution_id=execution_id,
                sequence=index,
                ordering_scope="session.intervention_history",
                domain_status=decision.outcome,
            )
        )
    if session.pending_intervention is not None:
        request = session.pending_intervention
        events.append(
            _event(
                trace_id,
                role=f"pending-intervention-{request.request_id}",
                source_type="InterventionRequest",
                source_id=request.request_id,
                kind="human_intervention",
                name=request.intervention_type,
                status="pending_continuation",
                parent_id=root_id,
                session_id=session.session_id,
                execution_id=execution_id,
                domain_status=request.state,
            )
        )

    if session.synthesis is not None:
        synthesis = session.synthesis
        uncertain = not synthesis.server_cancellation_confirmed and (
            synthesis.caller_wait_timed_out
            or (
                synthesis.error_type is not None
                and "timeout" in synthesis.error_type.casefold()
            )
        )
        events.append(
            _event(
                trace_id,
                role="session-synthesis",
                source_type="SynthesisRunResult",
                source_id=session.session_id,
                source_record_id=None,
                kind="synthesis",
                name="synthesis",
                status="unresolved" if uncertain else synthesis.status,
                parent_id=root_id,
                session_id=session.session_id,
                execution_id=execution_id,
                duration_ms=synthesis.elapsed_ms,
                error_type=synthesis.error_type,
                uncertain=uncertain,
                server_execution_status=(
                    "cancelled"
                    if synthesis.server_cancellation_confirmed
                    else "unknown"
                )
                if uncertain or synthesis.server_cancellation_confirmed
                else None,
                attributes={
                    "supplied_evidence_ids": list(synthesis.supplied_evidence_ids),
                    "evidence_presentation_status": synthesis.evidence_presentation_status,
                    "provider_receipt_status": synthesis.provider_receipt_status,
                    "serialized_context_characters": synthesis.serialized_context_characters,
                    "actual_model_invocations": synthesis.actual_model_invocations,
                },
                resources=(
                    _resource("input_tokens", synthesis.input_tokens, "tokens"),
                    _resource("output_tokens", synthesis.output_tokens, "tokens"),
                ),
            )
        )
    verification = session.deterministic_verification
    if verification is not None:
        events.append(
            _event(
                trace_id,
                role="session-deterministic-verification",
                source_type="DeterministicVerificationRunResult",
                source_id=session.session_id,
                source_record_id=None,
                kind="verification",
                name="deterministic verification",
                status=verification.status,
                parent_id=root_id,
                session_id=session.session_id,
                execution_id=execution_id,
                duration_ms=getattr(verification, "elapsed_ms", None),
            )
        )

    if session.semantic_verification is not None:
        verification = session.semantic_verification
        verification_id = _event_id(
            trace_id,
            "session-semantic-verification",
            "HybridVerificationRunResult",
            session.session_id,
        )
        events.append(
            _event(
                trace_id,
                role="session-semantic-verification",
                source_type="HybridVerificationRunResult",
                source_id=session.session_id,
                source_record_id=None,
                kind="verification",
                name="semantic verification",
                status=verification.status,
                parent_id=root_id,
                session_id=session.session_id,
                execution_id=execution_id,
                duration_ms=verification.total_elapsed_ms,
                resources=(
                    _resource(
                        "input_tokens", verification.total_input_tokens, "tokens"
                    ),
                    _resource(
                        "output_tokens", verification.total_output_tokens, "tokens"
                    ),
                ),
            )
        )
        for index, invocation in enumerate(verification.invocations, 1):
            uncertain = (
                invocation.status == "timeout"
                and not invocation.server_cancellation_confirmed
            )
            events.append(
                _event(
                    trace_id,
                    role=f"session-semantic-invocation-{index}",
                    source_type="HybridVerificationInvocation",
                    source_id=f"{session.session_id}:{invocation.finding_id}:{index}",
                    source_record_id=None,
                    kind="model_invocation",
                    name=f"semantic verification ({invocation.model_identity})",
                    status="unresolved" if uncertain else invocation.status,
                    parent_id=verification_id,
                    session_id=session.session_id,
                    execution_id=execution_id,
                    error_category="timeout" if uncertain else None,
                    uncertain=uncertain,
                    server_execution_status=(
                        "cancelled"
                        if invocation.server_cancellation_confirmed
                        else "unknown"
                    )
                    if uncertain or invocation.server_cancellation_confirmed
                    else None,
                    duration_ms=invocation.elapsed_ms,
                    resources=(
                        _resource("input_tokens", invocation.input_tokens, "tokens"),
                        _resource("output_tokens", invocation.output_tokens, "tokens"),
                    ),
                )
            )

    if session.procedural_verification is not None:
        events.append(
            _event(
                trace_id,
                role="session-procedural-verification",
                source_type="ProceduralVerificationReport",
                source_id=session.session_id,
                source_record_id=None,
                kind="verification",
                name="procedural verification",
                parent_id=root_id,
                session_id=session.session_id,
                execution_id=execution_id,
                domain_status=session.procedural_verification.requirement_inventory_status,
            )
        )

    emitted_attempts: set[str] = set()
    for index, row in enumerate(operation_history, 1):
        row_session_id = row.get("session_id")
        if row_session_id is not None and row_session_id != session.session_id:
            raise ValueError(
                "operation history contains an attempt from a different session"
            )
        attempt_id = row.get("attempt_id")
        logical_id = row.get("logical_operation_id")
        if not isinstance(attempt_id, str) or not isinstance(logical_id, str):
            continue
        if attempt_id in emitted_attempts:
            continue
        emitted_attempts.add(attempt_id)
        plan_id = row.get("plan_id")
        step_id = row.get("step_id")
        step_parent = (
            step_ids.get(str(step_id))
            if plan is not None and plan_id == plan.plan_id and step_id is not None
            else None
        )
        dispatched = row.get("dispatched_at") is not None
        terminal = row.get("terminal_kind")
        status = (
            "succeeded"
            if terminal == "completed"
            else "failed"
            if terminal == "confirmed_failure"
            else "unresolved"
            if dispatched and terminal is None
            else "blocked"
            if not dispatched
            else "unknown"
        )
        duration_ms = None
        events.append(
            _event(
                trace_id,
                role=f"attempt-{attempt_id}",
                source_type="OperationAttempt",
                source_id=attempt_id,
                kind="tool_action",
                name=f"{row.get('operation_type') or 'operation'}: physical attempt",
                status=status,
                parent_id=step_parent or root_id,
                session_id=session.session_id,
                execution_id=execution_id or str(row.get("session_id")),
                logical_operation_id=logical_id,
                attempt_id=attempt_id,
                domain_status=str(
                    terminal
                    or ("dispatched_unresolved" if dispatched else "not_dispatched")
                ),
                uncertain=dispatched and terminal is None,
                server_execution_status="unknown"
                if dispatched and terminal is None
                else None,
                start_time=_source_datetime(
                    row.get("dispatched_at") or row.get("created_at")
                ),
                end_time=_source_datetime(row.get("outcome_recorded_at")),
                duration_ms=duration_ms,
                sequence=index,
                ordering_scope="operation_history",
            )
        )

    return ExecutionTrace(
        trace_id=trace_id,
        session_id=session.session_id,
        execution_id=execution_id,
        events=tuple(events),
        hierarchy_complete=False,
    )


def format_trace(trace: ExecutionTrace) -> str:
    """Render a compact local view without payloads or hidden model reasoning."""
    by_id = {event.event_id: event for event in trace.events}

    def depth(event: ExecutionEvent) -> int:
        value = 0
        parent_id = event.parent_event_id
        seen = {event.event_id}
        while parent_id is not None and parent_id in by_id and parent_id not in seen:
            seen.add(parent_id)
            value += 1
            parent_id = by_id[parent_id].parent_event_id
        return value

    lines = [f"Trace {trace.trace_id} (session={trace.session_id or 'unknown'})"]
    for event in trace.events:
        indent = "  " * depth(event)
        parent_note = ""
        if event.parent_state == "unavailable":
            parent_note = " [parent unavailable]"
        elif event.parent_state == "not_recorded":
            parent_note = " [parent not recorded]"
        duration = (
            f" {event.duration_seconds:.3f}s"
            if event.duration_seconds is not None
            else ""
        )
        resources = ", ".join(
            f"{item.name}={item.value if item.value is not None else 'unknown'}{(' ' + item.unit) if item.unit else ''}"
            for item in event.resources
            if item.name
            in {
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "model_invocations",
                "http_requests",
            }
        )
        suffix = f" [{resources}]" if resources else ""
        lines.append(
            f"{indent}- {event.kind}: {event.name or event.event_id} — {event.status}{duration} ({event.provenance}){parent_note}{suffix}"
        )
    return "\n".join(lines)
