"""Compact, privacy-conscious metadata projections for AION executions."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aion.observability.metrics import (
    ResourceSummary,
    summarise_plan_execution,
    summarise_research_run,
    summarise_research_session,
)
from aion.observability.projection import (
    project_plan_execution,
    project_research_run,
    project_research_session,
)
from aion.plan_executor import PlanExecutionResult
from aion.research_run import ResearchRunConfig, ResearchRunResult
from aion.sessions import ResearchSession

MetadataSource = Literal["research_run", "research_session", "plan_execution"]
ExecutionMode = Literal["nonpersistent", "persistent"]
IdentityBasis = Literal["authoritative", "reconstructed", "unavailable"]
Completeness = Literal["complete", "incomplete", "unavailable", "not_applicable"]
RecoveryState = Literal[
    "not_applicable", "none_observed", "reused", "unresolved", "mixed", "unavailable"
]


class ResearchTraceMetadata(BaseModel):
    """Versioned JSON metadata; it contains identifiers and counts, never payloads."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: Literal[1] = 1
    lifecycle: Literal["initial", "final"]
    source: MetadataSource
    execution_mode: ExecutionMode
    trace_id: str
    session_id: str | None = None
    execution_id: str | None = None
    execution_id_basis: IdentityBasis = "unavailable"
    model_id: str | None = None
    provider: str | None = None
    requested_verification_mode: str | None = None
    route: str | None = None
    terminal_status: str | None = None
    termination_reason: str | None = None
    investigation_iterations: int | None = Field(default=None, ge=0)
    logical_action_count: int | None = Field(default=None, ge=0)
    physical_attempt_count: int | None = Field(default=None, ge=0)
    model_invocation_count: int | None = Field(default=None, ge=0)
    model_invocation_attempt_count: int | None = Field(default=None, ge=0)
    source_count: int | None = Field(default=None, ge=0)
    evidence_count: int | None = Field(default=None, ge=0)
    verification_outcomes: dict[str, int] | None = None
    input_token_completeness: Completeness | None = None
    output_token_completeness: Completeness | None = None
    total_token_completeness: Completeness | None = None
    recovery_status: RecoveryState | None = None


def initial_research_metadata(
    configuration: ResearchRunConfig,
    *,
    execution_mode: ExecutionMode,
    session_id: str | None = None,
    model_id: str | None = None,
    provider: str | None = None,
) -> ResearchTraceMetadata:
    """Build metadata known before execution; no route or outcome is guessed."""
    if execution_mode == "persistent" and session_id is None:
        raise ValueError("persistent initial metadata requires session_id")
    model_id = _safe_label(model_id, "model_id")
    provider = _safe_label(provider, "provider")
    return ResearchTraceMetadata(
        lifecycle="initial",
        source="research_session" if execution_mode == "persistent" else "research_run",
        execution_mode=execution_mode,
        trace_id=session_id or configuration.run_id,
        session_id=session_id,
        execution_id=configuration.run_id
        if execution_mode == "nonpersistent"
        else None,
        execution_id_basis="authoritative"
        if execution_mode == "nonpersistent"
        else "unavailable",
        model_id=model_id,
        provider=provider,
        requested_verification_mode=configuration.verification_mode,
    )


def framework_metadata_config(
    metadata: ResearchTraceMetadata, *, tags: Sequence[str] = ()
) -> dict[str, object]:
    """Return a safe LangChain/LangGraph config fragment for one execution."""
    if metadata.lifecycle != "initial":
        raise ValueError("only initial metadata can be attached at run start")
    safe_tags = [_safe_label(tag, "tag") for tag in tags]
    return {
        "metadata": metadata.model_dump(mode="json", exclude_none=True),
        "tags": safe_tags,
    }


def _safe_label(value: str | None, field: str) -> str | None:
    if value is not None and not re.fullmatch(r"[a-zA-Z0-9._:-]{1,80}", value):
        raise ValueError(f"{field} must be a compact non-sensitive identifier")
    return value


def _safe_code(value: object) -> str | None:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", value):
        return None
    return value


def _resource_completeness(summary: ResourceSummary) -> tuple[str, str, str]:
    try:
        return tuple(
            summary.metric(name).completeness
            for name in ("input_tokens", "output_tokens", "total_tokens")
        )
    except KeyError:
        # Multi-stage sessions expose stage-scoped metrics, not one aggregate
        # with guaranteed non-overlapping coverage. Avoid a misleading run total.
        return ("unavailable", "unavailable", "unavailable")


def final_research_metadata(
    source: ResearchRunResult | ResearchSession | PlanExecutionResult,
    *,
    operation_history: Sequence[Mapping[str, object]] | None = None,
) -> ResearchTraceMetadata:
    """Project final compact metadata from authoritative result/session records."""
    if isinstance(source, PlanExecutionResult):
        trace = project_plan_execution(source)
        resources = summarise_plan_execution(source)
        input_state, output_state, total_state = _resource_completeness(resources)
        return ResearchTraceMetadata(
            lifecycle="final",
            source="plan_execution",
            execution_mode="nonpersistent",
            trace_id=trace.trace_id,
            execution_id=trace.execution_id,
            execution_id_basis="authoritative" if trace.execution_id else "unavailable",
            terminal_status=source.status,
            logical_action_count=len(source.step_results),
            physical_attempt_count=None,
            model_invocation_count=None,
            model_invocation_attempt_count=None,
            source_count=None,
            evidence_count=sum(
                len(summary.registered_evidence_ids)
                for summary in source.output_summaries
            ),
            input_token_completeness=input_state,
            output_token_completeness=output_state,
            total_token_completeness=total_state,
            recovery_status="not_applicable",
        )
    if isinstance(source, ResearchRunResult):
        trace = project_research_run(source)
        resources = summarise_research_run(source)
        input_state, output_state, total_state = _resource_completeness(resources)
        counts = source.resource_measurements
        uncertain_metric = next(
            (
                item
                for item in resources.metrics
                if item.name == "uncertain_model_invocation_outcomes"
            ),
            None,
        )
        if uncertain_metric is not None and (uncertain_metric.complete_total or 0) > 0:
            input_state = (
                "unavailable" if input_state == "not_applicable" else input_state
            )
            output_state = (
                "unavailable" if output_state == "not_applicable" else output_state
            )
            total_state = (
                "unavailable" if total_state == "not_applicable" else total_state
            )
        invocations = counts.actual_model_calls + counts.simulated_model_calls
        reason = _safe_code(source.termination_information.get("investigation"))
        verification = _verification_counts(resources)
        return ResearchTraceMetadata(
            lifecycle="final",
            source="research_run",
            execution_mode="nonpersistent",
            trace_id=source.run_id,
            execution_id=source.run_id,
            execution_id_basis="authoritative",
            requested_verification_mode=source.verification_mode,
            route=source.response_path,
            terminal_status=(
                "unresolved"
                if any(event.execution_outcome_uncertain for event in trace.events)
                else "failed"
                if source.failure_diagnostics
                or source.termination_information.get("investigation")
                in {"investigation_failure", "expected_execution_failure"}
                else "completed"
            ),
            termination_reason=reason,
            investigation_iterations=(
                len(source.investigation_outcome.get("assessment_history", ()))
                if source.investigation_outcome
                and isinstance(
                    source.investigation_outcome.get("assessment_history"),
                    (tuple, list),
                )
                else None
            ),
            # Run-level resource records generally expose dispatch counts, not
            # a deduplicated logical-operation total. Do not rename dispatches.
            logical_action_count=None,
            physical_attempt_count=None,
            model_invocation_count=invocations,
            model_invocation_attempt_count=counts.model_call_attempts,
            source_count=_result_count(source, "source"),
            evidence_count=_result_count(source, "evidence"),
            verification_outcomes=verification or None,
            input_token_completeness=input_state,
            output_token_completeness=output_state,
            total_token_completeness=total_state,
            recovery_status="not_applicable",
        )

    trace = project_research_session(source, operation_history=operation_history or ())
    resources = summarise_research_session(
        source, operation_history=operation_history or ()
    )
    input_state, output_state, total_state = _resource_completeness(resources)
    invocation_count = sum(event.kind == "model_invocation" for event in trace.events)
    attempts = {event.attempt_id for event in trace.events if event.attempt_id}
    logical_metric = next(
        (metric for metric in resources.metrics if metric.name == "logical_operations"),
        None,
    )
    if operation_history is None:
        physical_attempt_count = None
        recovery_status: RecoveryState = "unavailable"
    else:
        physical_attempt_count = len(attempts)
        statuses = {event.status for event in trace.events if event.attempt_id}
        reused = "reused" in statuses
        unresolved = "unresolved" in statuses
        recovery_status = (
            "mixed"
            if reused and unresolved
            else "reused"
            if reused
            else "unresolved"
            if unresolved
            else "none_observed"
        )
    return ResearchTraceMetadata(
        lifecycle="final",
        source="research_session",
        execution_mode="persistent",
        trace_id=source.session_id,
        session_id=source.session_id,
        execution_id=trace.execution_id,
        execution_id_basis="reconstructed" if trace.execution_id else "unavailable",
        requested_verification_mode=(
            source.configuration.verification_mode if source.configuration else None
        ),
        route=source.route,
        terminal_status=source.status,
        termination_reason=_safe_code(source.termination_reason),
        investigation_iterations=_session_iteration_count(source),
        logical_action_count=(
            int(logical_metric.complete_total)
            if logical_metric is not None and logical_metric.complete_total is not None
            else None
        ),
        physical_attempt_count=physical_attempt_count,
        model_invocation_count=invocation_count,
        model_invocation_attempt_count=invocation_count,
        source_count=len(source.source_workspace.entries)
        if source.source_workspace
        else None,
        evidence_count=len(source.evidence_ledger.evidence)
        if source.evidence_ledger
        else None,
        verification_outcomes=_session_verification_outcomes(source),
        input_token_completeness=input_state,
        output_token_completeness=output_state,
        total_token_completeness=total_state,
        recovery_status=recovery_status,
    )


def _result_count(result: ResearchRunResult, kind: str) -> int | None:
    data = result.investigation_outcome or {}
    source_key = "source_workspace" if kind == "source" else "evidence_ledger"
    record = data.get(source_key)
    if isinstance(record, Mapping):
        values = record.get("sources" if kind == "source" else "evidence", ())
        if isinstance(values, (tuple, list)):
            return len(values)
    return 0 if result.response_path == "direct_conceptual" else None


def _verification_counts(summary: ResourceSummary) -> dict[str, int] | None:
    values = {
        metric.name: int(metric.complete_total)
        for metric in summary.metrics
        if metric.name.startswith("deterministic_verification_")
        and metric.complete_total is not None
    }
    return values or None


def _session_iteration_count(session: ResearchSession) -> int | None:
    if session.investigation_result is not None:
        return len(session.investigation_result.assessment_history)
    value = session.progress.get("investigation_round")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _session_verification_outcomes(session: ResearchSession) -> dict[str, int] | None:
    values: dict[str, int] = {}
    for name, report in (
        ("procedural", session.procedural_verification),
        ("deterministic", session.deterministic_verification),
        ("semantic", session.semantic_verification),
    ):
        if report is not None:
            status = _safe_code(getattr(report, "status", None))
            if status:
                values[f"{name}_{status}"] = 1
    return values or None
