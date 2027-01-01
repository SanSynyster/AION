"""Read-only timing summaries that preserve the scope of source measurements."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    FiniteFloat,
    StringConstraints,
    model_validator,
)

from aion.plan_executor import PlanExecutionResult
from aion.research_run import ResearchRunResult
from aion.sessions import ResearchSession

TimingCompleteness = Literal["complete", "incomplete", "unavailable", "not_applicable"]
TimingBasis = Literal["measured", "derived", "supplied", "estimated", "unknown"]
TimingScope = Literal[
    "end_to_end_elapsed",
    "inclusive_stage",
    "caller_observed_invocation",
    "action_operation_duration",
    "retrieval_execution",
    "caller_wait",
    "provider_reported_execution",
    "operation_duration_sum",
    "session_lifetime_including_wait",
    "persisted_wall_interval",
]
NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class LatencyMetric(BaseModel):
    """A duration or subtotal with its source scope and completeness."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    name: NonEmpty
    scope: TimingScope
    unit: Literal["seconds"] = "seconds"
    known_subtotal: FiniteFloat | None = None
    complete_total: FiniteFloat | None = None
    completeness: TimingCompleteness
    basis: TimingBasis
    source: NonEmpty
    source_records: tuple[NonEmpty, ...] = ()

    @model_validator(mode="after")
    def valid_totals(self) -> LatencyMetric:
        if self.known_subtotal is not None and self.known_subtotal < 0:
            raise ValueError("duration cannot be negative")
        if self.complete_total is not None and self.complete_total < 0:
            raise ValueError("duration cannot be negative")
        if self.completeness == "complete":
            if (
                self.known_subtotal is None
                or self.complete_total != self.known_subtotal
            ):
                raise ValueError(
                    "complete timing requires equal known and total values"
                )
        elif self.complete_total is not None:
            raise ValueError("incomplete timing cannot have a complete total")
        if (
            self.completeness in {"unavailable", "not_applicable"}
            and self.known_subtotal is not None
        ):
            raise ValueError("unavailable timing cannot have a known subtotal")
        return self


class LatencySummary(BaseModel):
    """Typed timing projection; source execution records remain authoritative."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: Literal[1] = 1
    source_record_type: NonEmpty
    source_record_id: NonEmpty
    metrics: tuple[LatencyMetric, ...]

    @model_validator(mode="after")
    def unique_names(self) -> LatencySummary:
        names = [metric.name for metric in self.metrics]
        if len(names) != len(set(names)):
            raise ValueError("latency metric names must be unique")
        return self

    def metric(self, name: str) -> LatencyMetric:
        for metric in self.metrics:
            if metric.name == name:
                return metric
        raise KeyError(name)


def _single(
    name: str,
    value: float | None,
    *,
    scope: TimingScope,
    source: str,
    records: Sequence[str] = (),
    basis: TimingBasis = "measured",
    completeness: TimingCompleteness | None = None,
) -> LatencyMetric:
    state = completeness or ("complete" if value is not None else "unavailable")
    return LatencyMetric(
        name=name,
        scope=scope,
        known_subtotal=value,
        complete_total=value if state == "complete" else None,
        completeness=state,
        basis=basis if value is not None else "unknown",
        source=source,
        source_records=tuple(records),
    )


def _rows(value: object) -> list[Mapping[str, object]]:
    if not isinstance(value, (tuple, list)):
        return []
    return [
        item if isinstance(item, Mapping) else item.model_dump(mode="json")
        for item in value
        if isinstance(item, (Mapping, BaseModel))
    ]


def _invocation_metrics(
    rows: Sequence[Mapping[str, object]], *, prefix: str, source: str
) -> list[LatencyMetric]:
    metrics: list[LatencyMetric] = []
    for key, fields, scope in (
        (
            "caller_observed_invocation_duration",
            ("elapsed_seconds", "elapsed_ms", "latency_ms"),
            "caller_observed_invocation",
        ),
        ("caller_wait_duration", ("caller_wait_ms",), "caller_wait"),
        (
            "provider_reported_duration",
            ("server_execution_duration_ms",),
            "provider_reported_execution",
        ),
    ):
        values: list[float] = []
        present: list[str] = []
        missing = False
        for index, row in enumerate(rows, 1):
            value = next(
                (row.get(field) for field in fields if row.get(field) is not None), None
            )
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values.append(
                    float(value) * (1 if fields[0].endswith("seconds") else 0.001)
                )
                present.append(
                    str(row.get("invocation_id") or row.get("purpose") or index)
                )
            else:
                missing = True
        if not rows:
            metrics.append(
                _single(
                    f"{prefix}_{key}",
                    None,
                    scope=scope,
                    source=source,
                    completeness="not_applicable",
                )
            )
        else:
            subtotal = sum(values) if values else None
            complete = not missing
            metrics.append(
                LatencyMetric(
                    name=f"{prefix}_{key}",
                    scope=scope,
                    known_subtotal=subtotal,
                    complete_total=subtotal if complete else None,
                    completeness="complete" if complete else "incomplete",
                    basis="measured" if values else "unknown",
                    source=source,
                    source_records=tuple(present),
                )
            )
    return metrics


def summarise_research_latency(result: ResearchRunResult) -> LatencySummary:
    """Summarise run elapsed and invocation durations without adding nested stages."""
    rows = _rows(
        ((result.investigation_outcome or {}).get("resources") or {}).get(
            "model_call_records"
        )
    )
    if result.direct_invocation_outcome is not None:
        rows.extend(_rows((result.direct_invocation_outcome,)))
    metrics = [
        _single(
            "overall_execution",
            result.resource_measurements.elapsed_seconds,
            scope="end_to_end_elapsed",
            source="ResearchRunResources.elapsed_seconds",
            records=(result.run_id,),
        ),
        _single(
            "verification_stage",
            result.resource_measurements.verification_elapsed_seconds,
            scope="inclusive_stage",
            source="ResearchRunResources.verification_elapsed_seconds",
            records=(result.run_id,),
        ),
        *_invocation_metrics(
            rows,
            prefix="investigation",
            source="investigation_outcome.resources.model_call_records",
        ),
    ]
    if result.synthesis_outcome is not None:
        metrics.append(
            _single(
                "synthesis_stage",
                result.synthesis_outcome.elapsed_ms / 1000,
                scope="inclusive_stage",
                source="SynthesisRunResult.elapsed_ms",
                records=(result.run_id,),
            )
        )
    return LatencySummary(
        source_record_type="ResearchRunResult",
        source_record_id=result.run_id,
        metrics=tuple(metrics),
    )


def summarise_plan_latency(result: PlanExecutionResult) -> LatencySummary:
    """Expose the recorded action-duration sum and per-step durations separately."""
    executed = [
        step for step in result.step_results if step.status in {"completed", "failed"}
    ]
    values = [
        step.resources.elapsed_ms / 1000
        for step in executed
        if step.resources.elapsed_ms is not None
    ]
    complete = len(values) == len(executed)
    subtotal = sum(values) if values else (0.0 if not executed else None)
    metrics = [
        LatencyMetric(
            name="action_duration_sum",
            scope="operation_duration_sum",
            known_subtotal=result.resources.action_elapsed_ms / 1000,
            complete_total=result.resources.action_elapsed_ms / 1000,
            completeness="complete",
            basis="measured",
            source="PlanExecutionResources.action_elapsed_ms",
            source_records=tuple(result.dispatch_order),
        ),
        LatencyMetric(
            name="executed_step_duration_sum",
            scope="operation_duration_sum",
            known_subtotal=subtotal,
            complete_total=subtotal if complete else None,
            completeness="complete" if complete else "incomplete",
            basis="measured" if values else "unknown",
            source="StepExecutionResult.resources.elapsed_ms",
            source_records=tuple(
                step.step_id
                for step in executed
                if step.resources.elapsed_ms is not None
            ),
        ),
    ]
    for step in executed:
        metrics.append(
            _single(
                f"step:{step.step_id}",
                None
                if step.resources.elapsed_ms is None
                else step.resources.elapsed_ms / 1000,
                scope="action_operation_duration",
                source="StepExecutionResult.resources.elapsed_ms",
                records=(step.step_id,),
            )
        )
    return LatencySummary(
        source_record_type="PlanExecutionResult",
        source_record_id=result.run_id,
        metrics=tuple(metrics),
    )


def summarise_session_latency(
    session: ResearchSession,
    operation_history: Sequence[Mapping[str, object]] | None = None,
) -> LatencySummary:
    """Expose session lifetime and recorded active/action timing as distinct scopes."""
    lifetime = max(0.0, (session.updated_at - session.created_at).total_seconds())
    metrics = [
        _single(
            "session_lifetime",
            lifetime,
            scope="session_lifetime_including_wait",
            source="ResearchSession.created_at..updated_at",
            records=(session.session_id,),
        )
    ]
    outcome = session.investigation_result
    rows = _rows(
        (outcome.resources if outcome is not None else {}).get("model_call_records")
        if outcome is not None
        else ()
    )
    metrics.extend(
        _invocation_metrics(
            rows,
            prefix="investigation",
            source="ResearchSession.investigation_result.resources.model_call_records",
        )
    )
    if session.plan_execution is not None:
        metrics.extend(summarise_plan_latency(session.plan_execution).metrics)
    if operation_history is None:
        metrics.append(
            _single(
                "operation_attempt_duration_sum",
                None,
                scope="operation_duration_sum",
                source="operation_history:not_supplied",
                completeness="unavailable",
            )
        )
    else:
        durations = []
        ids = []
        missing = False
        seen: set[str] = set()
        for row in operation_history:
            row_session_id = row.get("session_id")
            if row_session_id is not None and row_session_id != session.session_id:
                raise ValueError(
                    "operation history contains an attempt from a different session"
                )
            attempt = row.get("attempt_id")
            if isinstance(attempt, str) and attempt in seen:
                continue
            if isinstance(attempt, str):
                seen.add(attempt)
            outcome_row = row.get("outcome")
            if isinstance(outcome_row, BaseModel):
                outcome_row = outcome_row.model_dump(mode="json")
            action_outcome = (
                outcome_row.get("action_outcome", {})
                if isinstance(outcome_row, Mapping)
                else {}
            )
            resources = (
                action_outcome.get("resources", {})
                if isinstance(action_outcome, Mapping)
                else {}
            )
            value = (
                resources.get("elapsed_ms") if isinstance(resources, Mapping) else None
            )
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                durations.append(float(value) / 1000)
                ids.append(attempt or str(len(ids) + 1))
            elif row.get("dispatched_at") is not None:
                missing = True
        total = sum(durations) if durations else (0.0 if not missing else None)
        complete = not missing
        metrics.append(
            LatencyMetric(
                name="operation_attempt_duration_sum",
                scope="operation_duration_sum",
                known_subtotal=total,
                complete_total=total if complete else None,
                completeness="complete" if complete else "incomplete",
                basis="measured" if durations else "unknown",
                source="operation_history.StoredOperationOutcome.action_outcome.resources.elapsed_ms",
                source_records=tuple(ids),
            )
        )
    return LatencySummary(
        source_record_type="ResearchSession",
        source_record_id=session.session_id,
        metrics=tuple(metrics),
    )


def format_latency_summary(summary: LatencySummary) -> str:
    """Render a compact local view without claiming unlike timings are additive."""
    lines = [f"Latency summary {summary.source_record_type}:{summary.source_record_id}"]
    for item in summary.metrics:
        if item.completeness == "incomplete":
            value = (
                f"{item.known_subtotal:.3f}s known subtotal; total unknown"
                if item.known_subtotal is not None
                else "unknown (incomplete)"
            )
        else:
            value = (
                "unknown"
                if item.known_subtotal is None
                else f"{item.known_subtotal:.3f}s"
            )
        lines.append(
            f"- {item.name}: {value} ({item.scope}; {item.completeness}; {item.source})"
        )
    return "\n".join(lines)
