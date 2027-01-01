"""Read-only resource summaries over authoritative AION execution records."""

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

MetricCompleteness = Literal["complete", "incomplete", "unavailable", "not_applicable"]
MetricBasis = Literal["measured", "supplied", "estimated", "derived", "unknown"]
MetricNumber = int | FiniteFloat
MetricName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ResourceMetric(BaseModel):
    """One metric with a known subtotal and a possibly unknown complete total."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    name: MetricName
    unit: MetricName | None = None
    known_subtotal: MetricNumber | None = None
    complete_total: MetricNumber | None = None
    completeness: MetricCompleteness
    basis: MetricBasis
    source: MetricName
    source_records: tuple[MetricName, ...] = ()

    @model_validator(mode="after")
    def validate_completeness(self) -> ResourceMetric:
        if self.completeness == "complete":
            if (
                self.known_subtotal is None
                or self.complete_total != self.known_subtotal
            ):
                raise ValueError(
                    "complete metrics require equal known and total values"
                )
        elif self.complete_total is not None:
            raise ValueError("incomplete or unavailable metrics cannot have a total")
        if (
            self.completeness in {"unavailable", "not_applicable"}
            and self.known_subtotal is not None
        ):
            raise ValueError("unavailable metrics cannot have a known subtotal")
        return self


class ResourceSummary(BaseModel):
    """Immutable summary view; source execution records remain authoritative."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: Literal[1] = 1
    source_record_type: MetricName
    source_record_id: MetricName
    metrics: tuple[ResourceMetric, ...]

    @model_validator(mode="after")
    def unique_metric_names(self) -> ResourceSummary:
        names = [metric.name for metric in self.metrics]
        if len(names) != len(set(names)):
            raise ValueError("resource metric names must be unique")
        return self

    def metric(self, name: str) -> ResourceMetric:
        for item in self.metrics:
            if item.name == name:
                return item
        raise KeyError(name)


def _metric(
    name: str,
    value: MetricNumber | None,
    *,
    unit: str | None = "count",
    source: str,
    basis: MetricBasis = "measured",
    source_records: Sequence[str] = (),
    applicable: bool = True,
) -> ResourceMetric:
    if not applicable:
        return ResourceMetric(
            name=name,
            unit=unit,
            completeness="not_applicable",
            basis="unknown",
            source=source,
            source_records=tuple(source_records),
        )
    if value is None:
        return ResourceMetric(
            name=name,
            unit=unit,
            completeness="unavailable",
            basis="unknown",
            source=source,
            source_records=tuple(source_records),
        )
    return ResourceMetric(
        name=name,
        unit=unit,
        known_subtotal=value,
        complete_total=value,
        completeness="complete",
        basis=basis,
        source=source,
        source_records=tuple(source_records),
    )


def _partial_metric(
    name: str,
    subtotal: MetricNumber | None,
    *,
    unit: str,
    source: str,
    source_records: Sequence[str],
) -> ResourceMetric:
    return ResourceMetric(
        name=name,
        unit=unit,
        known_subtotal=subtotal,
        completeness="incomplete",
        basis="measured" if subtotal is not None else "unknown",
        source=source,
        source_records=tuple(source_records),
    )


def _plan_step_observation(
    result: PlanExecutionResult,
    *,
    name: str,
    field: str,
    actions: set[str],
    unit: str,
    basis: MetricBasis = "measured",
    reuse_scope: str = "all",
) -> ResourceMetric:
    """Aggregate one child dimension once from dispatched plan-step records."""
    reused_steps = {
        event.step_id
        for event in result.history
        if event.event == "completed_result_reused" and event.step_id is not None
    }
    all_rows = [
        step
        for step in result.step_results
        if step.step_id in set(result.dispatch_order) and step.action in actions
    ]
    rows = [
        step
        for step in all_rows
        if (
            reuse_scope == "all"
            or (reuse_scope == "reused" and step.step_id in reused_steps)
            or (reuse_scope == "new" and step.step_id not in reused_steps)
        )
    ]
    if not rows:
        if reuse_scope == "new" and all_rows:
            return _metric(
                name,
                0,
                unit=unit,
                source="completed compatible operation reuse",
                basis=basis,
                source_records=tuple(step.step_id for step in all_rows),
            )
        return _metric(
            name, None, unit=unit, source="PlanExecutionResult", applicable=False
        )
    values = [getattr(step.resources, field) for step in rows]
    known = [value for value in values if value is not None]
    failed_unknown = any(
        step.status == "failed" and getattr(step.resources, field) is None
        for step in rows
    )
    if not known:
        if not failed_unknown:
            return _metric(
                name, None, unit=unit, source="PlanExecutionResult", applicable=False
            )
        return _partial_metric(
            name,
            None,
            unit=unit,
            source="PlanExecutionResult.step_results",
            source_records=tuple(step.step_id for step in rows),
        )
    subtotal = sum(known)
    source_records = tuple(
        step.step_id for step in rows if getattr(step.resources, field) is not None
    )
    if failed_unknown or len(known) != len(rows):
        return _partial_metric(
            name,
            subtotal,
            unit=unit,
            source="PlanExecutionResult.step_results",
            source_records=source_records,
        )
    return _metric(
        name,
        subtotal,
        unit=unit,
        source="PlanExecutionResult.step_results",
        basis=basis,
        source_records=source_records,
    )


def _mapping(value: object) -> Mapping[str, object]:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return value if isinstance(value, Mapping) else {}


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _float(value: object) -> float | None:
    return (
        value
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else None
    )


def _token_metric(
    name: str,
    total: int | None,
    rows: Sequence[Mapping[str, object]],
    field: str,
    *,
    actual_calls: int | None,
    source: str,
    aggregate_source: str,
) -> ResourceMetric:
    if actual_calls == 0:
        return _metric(name, None, unit="tokens", source=source, applicable=False)
    if total is not None:
        return _metric(
            name,
            total,
            unit="tokens",
            source=aggregate_source,
            basis="measured",
            source_records=(aggregate_source,),
        )
    known = [
        value
        for row in rows
        if row.get("execution") == "actual"
        and _int(row.get("model_invocations")) != 0
        and (value := _int(row.get(field))) is not None
    ]
    return _partial_metric(
        name,
        sum(known) if known else None,
        unit="tokens",
        source=source,
        source_records=tuple(
            str(row.get("purpose") or f"invocation:{index}")
            for index, row in enumerate(rows, 1)
            if row.get("execution") == "actual" and _int(row.get(field)) is not None
        ),
    )


def _reported_usage_metric(
    name: str,
    rows: Sequence[Mapping[str, object]],
    field: str,
    *,
    execution: str,
    source: str,
) -> ResourceMetric:
    selected = [row for row in rows if row.get("execution") == execution]
    selected = [row for row in selected if _int(row.get("model_invocations")) != 0]
    if not selected:
        return _metric(name, None, unit="tokens", source=source, applicable=False)
    values = [_int(row.get(field)) for row in selected]
    known = [value for value in values if value is not None]
    if len(known) == len(values):
        return _metric(
            name,
            sum(known),
            unit="tokens",
            source=source,
            basis="supplied",
            source_records=tuple(
                str(row.get("purpose") or f"{execution}:{index}")
                for index, row in enumerate(selected, 1)
            ),
        )
    return _partial_metric(
        name,
        sum(known) if known else None,
        unit="tokens",
        source=source,
        source_records=tuple(
            str(row.get("purpose") or f"{execution}:{index}")
            for index, row in enumerate(selected, 1)
            if _int(row.get(field)) is not None
        ),
    )


def _combined_token_metric(
    name: str, input_metric: ResourceMetric, output_metric: ResourceMetric, source: str
) -> ResourceMetric:
    if (
        input_metric.completeness == "not_applicable"
        and output_metric.completeness == "not_applicable"
    ):
        return _metric(name, None, unit="tokens", source=source, applicable=False)
    if (
        input_metric.completeness == "complete"
        and output_metric.completeness == "complete"
    ):
        return _metric(
            name,
            (input_metric.complete_total or 0) + (output_metric.complete_total or 0),
            unit="tokens",
            source=source,
            basis="derived",
        )
    known = None
    if (
        input_metric.known_subtotal is not None
        or output_metric.known_subtotal is not None
    ):
        known = (input_metric.known_subtotal or 0) + (output_metric.known_subtotal or 0)
    return _partial_metric(
        name,
        known,
        unit="tokens",
        source=source,
        source_records=(
            *input_metric.source_records,
            *output_metric.source_records,
        ),
    )


def _outcome_counts(
    rows: Sequence[Mapping[str, object]], expected_attempts: int | None, source: str
) -> tuple[ResourceMetric, ResourceMetric, ResourceMetric]:
    confirmed = failed = uncertain = covered = 0
    for row in rows:
        calls = _int(row.get("model_invocations"))
        calls = 1 if calls is None else calls
        if calls == 0:
            continue
        status = str(row.get("status") or "").casefold()
        server = str(
            row.get("server_generation_status", row.get("server_execution_status", ""))
        ).casefold()
        uncertain_status = (
            bool(row.get("execution_outcome_uncertain"))
            or status
            in {
                "unknown",
                "unresolved",
                "not_reported",
                "pending",
            }
            or (
                (
                    bool(row.get("client_wait_expired"))
                    or "timeout" in status
                    or (
                        "transport" in status
                        and "timeout" in str(row.get("error_type") or "").casefold()
                    )
                )
                and server in {"unknown", "not_reported", ""}
                and row.get("server_cancellation_confirmed") is not True
            )
        )
        if uncertain_status:
            uncertain += calls
            covered += calls
        elif status in {
            "completed",
            "success",
            "succeeded",
            "response_received",
            "failed",
            "failure",
            "execution_failed",
            "structured_output_failure",
            "invalid_structured_output",
            "grounding_failure",
            "investigation_failure",
        }:
            confirmed += calls
            if status not in {"completed", "success", "succeeded", "response_received"}:
                failed += calls
            covered += calls
    completeness = (
        "complete"
        if expected_attempts is not None and covered >= expected_attempts
        else "incomplete"
    )

    def outcome_metric(name: str, value: int) -> ResourceMetric:
        if completeness == "complete":
            return _metric(
                name, value, source=source, basis="derived", source_records=(source,)
            )
        return _partial_metric(
            name, value, unit="count", source=source, source_records=(source,)
        )

    return (
        outcome_metric("confirmed_model_invocation_outcomes", confirmed),
        outcome_metric("failed_model_invocation_outcomes", failed),
        outcome_metric("uncertain_model_invocation_outcomes", uncertain),
    )


def _run_invocation_rows(result: ResearchRunResult) -> tuple[dict[str, object], ...]:
    rows: list[dict[str, object]] = []
    outcome = _mapping(result.investigation_outcome)
    resources = _mapping(outcome.get("resources"))
    for item in resources.get("model_call_records", ()) or ():
        if isinstance(item, Mapping):
            rows.append(dict(item))
    direct = _mapping(result.direct_invocation_outcome)
    if direct:
        rows.append({**direct, "purpose": "direct_conceptual"})
    synthesis = result.synthesis_outcome
    if synthesis and synthesis.actual_model_invocations:
        rows.append(
            {
                "purpose": "synthesis",
                # The result retains invocation count and usage but does not
                # retain the configured actual/simulated execution kind.
                "execution": "unknown",
                "model_invocations": synthesis.actual_model_invocations,
                "status": synthesis.status,
                "input_tokens": synthesis.input_tokens,
                "output_tokens": synthesis.output_tokens,
                "server_execution_status": (
                    "unknown" if synthesis.caller_wait_timed_out else "not_reported"
                ),
                "client_wait_expired": synthesis.caller_wait_timed_out,
            }
        )
    for group_name, group in (
        ("semantic_verification", result.semantic_finding_verification),
        ("decomposition", result.decomposition_outcome),
    ):
        group_data = _mapping(group)
        for index, invocation in enumerate(group_data.get("invocations", ()) or (), 1):
            row = _mapping(invocation)
            rows.append({**row, "purpose": f"{group_name}:{index}"})
    return tuple(rows)


def _resource_metrics_from_result(
    result: ResearchRunResult, *, source_type: str, source_id: str
) -> ResourceSummary:
    resources = result.resource_measurements
    rows = _run_invocation_rows(result)
    records_source = (
        "ResearchRunResult.investigation_outcome.resources.model_call_records"
    )
    actual_calls = resources.actual_model_calls
    metrics = [
        _metric(
            "model_invocation_attempts",
            resources.model_call_attempts,
            source="ResearchRunResources",
            basis="derived",
        ),
        _metric(
            "actual_model_invocations",
            resources.actual_model_calls,
            source="ResearchRunResources",
            basis="derived",
        ),
        _metric(
            "simulated_model_invocations",
            resources.simulated_model_calls,
            source="ResearchRunResources",
            basis="derived",
        ),
    ]
    metrics.extend(_outcome_counts(rows, resources.model_call_attempts, records_source))
    input_metric = _token_metric(
        "input_tokens",
        resources.input_tokens,
        rows,
        "input_tokens",
        actual_calls=actual_calls,
        source=records_source,
        aggregate_source="ResearchRunResources.input_tokens",
    )
    output_metric = _token_metric(
        "output_tokens",
        resources.output_tokens,
        rows,
        "output_tokens",
        actual_calls=actual_calls,
        source=records_source,
        aggregate_source="ResearchRunResources.output_tokens",
    )
    if actual_calls == 0:
        total_metric = _metric(
            "total_tokens",
            None,
            unit="tokens",
            source="ResearchRunResources",
            applicable=False,
        )
    elif resources.total_tokens is not None:
        total_metric = _metric(
            "total_tokens",
            resources.total_tokens,
            unit="tokens",
            source="ResearchRunResources.total_tokens",
            basis="derived",
        )
    elif (
        input_metric.completeness == "not_applicable"
        and output_metric.completeness == "not_applicable"
    ):
        total_metric = _metric(
            "total_tokens",
            None,
            unit="tokens",
            source="ResearchRunResources",
            applicable=False,
        )
    else:
        known = None
        if (
            input_metric.known_subtotal is not None
            or output_metric.known_subtotal is not None
        ):
            known = (input_metric.known_subtotal or 0) + (
                output_metric.known_subtotal or 0
            )
        total_metric = _partial_metric(
            "total_tokens",
            known,
            unit="tokens",
            source=records_source,
            source_records=(
                *input_metric.source_records,
                *output_metric.source_records,
            ),
        )
    metrics.extend((input_metric, output_metric, total_metric))
    simulated_input = _reported_usage_metric(
        "simulated_input_tokens",
        rows,
        "input_tokens",
        execution="simulated",
        source=records_source,
    )
    simulated_output = _reported_usage_metric(
        "simulated_output_tokens",
        rows,
        "output_tokens",
        execution="simulated",
        source=records_source,
    )
    metrics.extend(
        (
            simulated_input,
            simulated_output,
            _combined_token_metric(
                "simulated_total_tokens",
                simulated_input,
                simulated_output,
                records_source,
            ),
        )
    )
    metrics.extend(
        (
            _metric(
                "action_dispatches",
                resources.production_dispatches,
                source="ResearchRunResources.production_dispatches",
                basis="derived",
            ),
            _metric(
                "actual_action_dispatches",
                resources.actual_production_dispatches,
                source="ResearchRunResources.actual_production_dispatches",
                basis="derived",
            ),
            _metric(
                "simulated_action_dispatches",
                resources.simulated_production_dispatches,
                source="ResearchRunResources.simulated_production_dispatches",
                basis="derived",
            ),
            _metric(
                "provider_requests",
                resources.external_provider_operations,
                unit="requests",
                source="ResearchRunResources.external_provider_operations",
                basis="derived",
                applicable=bool(result.investigation_outcome),
            ),
        )
    )
    outcome = _mapping(result.investigation_outcome)
    workspace = _mapping(outcome.get("source_workspace"))
    counters = _mapping(workspace.get("counters"))
    ledger = _mapping(outcome.get("evidence_ledger"))
    sources = workspace.get("sources")
    evidence = ledger.get("evidence")
    claims = ledger.get("claims")
    inspected_values = (
        [
            _mapping(row).get("provider_inspected")
            for row in sources
            if isinstance(_mapping(row).get("provider_inspected"), bool)
        ]
        if isinstance(sources, (list, tuple))
        else []
    )
    inspected_total = (
        sum(inspected_values)
        if isinstance(sources, (list, tuple)) and len(inspected_values) == len(sources)
        else None
    )
    metrics.extend(
        (
            _metric(
                "document_attempts",
                _int(counters.get("document_acquisition_attempts")),
                source="source_workspace.counters.document_acquisition_attempts",
                basis="derived",
                applicable=bool(outcome),
            ),
            _metric(
                "source_inspection_operations",
                _int(counters.get("inspections_requested")),
                source="source_workspace.counters.inspections_requested",
                basis="derived",
                applicable=bool(outcome),
            ),
            _metric(
                "registered_sources",
                len(sources) if isinstance(sources, (list, tuple)) else None,
                source="source_workspace.sources",
                basis="derived",
                applicable=bool(outcome),
            ),
            _metric(
                "inspected_sources",
                inspected_total,
                source="source_workspace.sources.provider_inspected",
                basis="derived",
                applicable=bool(outcome),
            ),
            _metric(
                "evidence_passages",
                len(evidence) if isinstance(evidence, (list, tuple)) else None,
                source="evidence_ledger.evidence",
                basis="derived",
                applicable=bool(outcome),
            ),
            _metric(
                "registered_claims",
                len(claims) if isinstance(claims, (list, tuple)) else None,
                source="evidence_ledger.claims",
                basis="derived",
                applicable=bool(outcome),
            ),
        )
    )
    if not outcome:
        metrics[-6:] = [
            _metric(
                "document_attempts",
                None,
                source="ResearchRunResult.investigation_outcome",
                applicable=False,
            ),
            _metric(
                "source_inspection_operations",
                None,
                source="ResearchRunResult.investigation_outcome",
                applicable=False,
            ),
            _metric(
                "registered_sources",
                None,
                source="ResearchRunResult.investigation_outcome",
                applicable=False,
            ),
            _metric(
                "inspected_sources",
                None,
                source="ResearchRunResult.investigation_outcome",
                applicable=False,
            ),
            _metric(
                "evidence_passages",
                None,
                source="ResearchRunResult.investigation_outcome",
                applicable=False,
            ),
            _metric(
                "registered_claims",
                None,
                source="ResearchRunResult.investigation_outcome",
                applicable=False,
            ),
        ]
    numeric_operations = _executed_numerical_operations(outcome)
    reused_outcomes = 0
    if outcome:
        initial = _mapping(outcome.get("initial_execution"))
        initial_events = initial.get("events", ())
        if isinstance(initial_events, (list, tuple)):
            reused_outcomes += sum(
                _mapping(row).get("stage") == "production_action"
                and _mapping(row).get("status") == "reused"
                for row in initial_events
            )
        execution_outcomes = outcome.get("execution_outcomes", ())
        if isinstance(execution_outcomes, (list, tuple)):
            reused_outcomes += sum(
                _mapping(row).get("status") == "reused" for row in execution_outcomes
            )
    metrics.append(
        _metric(
            "reused_completed_outcomes",
            reused_outcomes if outcome else None,
            source="ResearchRunResult investigation execution records",
            basis="derived",
            applicable=bool(outcome),
        )
    )
    metrics.append(
        _metric(
            "numerical_operations",
            numeric_operations,
            source="investigation initial_execution/events and execution_outcomes",
            basis="derived",
            applicable=bool(outcome),
        )
    )
    deterministic = result.deterministic_finding_verification
    metrics.append(
        _metric(
            "deterministic_verification_checks",
            len(deterministic.deterministic_checks) if deterministic else 0,
            source="DeterministicVerificationRunResult",
            basis="derived",
            applicable=result.verification_mode != "none",
        )
    )
    if deterministic is not None:
        metrics.extend(
            (
                _metric(
                    "deterministic_verification_supported",
                    sum(
                        item.status == "supported"
                        for item in deterministic.deterministic_checks
                    ),
                    source="DeterministicVerificationRunResult.deterministic_checks",
                    basis="derived",
                ),
                _metric(
                    "deterministic_verification_other_outcomes",
                    sum(
                        item.status != "supported"
                        for item in deterministic.deterministic_checks
                    ),
                    source="DeterministicVerificationRunResult.deterministic_checks",
                    basis="derived",
                ),
            )
        )
    else:
        metrics.extend(
            _metric(
                name,
                None,
                source="DeterministicVerificationRunResult",
                applicable=result.verification_mode == "none",
            )
            for name in (
                "deterministic_verification_supported",
                "deterministic_verification_other_outcomes",
            )
        )
    metrics.append(
        _metric(
            "semantic_verification_outcomes",
            len(result.semantic_finding_verification.outcomes)
            if result.semantic_finding_verification
            else None,
            source="HybridVerificationRunResult.outcomes",
            basis="derived",
            applicable=result.verification_mode != "hybrid",
        )
    )
    metrics.extend(
        (
            _metric(
                "intervention_requests",
                None,
                source="ResearchRunResult",
                applicable=False,
            ),
            _metric(
                "intervention_decisions",
                None,
                source="ResearchRunResult",
                applicable=False,
            ),
            _metric(
                "pending_interventions",
                None,
                source="ResearchRunResult",
                applicable=False,
            ),
        )
    )
    return ResourceSummary(
        source_record_type=source_type,
        source_record_id=source_id,
        metrics=tuple(metrics),
    )


def _executed_numerical_operations(outcome: Mapping[str, object]) -> int:
    count = 0
    initial = _mapping(outcome.get("initial_execution"))
    events = initial.get("events", ())
    if isinstance(events, (list, tuple)):
        count += sum(
            _mapping(row).get("stage") == "production_action"
            and str(_mapping(row).get("action") or "").startswith("calculate_")
            and _mapping(row).get("status") in {"completed", "reused", "failed"}
            for row in events
        )
    action_rows = outcome.get("execution_outcomes", ())
    if isinstance(action_rows, (list, tuple)):
        count += sum(
            str(_mapping(row).get("action") or "").startswith("calculate_")
            and _mapping(row).get("status") in {"completed", "reused", "failed"}
            for row in action_rows
        )
    return count


def summarise_research_run(result: ResearchRunResult) -> ResourceSummary:
    """Summarise one nonpersistent run without re-adding nested aggregates."""
    return _resource_metrics_from_result(
        result, source_type="ResearchRunResult", source_id=result.run_id
    )


def summarise_plan_execution(result: PlanExecutionResult) -> ResourceSummary:
    """Summarise the plan executor's authoritative aggregate and step results."""
    resources = result.resources
    dispatched = set(result.dispatch_order)
    numerical = sum(
        step.step_id in dispatched and step.action.startswith("calculate_")
        for step in result.step_results
    )
    actual_calls = resources.model_invocations
    token_applicable = actual_calls != 0
    metrics = (
        _metric(
            "action_dispatches",
            resources.handler_dispatches,
            source="PlanExecutionResources.handler_dispatches",
            basis="derived",
        ),
        _metric(
            "completed_actions",
            resources.completed_actions,
            source="PlanExecutionResources.completed_actions",
            basis="derived",
        ),
        _metric(
            "failed_actions",
            resources.failed_actions,
            source="PlanExecutionResources.failed_actions",
            basis="derived",
        ),
        _metric(
            "numerical_operations",
            numerical,
            source="PlanExecutionResult.dispatch_order and step_results",
            basis="derived",
        ),
        _metric(
            "model_invocation_attempts",
            actual_calls,
            source="PlanExecutionResources.model_invocations",
            basis="derived",
        ),
        _metric(
            "provider_requests",
            resources.http_requests,
            unit="requests",
            source="PlanExecutionResources.http_requests",
            basis="derived",
        ),
        _metric(
            "input_tokens",
            resources.input_tokens if token_applicable else None,
            unit="tokens",
            source="PlanExecutionResources.input_tokens",
            applicable=token_applicable,
        ),
        _metric(
            "output_tokens",
            resources.output_tokens if token_applicable else None,
            unit="tokens",
            source="PlanExecutionResources.output_tokens",
            applicable=token_applicable,
        ),
        _metric(
            "document_attempts", None, source="PlanExecutionResult", applicable=False
        ),
        _metric(
            "physical_operation_attempts",
            None,
            source="PlanExecutionResult",
            applicable=False,
        ),
        _plan_step_observation(
            result,
            name="retrieval_streams",
            field="retrieval_streams",
            actions={"retrieve_corpus", "adaptive_retrieve"},
            unit="streams",
            basis="derived",
        ),
        _plan_step_observation(
            result,
            name="backend_retrieval_operations",
            field="backend_retrieval_operations",
            actions={"retrieve_corpus", "adaptive_retrieve"},
            unit="operations",
        ),
        _plan_step_observation(
            result,
            name="newly_incurred_backend_retrieval_operations",
            field="backend_retrieval_operations",
            actions={"retrieve_corpus", "adaptive_retrieve"},
            unit="operations",
            reuse_scope="new",
        ),
        _plan_step_observation(
            result,
            name="reused_historical_backend_retrieval_operations",
            field="backend_retrieval_operations",
            actions={"retrieve_corpus", "adaptive_retrieve"},
            unit="operations",
            reuse_scope="reused",
        ),
        _plan_step_observation(
            result,
            name="query_embedding_operations",
            field="query_embedding_operations",
            actions={"retrieve_corpus", "adaptive_retrieve"},
            unit="operations",
        ),
        _plan_step_observation(
            result,
            name="requested_candidate_occurrences",
            field="requested_candidate_occurrences",
            actions={"retrieve_corpus", "adaptive_retrieve"},
            unit="candidates",
            basis="supplied",
        ),
        _plan_step_observation(
            result,
            name="returned_candidate_occurrences",
            field="returned_candidate_occurrences",
            actions={"retrieve_corpus", "adaptive_retrieve"},
            unit="candidates",
        ),
        _plan_step_observation(
            result,
            name="unique_canonical_candidates",
            field="unique_canonical_candidates",
            actions={"retrieve_corpus", "adaptive_retrieve"},
            unit="candidates",
        ),
        _plan_step_observation(
            result,
            name="observed_reranking_pairs",
            field="observed_reranking_pairs",
            actions={"retrieve_corpus", "adaptive_retrieve"},
            unit="pairs",
        ),
        _plan_step_observation(
            result,
            name="reranker_invocations",
            field="reranker_invocations",
            actions={"retrieve_corpus", "adaptive_retrieve"},
            unit="calls",
        ),
        _plan_step_observation(
            result,
            name="document_embedding_provider_invocations",
            field="document_embedding_provider_invocations",
            actions={"prepare_corpus_retrieval"},
            unit="calls",
        ),
        _plan_step_observation(
            result,
            name="reused_cached_embeddings",
            field="reused_cached_embeddings",
            actions={"prepare_corpus_retrieval"},
            unit="vectors",
        ),
        _plan_step_observation(
            result,
            name="evidence_records_registered",
            field="evidence_records_registered",
            actions={"register_retrieval_evidence"},
            unit="records",
            basis="derived",
        ),
    )
    input_value = resources.input_tokens if token_applicable else None
    output_value = resources.output_tokens if token_applicable else None
    if not token_applicable:
        total = _metric(
            "total_tokens",
            None,
            unit="tokens",
            source="PlanExecutionResources",
            applicable=False,
        )
    elif input_value is not None and output_value is not None:
        total = _metric(
            "total_tokens",
            input_value + output_value,
            unit="tokens",
            source="PlanExecutionResources input/output",
            basis="derived",
        )
    else:
        known = (
            (input_value or 0) + (output_value or 0)
            if input_value is not None or output_value is not None
            else None
        )
        total = _partial_metric(
            "total_tokens",
            known,
            unit="tokens",
            source="PlanExecutionResources",
            source_records=("input_tokens", "output_tokens"),
        )
    return ResourceSummary(
        source_record_type="PlanExecutionResult",
        source_record_id=result.plan_id,
        metrics=(*metrics, total),
    )


def _session_investigation_metrics(session: ResearchSession) -> list[ResourceMetric]:
    investigation = session.investigation_result
    if investigation is None:
        return []
    resources = _mapping(investigation.resources)
    rows = tuple(
        dict(row)
        for row in (resources.get("model_call_records", ()) or ())
        if isinstance(row, Mapping)
    )
    calls = _int(resources.get("model_invocations"))
    actual_calls = _int(resources.get("actual_model_invocations"))
    metrics = [
        _metric(
            "investigation_model_invocation_attempts",
            calls,
            source="InvestigationResult.resources.model_invocations",
            basis="measured",
        ),
        _metric(
            "investigation_action_dispatches",
            _int(resources.get("production_actions")),
            source="InvestigationResult.resources.production_actions",
            basis="measured",
        ),
        _metric(
            "investigation_document_attempts",
            _int(resources.get("document_attempts")),
            source="InvestigationResult.resources.document_attempts",
            basis="measured",
        ),
        _token_metric(
            "investigation_input_tokens",
            _int(resources.get("actual_input_tokens")),
            rows,
            "input_tokens",
            actual_calls=actual_calls,
            source="InvestigationResult.resources.model_call_records",
            aggregate_source="InvestigationResult.resources.actual_input_tokens",
        ),
        _token_metric(
            "investigation_output_tokens",
            _int(resources.get("actual_output_tokens")),
            rows,
            "output_tokens",
            actual_calls=actual_calls,
            source="InvestigationResult.resources.model_call_records",
            aggregate_source="InvestigationResult.resources.actual_output_tokens",
        ),
    ]
    simulated_input = _reported_usage_metric(
        "investigation_simulated_input_tokens",
        rows,
        "input_tokens",
        execution="simulated",
        source="InvestigationResult.resources.model_call_records",
    )
    simulated_output = _reported_usage_metric(
        "investigation_simulated_output_tokens",
        rows,
        "output_tokens",
        execution="simulated",
        source="InvestigationResult.resources.model_call_records",
    )
    metrics.extend(
        (
            simulated_input,
            simulated_output,
            _combined_token_metric(
                "investigation_simulated_total_tokens",
                simulated_input,
                simulated_output,
                "InvestigationResult.resources.model_call_records",
            ),
        )
    )
    input_metric = next(
        item for item in metrics if item.name == "investigation_input_tokens"
    )
    output_metric = next(
        item for item in metrics if item.name == "investigation_output_tokens"
    )
    if input_metric.completeness == output_metric.completeness == "not_applicable":
        metrics.append(
            _metric(
                "investigation_total_tokens",
                None,
                unit="tokens",
                source="InvestigationResult.resources",
                applicable=False,
            )
        )
    elif input_metric.completeness == output_metric.completeness == "complete":
        metrics.append(
            _metric(
                "investigation_total_tokens",
                (input_metric.complete_total or 0)
                + (output_metric.complete_total or 0),
                unit="tokens",
                source="InvestigationResult.resources input/output",
                basis="derived",
            )
        )
    else:
        known = None
        if (
            input_metric.known_subtotal is not None
            or output_metric.known_subtotal is not None
        ):
            known = (input_metric.known_subtotal or 0) + (
                output_metric.known_subtotal or 0
            )
        metrics.append(
            _partial_metric(
                "investigation_total_tokens",
                known,
                unit="tokens",
                source="InvestigationResult.resources.model_call_records",
                source_records=("actual input/output token records",),
            )
        )
    metrics.extend(
        _outcome_counts(rows, calls, "InvestigationResult.resources.model_call_records")
    )
    return metrics


def summarise_research_session(
    session: ResearchSession,
    *,
    operation_history: Sequence[Mapping[str, object]] | None = None,
) -> ResourceSummary:
    """Summarise supplied session state and optional already-read operation rows."""
    metrics: list[ResourceMetric] = []
    if session.investigation_result is not None:
        metrics.extend(_session_investigation_metrics(session))
        outcome = _mapping(session.investigation_result.model_dump(mode="json"))
        metrics.extend(
            (
                _metric(
                    "registered_sources",
                    len(session.source_workspace.entries)
                    if session.source_workspace
                    else None,
                    source="ResearchSession.source_workspace.entries",
                    basis="derived",
                    applicable=session.source_workspace is not None,
                ),
                _metric(
                    "inspected_sources",
                    sum(
                        item.provider_inspected
                        for item in session.source_workspace.entries
                    )
                    if session.source_workspace
                    else None,
                    source="ResearchSession.source_workspace.entries.provider_inspected",
                    basis="derived",
                    applicable=session.source_workspace is not None,
                ),
                _metric(
                    "evidence_passages",
                    len(session.evidence_ledger.evidence)
                    if session.evidence_ledger
                    else None,
                    source="ResearchSession.evidence_ledger.evidence",
                    basis="derived",
                    applicable=session.evidence_ledger is not None,
                ),
                _metric(
                    "registered_claims",
                    len(session.evidence_ledger.claims)
                    if session.evidence_ledger
                    else None,
                    source="ResearchSession.evidence_ledger.claims",
                    basis="derived",
                    applicable=session.evidence_ledger is not None,
                ),
                _metric(
                    "numerical_operations",
                    _executed_numerical_operations(outcome),
                    source="InvestigationResult.initial_execution and execution_outcomes",
                    basis="derived",
                ),
            )
        )
    elif session.plan_execution is not None:
        plan_summary = summarise_plan_execution(session.plan_execution)
        metrics.extend(
            item
            for item in plan_summary.metrics
            if item.name not in {"physical_operation_attempts", "document_attempts"}
        )
        metrics.extend(
            (
                _metric(
                    "registered_sources",
                    len(session.source_workspace.entries)
                    if session.source_workspace
                    else None,
                    source="ResearchSession.source_workspace.entries",
                    basis="derived",
                    applicable=session.source_workspace is not None,
                ),
                _metric(
                    "inspected_sources",
                    sum(
                        item.provider_inspected
                        for item in session.source_workspace.entries
                    )
                    if session.source_workspace
                    else None,
                    source="ResearchSession.source_workspace.entries.provider_inspected",
                    basis="derived",
                    applicable=session.source_workspace is not None,
                ),
                _metric(
                    "evidence_passages",
                    len(session.evidence_ledger.evidence)
                    if session.evidence_ledger
                    else None,
                    source="ResearchSession.evidence_ledger.evidence",
                    basis="derived",
                    applicable=session.evidence_ledger is not None,
                ),
                _metric(
                    "registered_claims",
                    len(session.evidence_ledger.claims)
                    if session.evidence_ledger
                    else None,
                    source="ResearchSession.evidence_ledger.claims",
                    basis="derived",
                    applicable=session.evidence_ledger is not None,
                ),
            )
        )
    else:
        metrics.extend(
            _metric(
                name,
                None,
                source="ResearchSession: no committed result record",
                applicable=False,
            )
            for name in (
                "model_invocation_attempts",
                "action_dispatches",
                "numerical_operations",
                "registered_sources",
                "inspected_sources",
                "evidence_passages",
                "registered_claims",
            )
        )
    if session.synthesis is None:
        metrics.extend(
            _metric(
                name,
                None,
                source="ResearchSession.synthesis",
                unit="tokens" if name.endswith("tokens") else "count",
                applicable=False,
            )
            for name in (
                "synthesis_model_invocations",
                "synthesis_input_tokens",
                "synthesis_output_tokens",
                "synthesis_total_tokens",
            )
        )
    else:
        synthesis = session.synthesis
        metrics.append(
            _metric(
                "synthesis_model_invocations",
                synthesis.actual_model_invocations,
                source="SynthesisRunResult.actual_model_invocations",
                basis="measured",
            )
        )
        for name, value, source in (
            (
                "synthesis_input_tokens",
                synthesis.input_tokens,
                "SynthesisRunResult.input_tokens",
            ),
            (
                "synthesis_output_tokens",
                synthesis.output_tokens,
                "SynthesisRunResult.output_tokens",
            ),
        ):
            if synthesis.actual_model_invocations == 0:
                metrics.append(
                    _metric(name, None, unit="tokens", source=source, applicable=False)
                )
            elif value is None:
                metrics.append(
                    _partial_metric(
                        name,
                        None,
                        unit="tokens",
                        source=source,
                        source_records=("synthesis",),
                    )
                )
            else:
                metrics.append(
                    _metric(name, value, unit="tokens", source=source, basis="measured")
                )
        if synthesis.actual_model_invocations == 0:
            metrics.append(
                _metric(
                    "synthesis_total_tokens",
                    None,
                    unit="tokens",
                    source="SynthesisRunResult",
                    applicable=False,
                )
            )
        elif synthesis.input_tokens is not None and synthesis.output_tokens is not None:
            metrics.append(
                _metric(
                    "synthesis_total_tokens",
                    synthesis.input_tokens + synthesis.output_tokens,
                    unit="tokens",
                    source="SynthesisRunResult input/output",
                    basis="derived",
                )
            )
        else:
            known = (
                (synthesis.input_tokens or 0) + (synthesis.output_tokens or 0)
                if synthesis.input_tokens is not None
                or synthesis.output_tokens is not None
                else None
            )
            metrics.append(
                _partial_metric(
                    "synthesis_total_tokens",
                    known,
                    unit="tokens",
                    source="SynthesisRunResult.input/output_tokens",
                    source_records=("synthesis",),
                )
            )
    deterministic = session.deterministic_verification
    if deterministic is None:
        verification_mode = (
            session.configuration.verification_mode
            if session.configuration is not None
            else None
        )
        metrics.extend(
            _metric(
                name,
                None,
                source="ResearchSession.deterministic_verification",
                applicable=verification_mode == "none",
            )
            for name in (
                "deterministic_verification_checks",
                "deterministic_verification_supported",
                "deterministic_verification_other_outcomes",
            )
        )
    else:
        checks = deterministic.deterministic_checks
        metrics.extend(
            (
                _metric(
                    "deterministic_verification_checks",
                    len(checks),
                    source="DeterministicVerificationRunResult.deterministic_checks",
                    basis="derived",
                ),
                _metric(
                    "deterministic_verification_supported",
                    sum(item.status == "supported" for item in checks),
                    source="DeterministicVerificationRunResult.deterministic_checks",
                    basis="derived",
                ),
                _metric(
                    "deterministic_verification_other_outcomes",
                    sum(item.status != "supported" for item in checks),
                    source="DeterministicVerificationRunResult.deterministic_checks",
                    basis="derived",
                ),
            )
        )
    semantic = session.semantic_verification
    metrics.append(
        _metric(
            "semantic_verification_outcomes",
            len(semantic.outcomes) if semantic is not None else None,
            source="HybridVerificationRunResult.outcomes",
            basis="derived",
            applicable=(
                session.configuration is not None
                and session.configuration.verification_mode != "hybrid"
            ),
        )
    )
    workspace_counters = (
        _mapping(session.source_workspace.counters)
        if session.source_workspace is not None
        else {}
    )
    plan_resources_selected = (
        session.plan_execution is not None
        and session.investigation_result is None
        and session.plan_execution.resources.http_requests is not None
    )
    request_keys = (
        "search_http_requests",
        "inspection_http_requests",
        "document_http_requests",
    )
    known_requests = [
        _int(workspace_counters.get(key))
        for key in request_keys
        if key in workspace_counters
    ]
    request_metric = (
        _metric(
            "provider_requests",
            sum(value for value in known_requests if value is not None),
            unit="requests",
            source="ResearchSession.source_workspace.counters HTTP request counters",
            basis="derived",
        )
        if len(known_requests) == len(request_keys)
        else _partial_metric(
            "provider_requests",
            sum(value for value in known_requests if value is not None)
            if known_requests
            else None,
            unit="requests",
            source="ResearchSession.source_workspace.counters HTTP request counters",
            source_records=tuple(
                key for key in request_keys if key in workspace_counters
            ),
        )
        if session.source_workspace is not None
        else _metric(
            "provider_requests",
            None,
            unit="requests",
            source="ResearchSession.source_workspace",
            applicable=False,
        )
    )
    if not plan_resources_selected:
        metrics.append(request_metric)
    metrics.extend(
        (
            _metric(
                "document_attempts",
                _int(workspace_counters.get("document_attempts")),
                source="ResearchSession.source_workspace.counters.document_attempts",
                basis="derived",
                applicable=session.source_workspace is not None,
            ),
            _metric(
                "source_inspection_operations",
                _int(workspace_counters.get("inspections_requested")),
                source="ResearchSession.source_workspace.counters.inspections_requested",
                basis="derived",
                applicable=session.source_workspace is not None,
            ),
        )
    )
    history = session.intervention_history
    metrics.extend(
        (
            _metric(
                "intervention_decisions",
                len(history),
                source="ResearchSession.intervention_history",
                basis="derived",
            ),
            _metric(
                "pending_interventions",
                1 if session.pending_intervention else 0,
                source="ResearchSession.pending_intervention",
                basis="derived",
            ),
            _metric(
                "intervention_requests",
                len(history) + (1 if session.pending_intervention else 0),
                source="ResearchSession.intervention_history and pending_intervention",
                basis="derived",
            ),
        )
    )
    if operation_history is None:
        metrics.extend(
            _metric(name, None, source="OperationAttempt history not supplied")
            for name in (
                "logical_operations",
                "operation_attempt_records",
                "physical_operation_attempts",
                "completed_operation_outcomes",
                "unresolved_operation_attempts",
            )
        )
    else:
        unique: dict[str, Mapping[str, object]] = {}
        for index, row in enumerate(operation_history, 1):
            row_session = row.get("session_id")
            if row_session is not None and row_session != session.session_id:
                raise ValueError(
                    "operation history contains an attempt from a different session"
                )
            attempt_id = row.get("attempt_id")
            if isinstance(attempt_id, str):
                unique.setdefault(attempt_id, row)
            else:
                unique[f"projection-row:{index}"] = row
        rows = tuple(unique.values())
        logical = {
            str(row["logical_operation_id"])
            for row in rows
            if isinstance(row.get("logical_operation_id"), str)
        }
        dispatched = tuple(row for row in rows if row.get("dispatched_at") is not None)
        metrics.extend(
            (
                _metric(
                    "logical_operations",
                    len(logical),
                    source="OperationAttempt.logical_operation_id",
                    basis="derived",
                ),
                _metric(
                    "operation_attempt_records",
                    len(rows),
                    source="OperationAttempt.attempt_id",
                    basis="derived",
                ),
                _metric(
                    "physical_operation_attempts",
                    len(dispatched),
                    source="OperationAttempt.dispatched_at",
                    basis="derived",
                ),
                _metric(
                    "completed_operation_outcomes",
                    sum(row.get("terminal_kind") == "completed" for row in rows),
                    source="OperationAttempt.terminal_kind",
                    basis="derived",
                ),
                _metric(
                    "unresolved_operation_attempts",
                    sum(
                        row.get("dispatched_at") is not None
                        and row.get("terminal_kind") is None
                        for row in rows
                    ),
                    source="OperationAttempt.dispatched_at and terminal_kind",
                    basis="derived",
                ),
            )
        )
    action_rows: object = ()
    reuse_source = "ResearchSession: no action history"
    reuse_available = False
    if session.investigation_result is not None:
        action_rows = session.investigation_result.action_history
        reuse_source = "InvestigationResult.action_history and initial_execution.events"
        reuse_available = True
    elif session.plan_execution is not None:
        action_rows = session.plan_execution.history
        reuse_source = "PlanExecutionResult.history"
        reuse_available = True
    elif isinstance(session.progress.get("action_history"), (list, tuple)):
        action_rows = session.progress["action_history"]
        reuse_source = "ResearchSession.progress.action_history"
        reuse_available = True
    reused = (
        sum(
            _mapping(row).get("status") == "reused"
            or _mapping(row).get("event") == "completed_result_reused"
            for row in action_rows
        )
        if isinstance(action_rows, (list, tuple))
        else 0
    )
    if session.investigation_result is not None:
        initial = _mapping(session.investigation_result.initial_execution)
        initial_events = initial.get("events", ())
        if isinstance(initial_events, (list, tuple)):
            reused += sum(
                _mapping(row).get("stage") == "production_action"
                and _mapping(row).get("status") == "reused"
                for row in initial_events
            )
    metrics.append(
        _metric(
            "reused_completed_outcomes",
            reused if reuse_available else None,
            source=reuse_source,
            basis="derived",
        )
    )
    supplied = session.progress.get("resource_consumption", {})
    if isinstance(supplied, Mapping):
        for supplied_name, metric_name in (
            ("model_calls", "supplied_prior_model_invocations"),
            ("action_dispatches", "supplied_prior_action_dispatches"),
            ("document_attempts", "supplied_prior_document_attempts"),
        ):
            if supplied_name in supplied:
                metrics.append(
                    _metric(
                        metric_name,
                        _int(supplied.get(supplied_name)),
                        source=f"ResearchSession.progress.resource_consumption.{supplied_name}",
                        basis="supplied",
                    )
                )
    estimate = session.progress.get("proposed_resource_estimate")
    if isinstance(estimate, Mapping):
        for estimate_name, metric_name in (
            ("model_calls", "estimated_next_model_invocations"),
            ("action_dispatches", "estimated_next_action_dispatches"),
            ("document_attempts", "estimated_next_document_attempts"),
        ):
            if estimate_name in estimate:
                metrics.append(
                    _metric(
                        metric_name,
                        _int(estimate.get(estimate_name)),
                        source=f"ResearchSession.progress.proposed_resource_estimate.{estimate_name}",
                        basis="estimated",
                    )
                )
    return ResourceSummary(
        source_record_type="ResearchSession",
        source_record_id=session.session_id,
        metrics=tuple(metrics),
    )


def format_resource_summary(summary: ResourceSummary) -> str:
    """Render metric values and completeness without hiding unknown totals."""
    lines = [
        f"Resource summary {summary.source_record_type}:{summary.source_record_id}"
    ]
    for metric in summary.metrics:
        unit = f" {metric.unit}" if metric.unit else ""
        if metric.completeness == "complete":
            value = f"{metric.complete_total}{unit}"
        elif metric.completeness == "incomplete":
            value = f"known subtotal={metric.known_subtotal if metric.known_subtotal is not None else 'unknown'}{unit}; total=unknown"
        else:
            value = metric.completeness.replace("_", " ")
        lines.append(f"- {metric.name}: {value} ({metric.basis}; {metric.source})")
    return "\n".join(lines)
