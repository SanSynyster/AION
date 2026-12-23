"""Thin observation projections for existing production architecture results."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping

from aion.comparative_harness import ExecutionRecord, ExecutionStatus
from aion.evaluation.evaluators import (
    CitationObservation,
    EvidencePassageObservation,
    ExecutionObservations,
    ExecutionOutcome,
    OperationObservation,
    OperationStatus,
)
from aion.observability.contracts import ExecutionEvent, ExecutionTrace
from aion.observability.metrics import ResourceMetric, ResourceSummary
from aion.observability.projection import project_plan_execution, project_research_run
from aion.observability.timing import LatencyMetric, LatencySummary
from aion.planned_research import PlannedResearchResult
from aion.research_run import ResearchRunResult
from aion.retrieval.document_fetch import sanitize_url


class ProductionHarnessAdapter:
    """Bridge the established A/B/C production harnesses to the 113D runner.

    ``case_categories`` contains task routing labels only; evaluator references
    and criterion specifications are never passed to an architecture.
    """

    def __init__(
        self,
        architecture_id: str,
        execute_record,
        case_categories,
        questions=None,
        *,
        require_case_category: bool = False,
    ):
        self.architecture_id = architecture_id
        self.execution_configuration_id = f"{architecture_id}-deterministic-fixture-v1"
        self._execute_record = execute_record
        self._case_categories = dict(case_categories)
        self._question_ids = {
            question: case_id for case_id, question in (questions or {}).items()
        }
        self._require_case_category = require_case_category
        if require_case_category and not self._case_categories:
            raise ValueError("category-routed adapter requires case categories")
        if require_case_category and not self._question_ids:
            raise ValueError(
                "category-routed adapter requires case_id-to-question mapping"
            )
        if require_case_category and len(self._question_ids) != len(questions or {}):
            raise ValueError(
                "category-routed adapter requires unique question text for case routing"
            )
        if require_case_category and set(self._question_ids.values()) != set(
            self._case_categories
        ):
            raise ValueError(
                "category-routed adapter requires matching case categories and questions"
            )

    def execute(self, runtime_input, execution_configuration, dependencies):
        from aion.comparative_benchmark import ModelFacingInput
        from aion.evaluation.runner import AdapterExecution, CapturedExecutionStatus

        case_id = self._question_ids.get(runtime_input.question, "")
        category = self._case_categories.get(case_id)
        if self._require_case_category and (not case_id or category is None):
            raise ValueError(
                "runtime question has no configured case/category; refusing fallback routing"
            )
        source_input = ModelFacingInput(
            question=runtime_input.question,
            supplied_source_references=list(runtime_input.source_references),
            retrieval_applicable=runtime_input.retrieval_applicable is not False,
        )
        record = self._execute_record(case_id, source_input, category)
        observations, trace, _, _ = observations_from_legacy_record(record)
        status = {
            ExecutionStatus.COMPLETED: CapturedExecutionStatus.COMPLETED,
            ExecutionStatus.SETUP_FAILURE: CapturedExecutionStatus.SETUP_FAILURE,
            ExecutionStatus.MODEL_FAILURE: CapturedExecutionStatus.EXECUTION_FAILURE,
            ExecutionStatus.PROVIDER_FAILURE: CapturedExecutionStatus.EXECUTION_FAILURE,
            ExecutionStatus.CAPTURE_FAILURE: CapturedExecutionStatus.EXECUTION_FAILURE,
            ExecutionStatus.SERIALIZATION_FAILURE: CapturedExecutionStatus.EXECUTION_FAILURE,
            ExecutionStatus.INTERRUPTED: CapturedExecutionStatus.INTERRUPTED,
            ExecutionStatus.UNAVAILABLE: CapturedExecutionStatus.UNSUPPORTED,
            ExecutionStatus.NOT_EXECUTED: CapturedExecutionStatus.UNSUPPORTED,
            ExecutionStatus.SCHEDULED: CapturedExecutionStatus.PARTIAL,
            ExecutionStatus.STARTED: CapturedExecutionStatus.PARTIAL,
        }.get(record.status, CapturedExecutionStatus.EXECUTION_FAILURE)
        return AdapterExecution(
            status=status,
            observations=observations,
            trace=trace,
            diagnostic_code=(
                record.status.value
                if status != CapturedExecutionStatus.COMPLETED
                else None
            ),
        )


def _stable_id(prefix: str, source: str, index: int = 0) -> str:
    digest = hashlib.sha256(f"{source}\0{index}".encode()).hexdigest()[:24]
    return f"{prefix}:{digest}"


def _status(value: object) -> OperationStatus:
    return {
        "succeeded": OperationStatus.COMPLETED,
        "success": OperationStatus.COMPLETED,
        "completed": OperationStatus.COMPLETED,
        "failed": OperationStatus.FAILED,
        "error": OperationStatus.FAILED,
        "rejected": OperationStatus.REJECTED,
        "blocked": OperationStatus.REJECTED,
        "pending_continuation": OperationStatus.PENDING,
        "unresolved": OperationStatus.UNRESOLVED,
    }.get(str(value).casefold(), OperationStatus.UNKNOWN)


def _outcome(status: ExecutionStatus) -> ExecutionOutcome:
    if status == ExecutionStatus.COMPLETED:
        return ExecutionOutcome.SUCCEEDED
    if status in {
        ExecutionStatus.SETUP_FAILURE,
        ExecutionStatus.MODEL_FAILURE,
        ExecutionStatus.PROVIDER_FAILURE,
        ExecutionStatus.CAPTURE_FAILURE,
        ExecutionStatus.SERIALIZATION_FAILURE,
    }:
        return ExecutionOutcome.FAILED
    if status == ExecutionStatus.INTERRUPTED:
        return ExecutionOutcome.INTERRUPTED
    return ExecutionOutcome.UNKNOWN


def _legacy_resource_summary(record: ExecutionRecord) -> ResourceSummary:
    resources = record.resources
    metrics: list[ResourceMetric] = []
    for name, unit in (
        ("actual_model_calls", "count"),
        ("simulated_model_calls", "count"),
        ("provider_operations", "count"),
        ("input_tokens", "tokens"),
        ("output_tokens", "tokens"),
        ("total_tokens", "tokens"),
    ):
        value = resources.get(name)
        known = (
            value
            if isinstance(value, (int, float)) and not isinstance(value, bool)
            else None
        )
        if name in {
            "input_tokens",
            "output_tokens",
            "total_tokens",
        } and not resources.get("usage_complete", False):
            metrics.append(
                ResourceMetric(
                    name=name,
                    unit=unit,
                    known_subtotal=known,
                    completeness="incomplete" if known is not None else "unavailable",
                    basis="supplied" if known is not None else "unknown",
                    source="historical comparative ExecutionRecord fixture fields",
                    source_records=(record.record_id,),
                )
            )
            continue
        completeness = "complete" if known is not None else "unavailable"
        metrics.append(
            ResourceMetric(
                name=name,
                unit=unit,
                known_subtotal=known,
                complete_total=known if known is not None else None,
                completeness=completeness,
                basis="supplied" if known is not None else "unknown",
                source="comparative ExecutionRecord.resources",
                source_records=(record.record_id,),
            )
        )
    return ResourceSummary(
        source_record_type="ExecutionRecord",
        source_record_id=record.record_id,
        metrics=tuple(metrics),
    )


def _legacy_latency_summary(record: ExecutionRecord) -> LatencySummary:
    invocation = record.resources.get("model_invocation_elapsed_seconds")
    return LatencySummary(
        source_record_type="ExecutionRecord",
        source_record_id=record.record_id,
        metrics=(
            LatencyMetric(
                name="architecture_elapsed",
                scope="end_to_end_elapsed",
                known_subtotal=record.elapsed_seconds,
                complete_total=record.elapsed_seconds,
                completeness="complete",
                basis="measured",
                source="local caller-observed adapter boundary; scripted dependencies",
                source_records=(record.record_id,),
            ),
            LatencyMetric(
                name="model_invocation_wait",
                scope="caller_observed_invocation",
                known_subtotal=invocation
                if isinstance(invocation, (int, float))
                else None,
                complete_total=invocation
                if isinstance(invocation, (int, float))
                else None,
                completeness="complete"
                if isinstance(invocation, (int, float))
                else "unavailable",
                basis="measured" if isinstance(invocation, (int, float)) else "unknown",
                source="local scripted model call; not provider inference latency",
                source_records=(record.record_id,),
            ),
        ),
    )


def _aggregate_token_metric(
    name: str, components: tuple[ResourceMetric, ...]
) -> ResourceMetric:
    relevant = tuple(
        item for item in components if item.completeness != "not_applicable"
    )
    source_records = tuple(
        dict.fromkeys(record for item in relevant for record in item.source_records)
    )
    if not relevant:
        return ResourceMetric(
            name=name,
            unit="tokens",
            completeness="not_applicable",
            basis="unknown",
            source="no model invocation in applicable architecture components",
            source_records=source_records,
        )
    known = [
        item.known_subtotal for item in relevant if item.known_subtotal is not None
    ]
    complete = all(item.completeness == "complete" for item in relevant)
    subtotal = sum(known) if known else None
    if complete:
        return ResourceMetric(
            name=name,
            unit="tokens",
            known_subtotal=subtotal,
            complete_total=subtotal,
            completeness="complete",
            basis="derived",
            source="classification/planning/compilation, plan actions and synthesis; component metrics retained separately",
            source_records=source_records,
        )
    return ResourceMetric(
        name=name,
        unit="tokens",
        known_subtotal=subtotal,
        completeness="incomplete" if known else "unavailable",
        basis="derived" if known else "unknown",
        source="classification/planning/compilation, plan actions and synthesis; component metrics retained separately",
        source_records=source_records,
    )


def observations_from_legacy_record(
    record: ExecutionRecord,
) -> tuple[ExecutionObservations, ExecutionTrace, ResourceSummary, LatencySummary]:
    """Adapt an existing A/B/C harness record without inventing call history."""
    trace_id = record.run_id
    root_id = _stable_id("projection", record.record_id)
    root = ExecutionEvent(
        event_id=root_id,
        trace_id=trace_id,
        kind="research_execution",
        name=f"architecture {record.architecture_id}",
        provenance="reconstructed",
        source_record_type="ExecutionRecord",
        source_record_id=record.record_id,
        status=(
            "succeeded" if record.status == ExecutionStatus.COMPLETED else "failed"
        ),
        duration_seconds=record.elapsed_seconds,
    )
    events = [root]
    operations: list[OperationObservation] = []
    logical_event_ids = {
        str(row.get("logical_operation_id")): _stable_id(
            "projection", record.record_id, index + 1
        )
        for index, row in enumerate(record.execution_records)
        if isinstance(row, Mapping) and row.get("logical_operation_id") is not None
    }
    inspected: set[str] = set()
    read_records: list[str] = []
    for index, row in enumerate(record.execution_records):
        if not isinstance(row, Mapping):
            continue
        operation = row.get("operation") or row.get("action")
        if not isinstance(operation, str):
            continue
        outcome = row.get("status", row.get("outcome", "completed"))
        event_id = _stable_id("projection", record.record_id, index + 1)
        event_kind = (
            "source_inspection"
            if "inspect" in operation
            else "document_reading"
            if "read" in operation or "section" in operation
            else "retrieval"
            if "search" in operation or "retrieve" in operation
            else "numerical_execution"
            if "calculate" in operation
            else "tool_action"
        )
        events.append(
            ExecutionEvent(
                event_id=event_id,
                trace_id=trace_id,
                kind=event_kind,
                name=operation,
                provenance="reconstructed",
                parent_event_id=root_id,
                parent_state="known",
                source_record_type="ExecutionRecord.execution_records",
                source_record_id=record.record_id,
                status="succeeded"
                if _status(outcome) == OperationStatus.COMPLETED
                else "failed",
                sequence=index,
                ordering_scope=f"{record.record_id}:recorded_execution_records",
            )
        )
        operations.append(
            OperationObservation(
                operation_id=event_id,
                operation=operation,
                status=_status(outcome),
                arguments=row.get("arguments")
                if isinstance(row.get("arguments"), dict)
                else None,
                result=row.get("result"),
                source_record_id=record.record_id,
                dependency_record_ids=tuple(
                    logical_event_ids.get(str(item), str(item))
                    for item in row.get("dependency_record_ids", ())
                ),
                used_dependency_result=(
                    bool(row.get("dependency_record_ids"))
                    if "dependency_record_ids" in row
                    else None
                ),
                logical_operation_id=row.get("logical_operation_id"),
                physical_attempt_id=row.get("physical_attempt_id"),
                physically_dispatched=True,
            )
        )
        source_id = row.get("source_id")
        if isinstance(source_id, str) and "inspect" in operation:
            inspected.add(source_id)
        if "read" in operation or "section" in operation:
            read_records.append(event_id)
    for index, evidence in enumerate(record.evidence):
        events.append(
            ExecutionEvent(
                event_id=_stable_id("evidence", record.record_id, index),
                trace_id=trace_id,
                kind="evidence_registration",
                name="registered evidence",
                provenance="reconstructed",
                parent_event_id=root_id,
                parent_state="known",
                source_record_type="CapturedEvidence",
                source_record_id=evidence.evidence_id,
                status="succeeded",
            )
        )
    trace = ExecutionTrace(
        trace_id=trace_id, execution_id=record.run_id, events=tuple(events)
    )
    evidence_passages_list = []
    remaining_evidence_characters = 12000
    for item in record.evidence[:12]:
        if not item.text or remaining_evidence_characters <= 0:
            continue
        captured_text = item.text[: min(1200, remaining_evidence_characters)]
        evidence_passages_list.append(
            EvidencePassageObservation(
                evidence_id=item.evidence_id,
                source_id=item.source_id,
                source_reference=sanitize_url(item.url) if item.url else None,
                source_title=item.title,
                locator=item.locator,
                acquisition_method="legacy_captured_evidence",
                presented_to_model=item.supplied_to_model,
                text=captured_text,
                truncated_in_capture=item.truncated
                or len(captured_text) < len(item.text),
                source_record_id=record.record_id,
            )
        )
        remaining_evidence_characters -= len(captured_text)
    evidence_passages = tuple(evidence_passages_list)
    observation = ExecutionObservations(
        architecture_id=record.architecture_id,
        execution_reference=record.run_id,
        execution_outcome=_outcome(record.status),
        answer=record.response,
        operation_observations=tuple(operations),
        operation_history_complete=True,
        evidence_ids=tuple(item.evidence_id for item in record.evidence),
        evidence_passages=evidence_passages,
        evidence_source_ids=tuple(
            sorted({item.source_id for item in record.evidence if item.source_id})
        ),
        inspected_source_ids=tuple(sorted(inspected)),
        document_read_record_ids=tuple(read_records),
        authoritative_record_ids=(record.record_id,),
        resource_summary=_legacy_resource_summary(record),
        latency_summary=_legacy_latency_summary(record),
    )
    return observation, trace, observation.resource_summary, observation.latency_summary  # type: ignore[return-value]


def observations_from_research_result(
    result: ResearchRunResult,
) -> tuple[ExecutionObservations, ExecutionTrace, ResourceSummary, LatencySummary]:
    trace = project_research_run(result)
    operations = tuple(
        OperationObservation(
            operation_id=event.event_id,
            operation=event.name or event.kind,
            operation_kind=event.kind,
            status=_status(event.status),
            source_record_id=event.source_record_id,
            logical_operation_id=event.logical_operation_id,
            physical_attempt_id=event.attempt_id,
            physically_dispatched=(
                event.kind
                in {
                    "retrieval",
                    "source_inspection",
                    "document_reading",
                    "numerical_execution",
                    "tool_action",
                }
            ),
            evidence_ids=event.related_record_ids
            if event.kind == "evidence_registration"
            else (),
            source_ids=event.related_record_ids
            if event.kind in {"retrieval", "source_inspection"}
            else (),
            document_read=True if event.kind == "document_reading" else None,
        )
        for event in trace.events
        if event.kind
        in {
            "retrieval",
            "source_inspection",
            "document_reading",
            "numerical_execution",
            "tool_action",
        }
    )
    outcome = (
        ExecutionOutcome.UNCERTAIN
        if any(event.execution_outcome_uncertain for event in trace.events)
        else ExecutionOutcome.FAILED
        if result.failure_diagnostics
        else ExecutionOutcome.SUCCEEDED
    )
    ledger_rows = (
        (result.investigation_outcome or {})
        .get("evidence_ledger", {})
        .get("evidence", ())
    )
    passages = []
    for row in ledger_rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("text"), str):
            continue
        passage = row.get("passage")
        if not isinstance(passage, Mapping) or not isinstance(
            row.get("evidence_id"), str
        ):
            continue
        source_url = passage.get("source_location_url")
        captured_text = row["text"][
            : min(1200, 12000 - sum(len(item.text) for item in passages))
        ]
        if not captured_text:
            break
        passages.append(
            EvidencePassageObservation(
                evidence_id=row["evidence_id"],
                source_id=passage.get("source_id")
                if isinstance(passage.get("source_id"), str)
                else None,
                source_reference=sanitize_url(source_url)
                if isinstance(source_url, str)
                else None,
                locator=(
                    f"page {passage['page_number']}"
                    if isinstance(passage.get("page_number"), int)
                    else passage.get("section_id")
                    if isinstance(passage.get("section_id"), str)
                    else None
                ),
                acquisition_method=row.get("acquisition_method")
                if isinstance(row.get("acquisition_method"), str)
                else None,
                presented_to_model=row.get("presented_to_model")
                if isinstance(row.get("presented_to_model"), bool)
                else None,
                text=captured_text,
                truncated_in_capture=bool(row.get("section_was_truncated"))
                or len(captured_text) < len(row["text"]),
                source_record_id=result.run_id,
            )
        )
        if len(passages) == 12:
            break
    citations = tuple(
        CitationObservation(
            citation_ref=str(item.number),
            resolved_evidence_id=item.evidence_id,
            source_id=item.source_id,
            resolved_source_id=item.source_id,
            source_record_id=result.run_id,
        )
        for item in (
            result.grounded_response.citations if result.grounded_response else ()
        )
    )
    citation_refs: dict[str, list[str]] = {}
    for citation in citations:
        if citation.resolved_evidence_id:
            citation_refs.setdefault(citation.resolved_evidence_id, []).append(
                citation.citation_ref
            )
    passages = [
        item.model_copy(
            update={
                "citation_references": tuple(citation_refs.get(item.evidence_id, ()))
            }
        )
        for item in passages
    ]
    obs = ExecutionObservations(
        architecture_id="C",
        execution_reference=result.run_id,
        execution_outcome=outcome,
        answer=result.rendered_markdown,
        operation_observations=operations,
        operation_history_complete=(
            True if result.response_path == "direct_conceptual" else None
        ),
        evidence_ids=tuple(
            row["evidence_id"]
            for row in (result.investigation_outcome or {})
            .get("evidence_ledger", {})
            .get("evidence", ())
            if isinstance(row, Mapping) and isinstance(row.get("evidence_id"), str)
        ),
        evidence_source_ids=tuple(
            sorted({row.source_id for row in result.grounded_response.citations})
        )
        if result.grounded_response
        else None,
        evidence_passages=tuple(passages),
        citations=citations if result.grounded_response else None,
        inspected_source_ids=tuple(
            sorted(
                {
                    source
                    for op in operations
                    if op.operation_kind == "source_inspection"
                    for source in op.source_ids
                }
            )
        ),
        document_read_record_ids=tuple(
            op.operation_id for op in operations if op.document_read
        ),
        authoritative_record_ids=(result.run_id,),
        resource_summary=None,
        latency_summary=None,
    )
    from aion.observability.metrics import summarise_research_run
    from aion.observability.timing import summarise_research_latency

    resource = summarise_research_run(result)
    latency = summarise_research_latency(result)
    return (
        obs.model_copy(
            update={"resource_summary": resource, "latency_summary": latency}
        ),
        trace,
        resource,
        latency,
    )


def observations_from_plan_result(
    result: PlannedResearchResult,
    *,
    synthesis=None,
    candidate_answer: str | None = None,
) -> tuple[ExecutionObservations, ExecutionTrace, ResourceSummary, LatencySummary]:
    if result.execution is None:
        raise ValueError("planned research result has no production execution")
    execution = result.execution.execution
    trace = project_plan_execution(
        execution,
        plan=result.compilation.validated_plan if result.compilation else None,
    )
    output = {item.step_id: item.numerical_value for item in execution.output_summaries}
    steps = {
        item.step_id: item
        for item in (
            result.compilation.validated_plan.steps
            if result.compilation and result.compilation.validated_plan
            else ()
        )
    }
    resolved_by_consumer: dict[str, list[str]] = {}
    for use in execution.resolved_reference_uses:
        consumer = next(
            (
                step.step_id
                for step in (
                    result.compilation.validated_plan.steps
                    if result.compilation and result.compilation.validated_plan
                    else ()
                )
                if use.producer_step_id in step.dependencies
            ),
            None,
        )
        if consumer:
            resolved_by_consumer.setdefault(consumer, []).append(use.producer_step_id)
    operations = tuple(
        OperationObservation(
            operation_id=f"{execution.run_id}:{step.step_id}",
            operation=step.action,
            status=_status(
                next(
                    (
                        r.status
                        for r in execution.step_results
                        if r.step_id == step.step_id
                    ),
                    "unknown",
                )
            ),
            arguments=step.inputs.model_dump(mode="json"),
            result=output.get(step.step_id),
            source_record_id=execution.run_id,
            dependency_record_ids=tuple(resolved_by_consumer.get(step.step_id, ())),
            used_dependency_result=True
            if resolved_by_consumer.get(step.step_id)
            else None,
            logical_operation_id=step.step_id,
            physically_dispatched=step.step_id in execution.dispatch_order,
        )
        for step in steps.values()
    )
    from aion.observability.metrics import summarise_plan_execution
    from aion.observability.timing import summarise_plan_latency

    resource = summarise_plan_execution(execution)
    latency = summarise_plan_latency(execution)
    stage_names = (
        "classification",
        "high_level_planning",
        "compilation",
        "direct_answer",
    )
    stage_counts = tuple(result.stage_invocations.get(name) for name in stage_names)
    known_stage_calls = sum(value for value in stage_counts if value is not None)
    stage_calls_complete = all(value is not None for value in stage_counts)
    plan_calls = resource.metric("model_invocation_attempts")
    aggregate_calls_known = known_stage_calls + (plan_calls.known_subtotal or 0)
    synthesis_calls = (
        synthesis.actual_model_invocations if synthesis is not None else None
    )
    aggregate_calls_complete = (
        stage_calls_complete
        and plan_calls.completeness == "complete"
        and synthesis_calls is not None
    )
    aggregate_calls_known += synthesis_calls or 0
    stage_tokens: list[ResourceMetric] = []
    for token_name, token_values in (
        ("planning_stage_input_tokens", result.stage_input_tokens),
        ("planning_stage_output_tokens", result.stage_output_tokens),
    ):
        relevant = [
            token_values.get(name)
            for name, calls in zip(stage_names, stage_counts, strict=True)
            if calls is None or calls > 0
        ]
        known = [value for value in relevant if value is not None]
        if not relevant:
            stage_tokens.append(
                ResourceMetric(
                    name=token_name,
                    unit="tokens",
                    completeness="not_applicable",
                    basis="unknown",
                    source="PlannedResearchResult model stage records",
                    source_records=(result.run_id,),
                )
            )
        else:
            complete = len(known) == len(relevant)
            stage_tokens.append(
                ResourceMetric(
                    name=token_name,
                    unit="tokens",
                    known_subtotal=sum(known) if known else None,
                    complete_total=sum(known) if complete else None,
                    completeness="complete" if complete else "incomplete",
                    basis="derived",
                    source="PlannedResearchResult per-stage token observations",
                    source_records=(result.run_id,),
                )
            )
    stage_tokens.append(
        _aggregate_token_metric("planning_stage_total_tokens", tuple(stage_tokens))
    )
    plan_token_metrics = tuple(
        metric.model_copy(update={"name": f"plan_action_{metric.name}"})
        for metric in resource.metrics
        if metric.name in {"input_tokens", "output_tokens", "total_tokens"}
    )
    stage_tokens_by_name = {metric.name: metric for metric in stage_tokens}
    plan_tokens_by_name = {metric.name: metric for metric in plan_token_metrics}
    # Synthesis components are added below, then the three architecture totals
    # are appended once to avoid counting both aggregate and component rows.
    base_metrics = tuple(
        metric
        for metric in resource.metrics
        if metric.name
        not in {
            "model_invocation_attempts",
            "input_tokens",
            "output_tokens",
            "total_tokens",
        }
    )
    resource = resource.model_copy(
        update={
            "metrics": (
                *base_metrics,
                plan_calls.model_copy(
                    update={"name": "plan_action_model_invocation_attempts"}
                ),
                ResourceMetric(
                    name="planning_stage_model_invocation_attempts",
                    unit="count",
                    known_subtotal=known_stage_calls,
                    complete_total=known_stage_calls if stage_calls_complete else None,
                    completeness="complete" if stage_calls_complete else "incomplete",
                    basis="derived",
                    source="PlannedResearchResult.stage_invocations",
                    source_records=(result.run_id,),
                ),
                ResourceMetric(
                    name="model_invocation_attempts",
                    unit="count",
                    known_subtotal=aggregate_calls_known,
                    complete_total=aggregate_calls_known
                    if aggregate_calls_complete
                    else None,
                    completeness="complete"
                    if aggregate_calls_complete
                    else "incomplete",
                    basis="derived",
                    source="plan actions + planned stages + synthesis, without parent/child duplication",
                    source_records=(result.run_id, execution.run_id),
                ),
                *stage_tokens,
                *plan_token_metrics,
            )
        }
    )
    if synthesis is not None:
        extra_resources = (
            ResourceMetric(
                name="synthesis_model_invocation_attempts",
                unit="count",
                known_subtotal=synthesis.actual_model_invocations,
                complete_total=synthesis.actual_model_invocations,
                completeness="complete",
                basis="measured",
                source="SynthesisRunResult.actual_model_invocations",
                source_records=(result.run_id,),
            ),
            ResourceMetric(
                name="synthesis_input_tokens",
                unit="tokens",
                known_subtotal=synthesis.input_tokens,
                complete_total=synthesis.input_tokens
                if synthesis.input_tokens is not None
                else None,
                completeness="complete"
                if synthesis.input_tokens is not None
                else "incomplete"
                if synthesis.actual_model_invocations > 0
                else "not_applicable",
                basis="measured" if synthesis.input_tokens is not None else "unknown",
                source="SynthesisRunResult.input_tokens",
                source_records=(result.run_id,),
            ),
            ResourceMetric(
                name="synthesis_output_tokens",
                unit="tokens",
                known_subtotal=synthesis.output_tokens,
                complete_total=synthesis.output_tokens
                if synthesis.output_tokens is not None
                else None,
                completeness="complete"
                if synthesis.output_tokens is not None
                else "incomplete"
                if synthesis.actual_model_invocations > 0
                else "not_applicable",
                basis="measured" if synthesis.output_tokens is not None else "unknown",
                source="SynthesisRunResult.output_tokens",
                source_records=(result.run_id,),
            ),
        )
        extra_resources = (
            *extra_resources,
            _aggregate_token_metric(
                "synthesis_total_tokens",
                tuple(
                    metric
                    for metric in extra_resources
                    if metric.name
                    in {"synthesis_input_tokens", "synthesis_output_tokens"}
                ),
            ),
        )
        synthesis_tokens_by_name = {metric.name: metric for metric in extra_resources}
        all_tokens = {
            "input_tokens": (
                stage_tokens_by_name["planning_stage_input_tokens"],
                plan_tokens_by_name.get("plan_action_input_tokens"),
                synthesis_tokens_by_name.get("synthesis_input_tokens"),
            ),
            "output_tokens": (
                stage_tokens_by_name["planning_stage_output_tokens"],
                plan_tokens_by_name.get("plan_action_output_tokens"),
                synthesis_tokens_by_name.get("synthesis_output_tokens"),
            ),
            "total_tokens": (
                stage_tokens_by_name["planning_stage_total_tokens"],
                plan_tokens_by_name.get("plan_action_total_tokens"),
                synthesis_tokens_by_name.get("synthesis_total_tokens"),
            ),
        }
        extra_resources = (
            *extra_resources,
            *(
                _aggregate_token_metric(
                    name, tuple(item for item in values if item is not None)
                )
                for name, values in all_tokens.items()
            ),
        )
        resource = resource.model_copy(
            update={
                "source_record_type": "PlannedResearchResult+SynthesisRunResult",
                "metrics": (*resource.metrics, *extra_resources),
            }
        )
        latency = latency.model_copy(
            update={
                "source_record_type": "PlannedResearchResult+SynthesisRunResult",
                "metrics": (
                    *latency.metrics,
                    LatencyMetric(
                        name="synthesis_caller_wait",
                        scope="caller_observed_invocation",
                        known_subtotal=synthesis.elapsed_ms / 1000,
                        complete_total=synthesis.elapsed_ms / 1000,
                        completeness="complete",
                        basis="measured",
                        source="SynthesisRunResult.elapsed_ms; local deterministic fixture if scripted",
                        source_records=(result.run_id,),
                    ),
                    LatencyMetric(
                        name="workflow_end_to_end_elapsed",
                        scope="end_to_end_elapsed",
                        known_subtotal=result.end_to_end_elapsed_ms / 1000,
                        complete_total=result.end_to_end_elapsed_ms / 1000,
                        completeness="complete",
                        basis="measured",
                        source="PlannedResearchResult.end_to_end_elapsed_ms",
                        source_records=(result.run_id,),
                    ),
                ),
            }
        )
    else:
        unavailable_synthesis = tuple(
            ResourceMetric(
                name=name,
                unit="tokens",
                completeness="unavailable",
                basis="unknown",
                source="SynthesisRunResult was not supplied to projection",
                source_records=(result.run_id,),
            )
            for name in (
                "synthesis_input_tokens",
                "synthesis_output_tokens",
                "synthesis_total_tokens",
            )
        )
        synthesis_tokens_by_name = {
            metric.name: metric for metric in unavailable_synthesis
        }
        resource = resource.model_copy(
            update={
                "metrics": (
                    *resource.metrics,
                    *unavailable_synthesis,
                    _aggregate_token_metric(
                        "input_tokens",
                        tuple(
                            item
                            for item in (
                                stage_tokens_by_name["planning_stage_input_tokens"],
                                plan_tokens_by_name.get("plan_action_input_tokens"),
                                synthesis_tokens_by_name["synthesis_input_tokens"],
                            )
                            if item is not None
                        ),
                    ),
                    _aggregate_token_metric(
                        "output_tokens",
                        tuple(
                            item
                            for item in (
                                stage_tokens_by_name["planning_stage_output_tokens"],
                                plan_tokens_by_name.get("plan_action_output_tokens"),
                                synthesis_tokens_by_name["synthesis_output_tokens"],
                            )
                            if item is not None
                        ),
                    ),
                    _aggregate_token_metric(
                        "total_tokens",
                        tuple(
                            item
                            for item in (
                                stage_tokens_by_name["planning_stage_total_tokens"],
                                plan_tokens_by_name.get("plan_action_total_tokens"),
                                synthesis_tokens_by_name["synthesis_total_tokens"],
                            )
                            if item is not None
                        ),
                    ),
                )
            }
        )
    citations = tuple(
        CitationObservation(
            citation_ref=str(citation.number),
            resolved_evidence_id=citation.evidence_id,
            source_id=citation.source_id,
            resolved_source_id=citation.source_id,
            source_record_id=result.run_id,
        )
        for citation in (
            synthesis.response.citations if synthesis and synthesis.response else ()
        )
    )
    citation_refs: dict[str, list[str]] = {}
    for citation in citations:
        if citation.resolved_evidence_id:
            citation_refs.setdefault(citation.resolved_evidence_id, []).append(
                citation.citation_ref
            )
    evidence_passages_list = []
    remaining_evidence_characters = 12000
    for item in result.evidence_ledger.evidence[:12]:
        if not item.text or remaining_evidence_characters <= 0:
            continue
        captured_text = item.text[: min(1200, remaining_evidence_characters)]
        evidence_passages_list.append(
            EvidencePassageObservation(
                evidence_id=item.evidence_id,
                source_id=item.passage.source_id,
                source_reference=(
                    sanitize_url(item.passage.source_location_url)
                    if item.passage.source_location_url
                    else None
                ),
                locator=(
                    f"page {item.passage.page_number}"
                    if item.passage.page_number
                    else item.passage.section_id
                ),
                acquisition_method=item.acquisition_method,
                presented_to_model=item.presented_to_model,
                text=captured_text,
                truncated_in_capture=item.section_was_truncated
                or len(captured_text) < len(item.text),
                citation_references=tuple(citation_refs.get(item.evidence_id, ())),
                source_record_id=execution.run_id,
            )
        )
        remaining_evidence_characters -= len(captured_text)
    evidence_passages = tuple(evidence_passages_list)
    observation = ExecutionObservations(
        architecture_id="C",
        execution_reference=result.run_id,
        execution_outcome=(
            ExecutionOutcome.SUCCEEDED
            if result.status in {"executed", "direct_completed"}
            else ExecutionOutcome.FAILED
        ),
        answer=candidate_answer
        if candidate_answer is not None
        else result.direct_answer,
        operation_observations=operations,
        operation_history_complete=result.status == "executed",
        citations=citations,
        evidence_ids=tuple(
            item.evidence_id for item in result.evidence_ledger.evidence
        ),
        evidence_source_ids=tuple(
            sorted({item.passage.source_id for item in result.evidence_ledger.evidence})
        ),
        evidence_passages=evidence_passages,
        authoritative_record_ids=(result.run_id, execution.run_id),
        resource_summary=resource,
        latency_summary=latency,
    )
    return observation, trace, resource, latency
