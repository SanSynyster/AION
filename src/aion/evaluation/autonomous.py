"""Production-backed autonomous research adapter for original task questions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from aion.evaluation.budget import make_budgeted_http_client
from aion.evaluation.evaluators import ExecutionObservations, ExecutionOutcome
from aion.evaluation.production_adapters import observations_from_plan_result
from aion.evaluation.runner import AdapterExecution, CapturedExecutionStatus
from aion.observability.contracts import ExecutionEvent, ExecutionTrace
from aion.observability.metrics import ResourceMetric, ResourceSummary
from aion.observability.timing import LatencyMetric, LatencySummary
from aion.plan_executor import PlanExecutionBudget
from aion.planned_research import PlannedResearchRuntime
from aion.synthesis import render_markdown, synthesize


class BudgetedStructuredModel:
    """Minimal model facade guarding structured tool-claim generation calls."""

    def __init__(self, model, budget):
        self.model = model
        self.budget = budget
        self.model_name = getattr(model, "model_name", None)
        self.model_id = getattr(model, "model_id", None)

    def with_structured_output(self, *args, **kwargs):
        runnable = self.model.with_structured_output(*args, **kwargs)
        from langchain_core.runnables import RunnableLambda

        return RunnableLambda(
            lambda value, config=None: self.budget.invoke_model(
                lambda: runnable.invoke(value, config=config)
            )
        )


def guarded_research_dependencies(budget):
    """Build existing providers/inspectors over one counted HTTP boundary.

    The caller owns and must close the returned HTTP client. OpenAlex is
    deliberately keyless even when ambient environment configuration exists.
    """
    from aion.retrieval import (
        DocumentFetcher,
        OpenAlexInspector,
        OpenAlexSearchProvider,
        WikipediaInspector,
        WikipediaSearchProvider,
    )

    client = make_budgeted_http_client(budget)
    dependencies = {
        "wikipedia_provider": WikipediaSearchProvider(client=client),
        "scholarly_provider": OpenAlexSearchProvider(client=client, api_key=""),
        "wikipedia_inspector": WikipediaInspector(client=client),
        "openalex_inspector": OpenAlexInspector(client=client, api_key=""),
        "document_fetcher": DocumentFetcher(client=client),
    }
    return client, dependencies


def _synthesis_state(result) -> dict[str, object]:
    """Expose only operations and outputs recorded by the executed plan."""
    execution = result.execution.execution if result.execution else None
    numerical = []
    if (
        execution is not None
        and result.compilation
        and result.compilation.validated_plan
    ):
        output = {
            row.step_id: row.numerical_value for row in execution.output_summaries
        }
        resolved_producers = {
            use.producer_step_id for use in execution.resolved_reference_uses
        }
        for step in result.compilation.validated_plan.steps:
            if step.action not in {
                "calculate_mean",
                "calculate_percentage_change",
                "calculate_accuracy",
            }:
                continue
            if step.step_id not in output or output[step.step_id] is None:
                continue
            numerical.append(
                {
                    "result_id": step.step_id,
                    "operation": step.action,
                    "inputs": step.inputs.model_dump(mode="json"),
                    "value": output[step.step_id],
                    "dependency_result_ids": sorted(
                        producer
                        for producer in step.dependencies
                        if producer in resolved_producers
                    ),
                    "units": None,
                    "status": "completed",
                }
            )
    return {
        "original_question": result.question,
        "initial_execution": {"numerical_results": numerical},
        "execution_outcomes": (),
        "action_history": (),
        "evidence_ledger": result.evidence_ledger.model_dump(mode="json"),
        "source_workspace": result.source_workspace_summary,
        "limitations": result.limitations,
        "objectives": (),
        "proposed_claims": (),
    }


class AutonomousResearchAdapter:
    """Execute an original runtime question through the planned research graph.

    Chains and dependencies may be injected at their ordinary model/provider
    boundaries for deterministic tests. No benchmark case identity is passed to
    the runtime or used to select a plan.
    """

    architecture_id = "C"
    execution_configuration_id = "c-autonomous-planned-production-v1"

    def __init__(
        self,
        *,
        runtime_factory=PlannedResearchRuntime,
        runtime_kwargs: Mapping[str, Any] | None = None,
        model=None,
        synthesis_model=None,
        research_model=None,
        budget=None,
        timeout_seconds: float = 180.0,
        max_attempted_actions: int = 8,
    ) -> None:
        self.runtime_factory = runtime_factory
        self.runtime_kwargs = dict(runtime_kwargs or {})
        self.model = model
        self.synthesis_model = synthesis_model or model
        self.research_model = research_model
        self.budget = budget
        self.timeout_seconds = timeout_seconds
        self.max_attempted_actions = max_attempted_actions
        self.last_result = None
        self.last_synthesis = None

    def verify_deterministically(self) -> AdapterExecution:
        """Verify the existing candidate and operation evidence without rerunning C."""
        if (
            self.last_result is None
            or self.last_synthesis is None
            or self.last_synthesis.response is None
        ):
            return AdapterExecution(
                status=CapturedExecutionStatus.UNSUPPORTED,
                diagnostic_code="no_eligible_structured_synthesis_candidate",
            )
        from aion.verification import verify_response_deterministically

        source = self.last_result
        candidate = self.last_synthesis.response
        response = render_markdown(candidate)
        verification_id = f"{source.run_id}:deterministic-verification"
        verification = verify_response_deterministically(
            candidate,
            _synthesis_state(source),
            run_id=verification_id,
        )
        elapsed_seconds = verification.total_elapsed_ms / 1000
        resource = ResourceSummary(
            source_record_type="DeterministicVerificationRunResult",
            source_record_id=verification_id,
            metrics=(
                ResourceMetric(
                    name="model_invocation_attempts",
                    unit="count",
                    known_subtotal=0,
                    complete_total=0,
                    completeness="complete",
                    basis="measured",
                    source="deterministic verifier; no model dependency",
                    source_records=(verification_id,),
                ),
                ResourceMetric(
                    name="deterministic_checks",
                    unit="count",
                    known_subtotal=len(verification.deterministic_checks),
                    complete_total=len(verification.deterministic_checks),
                    completeness="complete",
                    basis="derived",
                    source="DeterministicVerificationRunResult.deterministic_checks",
                    source_records=(verification_id,),
                ),
            ),
        )
        latency = LatencySummary(
            source_record_type="DeterministicVerificationRunResult",
            source_record_id=verification_id,
            metrics=(
                LatencyMetric(
                    name="deterministic_verification_elapsed",
                    scope="inclusive_stage",
                    known_subtotal=elapsed_seconds,
                    complete_total=elapsed_seconds,
                    completeness="complete",
                    basis="measured",
                    source="DeterministicVerificationRunResult.total_elapsed_ms",
                    source_records=(verification_id,),
                ),
            ),
        )
        event = ExecutionEvent(
            event_id=f"{verification_id}:root",
            trace_id=source.run_id,
            kind="verification",
            name="paired deterministic candidate verification",
            provenance="observed",
            source_record_type="DeterministicVerificationRunResult",
            source_record_id=verification_id,
            status="succeeded" if verification.status == "success" else "failed",
            duration_seconds=elapsed_seconds,
        )
        observations = ExecutionObservations(
            architecture_id="D",
            execution_reference=verification_id,
            execution_outcome=(
                ExecutionOutcome.SUCCEEDED
                if verification.status == "success"
                else ExecutionOutcome.FAILED
            ),
            answer=response,
            paired_from_execution_reference=source.run_id,
            authoritative_record_ids=(source.run_id, verification_id),
            resource_summary=resource,
            latency_summary=latency,
        )
        return AdapterExecution(
            status=(
                CapturedExecutionStatus.COMPLETED
                if verification.status == "success"
                else CapturedExecutionStatus.PARTIAL
            ),
            observations=observations,
            trace=ExecutionTrace(
                trace_id=source.run_id,
                execution_id=source.run_id,
                events=(event,),
            ),
            diagnostic_code=(
                None if verification.status == "success" else verification.status
            ),
        )

    def execute(self, runtime_input, execution_configuration, dependencies):
        question = runtime_input.question
        self.last_result = None
        self.last_synthesis = None
        if not question.strip():
            return AdapterExecution(
                status=CapturedExecutionStatus.SETUP_FAILURE,
                diagnostic_code="empty_runtime_question",
            )
        kwargs = dict(self.runtime_kwargs)
        kwargs.setdefault(
            "execution_budget",
            PlanExecutionBudget(max_attempted_actions=self.max_attempted_actions),
        )
        provider_client = None
        if self.model is not None:
            kwargs["model"] = self.model
        if self.budget is not None:
            kwargs["invocation_guard"] = self.budget
            research_kwargs = dict(kwargs.get("research_runtime_kwargs", {}))
            provider_client, guarded = guarded_research_dependencies(self.budget)
            research_kwargs = {**guarded, **research_kwargs}
            kwargs["research_runtime_kwargs"] = research_kwargs
            research_model = self.research_model or self.model
            if research_model is not None:
                kwargs["research_runtime_kwargs"] = {
                    **research_kwargs,
                    "claim_model": BudgetedStructuredModel(research_model, self.budget),
                }
        elif self.research_model is not None:
            kwargs["research_runtime_kwargs"] = {
                **dict(kwargs.get("research_runtime_kwargs", {})),
                "claim_model": self.research_model,
            }
        try:
            with self.runtime_factory(**kwargs) as runtime:
                result = runtime.invoke(question)
        except Exception as exc:  # noqa: BLE001 - retain adapter boundary failure status
            return AdapterExecution(
                status=(
                    CapturedExecutionStatus.UNCERTAIN
                    if self.budget is not None
                    and self.budget.stop_reason
                    == "model_caller_wait_timed_out_uncertain"
                    else CapturedExecutionStatus.EXECUTION_FAILURE
                ),
                diagnostic_code=(
                    self.budget.stop_reason
                    if self.budget is not None and self.budget.stop_reason
                    else type(exc).__name__
                ),
                diagnostic_message=type(exc).__name__,
            )
        finally:
            if provider_client is not None:
                provider_client.close()
        self.last_result = result
        if result.status == "direct_completed":
            stage_counts = (
                result.stage_invocations.get("classification"),
                result.stage_invocations.get("direct_answer"),
            )
            known_calls = sum(value for value in stage_counts if value is not None)
            complete_calls = all(value is not None for value in stage_counts)
            input_values = (
                result.stage_input_tokens.get("classification"),
                result.stage_input_tokens.get("direct_answer"),
            )
            output_values = (
                result.stage_output_tokens.get("classification"),
                result.stage_output_tokens.get("direct_answer"),
            )

            def token_metric(name, values):
                present = [
                    value
                    for count, value in zip(stage_counts, values, strict=True)
                    if count is None or count > 0
                ]
                known = [value for value in present if value is not None]
                if not present:
                    return ResourceMetric(
                        name=name,
                        unit="tokens",
                        completeness="not_applicable",
                        basis="unknown",
                        source="PlannedResearchResult stage usage",
                        source_records=(result.run_id,),
                    )
                complete = len(known) == len(present)
                return ResourceMetric(
                    name=name,
                    unit="tokens",
                    known_subtotal=sum(known) if known else None,
                    complete_total=sum(known) if complete else None,
                    completeness="complete" if complete else "incomplete",
                    basis="derived",
                    source="PlannedResearchResult per-stage token observations",
                    source_records=(result.run_id,),
                )

            input_metric = token_metric("input_tokens", input_values)
            output_metric = token_metric("output_tokens", output_values)
            token_total_known = sum(
                value
                for value in (input_metric.known_subtotal, output_metric.known_subtotal)
                if value is not None
            )
            token_total_complete = (
                input_metric.completeness == "complete"
                and output_metric.completeness == "complete"
            )
            resource = ResourceSummary(
                source_record_type="PlannedResearchResult",
                source_record_id=result.run_id,
                metrics=(
                    ResourceMetric(
                        name="model_invocation_attempts",
                        unit="count",
                        known_subtotal=known_calls,
                        complete_total=known_calls if complete_calls else None,
                        completeness="complete" if complete_calls else "incomplete",
                        basis="derived",
                        source="PlannedResearchResult classification and direct stage records",
                        source_records=(result.run_id,),
                    ),
                    input_metric,
                    output_metric,
                    ResourceMetric(
                        name="total_tokens",
                        unit="tokens",
                        known_subtotal=token_total_known
                        if input_metric.known_subtotal is not None
                        or output_metric.known_subtotal is not None
                        else None,
                        complete_total=token_total_known
                        if token_total_complete
                        else None,
                        completeness="complete"
                        if token_total_complete
                        else "incomplete",
                        basis="derived",
                        source="PlannedResearchResult input/output stage observations",
                        source_records=(result.run_id,),
                    ),
                ),
            )
            latency = LatencySummary(
                source_record_type="PlannedResearchResult",
                source_record_id=result.run_id,
                metrics=(
                    *(
                        LatencyMetric(
                            name=f"{stage}_caller_observed_duration",
                            scope="caller_observed_invocation",
                            known_subtotal=result.stage_elapsed_ms[stage] / 1000,
                            complete_total=result.stage_elapsed_ms[stage] / 1000,
                            completeness="complete",
                            basis="measured",
                            source=f"PlannedResearchResult.stage_elapsed_ms[{stage}]",
                            source_records=(result.run_id,),
                        )
                        for stage, count in zip(
                            ("classification", "direct_answer"),
                            stage_counts,
                            strict=True,
                        )
                        if count is not None and count > 0
                    ),
                    LatencyMetric(
                        name="planned_workflow_elapsed",
                        scope="end_to_end_elapsed",
                        known_subtotal=result.end_to_end_elapsed_ms / 1000,
                        complete_total=result.end_to_end_elapsed_ms / 1000,
                        completeness="complete",
                        basis="measured",
                        source="local PlannedResearchRuntime caller boundary",
                        source_records=(result.run_id,),
                    ),
                ),
            )
            event = ExecutionEvent(
                event_id=f"{result.run_id}:root",
                trace_id=result.run_id,
                kind="research_execution",
                name="planned autonomous research",
                provenance="observed",
                source_record_type="PlannedResearchResult",
                source_record_id=result.run_id,
                status="succeeded",
                duration_seconds=result.end_to_end_elapsed_ms / 1000,
            )
            observations = ExecutionObservations(
                architecture_id="C",
                execution_reference=result.run_id,
                execution_outcome=ExecutionOutcome.SUCCEEDED,
                answer=result.direct_answer,
                operation_history_complete=True,
                authoritative_record_ids=(result.run_id,),
                resource_summary=resource,
                latency_summary=latency,
            )
            return AdapterExecution(
                status=CapturedExecutionStatus.COMPLETED,
                observations=observations,
                trace=ExecutionTrace(
                    trace_id=result.run_id,
                    execution_id=result.run_id,
                    events=(event,),
                ),
            )
        elif result.execution is not None and self.synthesis_model is not None:
            _, synthesis_result = synthesize(
                _synthesis_state(result),
                self.synthesis_model,
                timeout_seconds=min(
                    self.timeout_seconds,
                    max(
                        0.001,
                        self.budget.remaining_seconds
                        if self.budget
                        else self.timeout_seconds,
                    ),
                ),
                invocation_guard=self.budget,
            )
            candidate = (
                render_markdown(synthesis_result.response)
                if synthesis_result.response is not None
                else None
            )
        else:
            candidate = None
            synthesis_result = None
        self.last_synthesis = synthesis_result
        if result.execution is None:
            if result.status == "unsupported":
                status = CapturedExecutionStatus.UNSUPPORTED
            elif self.budget is not None and self.budget.stop_reason:
                status = (
                    CapturedExecutionStatus.UNCERTAIN
                    if self.budget.stop_reason
                    == "model_caller_wait_timed_out_uncertain"
                    else CapturedExecutionStatus.PARTIAL
                    if self.budget.snapshot().model_attempts > 0
                    else CapturedExecutionStatus.SETUP_FAILURE
                )
            else:
                status = CapturedExecutionStatus.EXECUTION_FAILURE
            stage_names = (
                "classification",
                "high_level_planning",
                "compilation",
                "direct_answer",
            )
            stage_counts = tuple(
                result.stage_invocations.get(name) for name in stage_names
            )
            known_calls = sum(value for value in stage_counts if value is not None)
            calls_complete = all(value is not None for value in stage_counts)
            resource = ResourceSummary(
                source_record_type="PlannedResearchResult",
                source_record_id=result.run_id,
                metrics=(
                    ResourceMetric(
                        name="model_invocation_attempts",
                        unit="count",
                        known_subtotal=known_calls,
                        complete_total=known_calls if calls_complete else None,
                        completeness="complete" if calls_complete else "incomplete",
                        basis="derived",
                        source="PlannedResearchResult.stage_invocations; rejected admission counted as zero",
                        source_records=(result.run_id,),
                    ),
                ),
            )
            latency = LatencySummary(
                source_record_type="PlannedResearchResult",
                source_record_id=result.run_id,
                metrics=(
                    LatencyMetric(
                        name="workflow_elapsed_until_incomplete_outcome",
                        scope="end_to_end_elapsed",
                        known_subtotal=result.end_to_end_elapsed_ms / 1000,
                        complete_total=result.end_to_end_elapsed_ms / 1000,
                        completeness="complete",
                        basis="measured",
                        source="PlannedResearchResult.end_to_end_elapsed_ms",
                        source_records=(result.run_id,),
                    ),
                ),
            )
            event_status = (
                "interrupted"
                if status == CapturedExecutionStatus.UNCERTAIN
                else "failed"
                if status == CapturedExecutionStatus.EXECUTION_FAILURE
                else "unknown"
            )
            partial_observations = ExecutionObservations(
                architecture_id="C",
                execution_reference=result.run_id,
                execution_outcome=(
                    ExecutionOutcome.UNCERTAIN
                    if status == CapturedExecutionStatus.UNCERTAIN
                    else ExecutionOutcome.FAILED
                    if status == CapturedExecutionStatus.EXECUTION_FAILURE
                    else ExecutionOutcome.UNKNOWN
                ),
                answer=result.direct_answer,
                operation_history_complete=None,
                authoritative_record_ids=(result.run_id,),
                resource_summary=resource,
                latency_summary=latency,
            )
            return AdapterExecution(
                status=status,
                observations=partial_observations,
                trace=ExecutionTrace(
                    trace_id=result.run_id,
                    execution_id=result.run_id,
                    events=(
                        ExecutionEvent(
                            event_id=f"{result.run_id}:root",
                            trace_id=result.run_id,
                            kind="research_execution",
                            name="incomplete planned autonomous research",
                            provenance="observed",
                            source_record_type="PlannedResearchResult",
                            source_record_id=result.run_id,
                            status=event_status,
                            duration_seconds=result.end_to_end_elapsed_ms / 1000,
                        ),
                    ),
                ),
                diagnostic_code=(
                    self.budget.stop_reason
                    if self.budget is not None and self.budget.stop_reason
                    else result.status
                ),
                diagnostic_message="; ".join(result.limitations) or None,
            )
        observations, trace, _, _ = observations_from_plan_result(
            result, synthesis=synthesis_result, candidate_answer=candidate
        )
        synthesis_ok = synthesis_result is None or synthesis_result.status in {
            "success",
            "deterministic_no_evidence",
            "deterministic_no_usable_context",
        }
        status = (
            CapturedExecutionStatus.UNCERTAIN
            if synthesis_result is not None and synthesis_result.caller_wait_timed_out
            else CapturedExecutionStatus.COMPLETED
            if result.status in {"executed", "direct_completed"} and synthesis_ok
            else CapturedExecutionStatus.PARTIAL
        )
        if status == CapturedExecutionStatus.UNCERTAIN:
            observations = observations.model_copy(
                update={"execution_outcome": ExecutionOutcome.UNCERTAIN, "answer": None}
            )
        return AdapterExecution(
            status=status,
            observations=observations,
            trace=trace,
            diagnostic_code=(
                self.budget.stop_reason
                if status == CapturedExecutionStatus.UNCERTAIN and self.budget
                else None
                if synthesis_ok
                else f"synthesis_{synthesis_result.status}"
            ),
        )
