"""Retrieval judgments, metrics, adapter and runner-capture evaluation."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from math import log2
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StringConstraints,
    model_validator,
)

from aion.evaluation.contracts import (
    BenchmarkDefinition,
    EvaluationCase,
    RuntimeTaskInput,
)
from aion.evaluation.evaluators import (
    ExecutionObservations,
    ExecutionOutcome,
    OperationObservation,
    OperationStatus,
)
from aion.evaluation.runner import (
    AdapterExecution,
    CapturedExecutionStatus,
    ExecutionCapture,
)
from aion.observability.metrics import ResourceMetric, ResourceSummary
from aion.observability.timing import LatencyMetric, LatencySummary
from aion.retrieval.results import RetrievalRequest, RetrievalResult

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
MetricName = Literal[
    "precision_at_k",
    "recall_at_k",
    "hit_at_k",
    "reciprocal_rank_at_k",
    "average_precision_at_k",
    "mean_reciprocal_rank_at_k",
    "mean_average_precision_at_k",
    "ndcg_at_k",
]
CASE_METRIC_NAMES = (
    "precision_at_k",
    "recall_at_k",
    "hit_at_k",
    "reciprocal_rank_at_k",
    "average_precision_at_k",
    "ndcg_at_k",
)


class RelevanceJudgment(BaseModel):
    """Evaluator-only passage labels stored in EvaluationCase source definition."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    judgment_id: NonEmpty
    case_id: NonEmpty
    granularity: Literal["passage_chunk_id"] = "passage_chunk_id"
    status: Literal["complete", "unavailable"] = "complete"
    scale: Literal["binary", "graded"] = "binary"
    relevant_candidate_ids: tuple[NonEmpty, ...] = ()
    relevance: tuple[tuple[NonEmpty, StrictInt], ...] = ()
    cutoffs: tuple[StrictInt, ...] = Field(min_length=1)
    provenance: NonEmpty

    @model_validator(mode="after")
    def valid_labels(self):
        if not self.cutoffs or any(value <= 0 for value in self.cutoffs):
            raise ValueError("retrieval cutoffs must be positive")
        if len(set(self.cutoffs)) != len(self.cutoffs):
            raise ValueError("retrieval cutoffs must be unique")
        ids = [identity for identity, _ in self.relevance]
        if len(ids) != len(set(ids)):
            raise ValueError("relevance judgments must have unique candidate IDs")
        if any(grade < 0 for _, grade in self.relevance):
            raise ValueError("relevance grades must be nonnegative")
        if self.scale == "binary" and any(
            grade not in {0, 1} for _, grade in self.relevance
        ):
            raise ValueError("binary relevance grades must be zero or one")
        if self.status == "unavailable" and (
            self.relevance or self.relevant_candidate_ids
        ):
            raise ValueError("unavailable judgments cannot carry relevance labels")
        if self.relevant_candidate_ids:
            if self.relevance:
                raise ValueError("use relevance grades or binary IDs, not both")
            if len(set(self.relevant_candidate_ids)) != len(
                self.relevant_candidate_ids
            ):
                raise ValueError("relevant candidate IDs must be unique")
        return self

    def grades(self) -> dict[str, int]:
        if self.relevance:
            return dict(self.relevance)
        return {identity: 1 for identity in self.relevant_candidate_ids}


class MetricMeasurement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    metric: MetricName
    cutoff: StrictInt = Field(gt=0)
    status: Literal["defined", "undefined", "unavailable"]
    value: float | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def value_matches_status(self):
        if (self.status == "defined") != (self.value is not None):
            raise ValueError(
                "defined metric requires a value; other states require null"
            )
        return self


class RetrievalCaseEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    case_id: NonEmpty
    judgment_id: NonEmpty | None = None
    execution_outcome: Literal["succeeded", "failed"]
    execution_reference: NonEmpty
    collection_id: NonEmpty | None = None
    index_identity: NonEmpty | None = None
    retrieval_configuration_id: NonEmpty | None = None
    retrieval_method: NonEmpty | None = None
    candidate_count: StrictInt | None = Field(default=None, ge=0)
    returned_count: StrictInt | None = Field(default=None, ge=0)
    ranked_candidate_ids: tuple[NonEmpty, ...] = ()
    metrics: tuple[MetricMeasurement, ...]
    retrieval_result: RetrievalResult | None = None
    failure: str | None = None


class MetricAggregate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    metric: MetricName
    cutoff: StrictInt = Field(gt=0)
    value: float | None = None
    eligible_cases: StrictInt = Field(ge=0)
    undefined_cases: StrictInt = Field(ge=0)
    unavailable_cases: StrictInt = Field(ge=0)


class RetrievalAggregate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    cutoff: StrictInt = Field(gt=0)
    total_cases: StrictInt = Field(ge=0)
    successful_retrieval_cases: StrictInt = Field(ge=0)
    failed_retrieval_cases: StrictInt = Field(ge=0)
    metrics: tuple[MetricAggregate, ...]


class RetrievalEvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    benchmark_id: NonEmpty
    benchmark_fingerprint: NonEmpty
    cases: tuple[RetrievalCaseEvaluation, ...]
    aggregates: tuple[RetrievalAggregate, ...]


def _measurement(
    metric: MetricName, cutoff: int, value: float | None, reason: str | None = None
) -> MetricMeasurement:
    return MetricMeasurement(
        metric=metric,
        cutoff=cutoff,
        status="defined" if value is not None else "undefined",
        value=value,
        reason=reason,
    )


def retrieval_metrics(
    ranked_candidate_ids: Sequence[str], judgment: RelevanceJudgment
) -> tuple[MetricMeasurement, ...]:
    """Compute P/R/Hit/RR/AP/nDCG at each configured cutoff.

    Precision divides by requested K, even when fewer results are returned.
    Recall and truncated AP divide by all known relevant references, not
    ``min(K, relevant_count)``. AP@K is truncated to ranks <= K. nDCG uses
    gain ``2**grade - 1`` and discount ``log2(rank + 1)`` with an ideal ranking
    over all available judgments, truncated at K.
    """
    ranked = tuple(ranked_candidate_ids)
    if len(set(ranked)) != len(ranked):
        raise ValueError("ranked candidate identities must be unique")
    if judgment.status == "unavailable":
        return tuple(
            MetricMeasurement(
                metric=name,
                cutoff=cutoff,
                status="unavailable",
                value=None,
                reason="relevance judgments unavailable",
            )
            for cutoff in judgment.cutoffs
            for name in CASE_METRIC_NAMES
        )
    grades = judgment.grades()
    relevant_count = sum(grade > 0 for grade in grades.values())
    output = []
    for cutoff in judgment.cutoffs:
        top = ranked[:cutoff]
        relevant_ranks = [
            rank
            for rank, candidate in enumerate(top, 1)
            if grades.get(candidate, 0) > 0
        ]
        hits = len(relevant_ranks)
        precision = hits / cutoff
        output.append(_measurement("precision_at_k", cutoff, precision))
        if relevant_count:
            output.append(_measurement("recall_at_k", cutoff, hits / relevant_count))
            output.append(_measurement("hit_at_k", cutoff, float(hits > 0)))
            reciprocal = 1 / relevant_ranks[0] if relevant_ranks else 0.0
            output.append(_measurement("reciprocal_rank_at_k", cutoff, reciprocal))
            ap = (
                sum(index / rank for index, rank in enumerate(relevant_ranks, 1))
                / relevant_count
            )
            output.append(_measurement("average_precision_at_k", cutoff, ap))
            dcg = sum(
                (2 ** grades.get(candidate, 0) - 1) / log2(rank + 1)
                for rank, candidate in enumerate(top, 1)
            )
            ideal_grades = sorted(
                (grade for grade in grades.values() if grade > 0), reverse=True
            )[:cutoff]
            idcg = sum(
                (2**grade - 1) / log2(rank + 1)
                for rank, grade in enumerate(ideal_grades, 1)
            )
            output.append(
                _measurement(
                    "ndcg_at_k",
                    cutoff,
                    dcg / idcg if idcg else None,
                    None if idcg else "ideal DCG is zero",
                )
            )
        else:
            for name in (
                "recall_at_k",
                "reciprocal_rank_at_k",
                "average_precision_at_k",
                "ndcg_at_k",
            ):
                output.append(
                    _measurement(name, cutoff, None, "no known relevant items")
                )
            output.append(_measurement("hit_at_k", cutoff, 0.0))
    return tuple(output)


class LexicalRetrievalAdapter:
    """Existing-runner architecture adapter for an injected corpus retriever."""

    architecture_id = "aion-sqlite-fts5"
    empty_retrieval_method = "sqlite_fts5_bm25_literal_v1"

    def __init__(self, retriever, execution_configuration_id: str):
        self.retriever = retriever
        self.execution_configuration_id = execution_configuration_id

    def execute(
        self,
        runtime_input: RuntimeTaskInput,
        execution_configuration: Mapping[str, object],
        dependencies: Mapping[str, object],
    ) -> AdapterExecution:
        collection_id = execution_configuration.get("collection_id")
        top_k = execution_configuration.get("top_k", 5)
        config_id = execution_configuration.get(
            "retrieval_configuration_id", "sqlite-fts5-bm25-literal-v1"
        )
        expected_index = execution_configuration.get("expected_index_identity")
        operation_id = f"retrieval:{uuid4().hex}"
        started: float | None = None
        physically_dispatched = False
        try:
            if (
                not isinstance(collection_id, str)
                or not isinstance(top_k, int)
                or isinstance(top_k, bool)
                or not isinstance(config_id, str)
            ):
                raise TypeError("invalid lexical retrieval execution configuration")
            request = RetrievalRequest(
                query=runtime_input.question,
                collection_id=collection_id,
                top_k=top_k,
                configuration_id=config_id,
            )
            physically_dispatched = True
            started = perf_counter()
            result = self.retriever.retrieve(request)
            if expected_index is not None and result.index_identity != expected_index:
                raise ValueError("retrieval index identity mismatch")
            elapsed = perf_counter() - started
            operation = OperationObservation(
                operation_id=operation_id,
                operation="retrieve_corpus",
                operation_kind="retrieval",
                status=OperationStatus.COMPLETED,
                arguments={
                    "query": runtime_input.question,
                    "collection_id": collection_id,
                    "top_k": top_k,
                    "retrieval_configuration_id": config_id,
                },
                result={
                    "retrieval_method": result.hits[0].retrieval_method
                    if result.hits
                    else self.empty_retrieval_method,
                    "index_identity": result.index_identity,
                    "candidate_count": result.candidate_count,
                    "returned_count": len(result.hits),
                    "candidate_ids": [hit.chunk.chunk_id for hit in result.hits],
                    "scores": [hit.score for hit in result.hits],
                },
                source_record_id=operation_id,
                physically_dispatched=physically_dispatched,
            )

            resources = _retrieval_resources(
                operation_id, result.candidate_count, len(result.hits)
            )
            latency = _retrieval_latency(operation_id, elapsed)
            observations = ExecutionObservations(
                architecture_id=self.architecture_id,
                execution_reference=operation_id,
                execution_outcome=ExecutionOutcome.SUCCEEDED,
                operation_observations=(operation,),
                operation_history_complete=True,
                resource_summary=resources,
                latency_summary=latency,
                retrieval_result=result,
            )
            return AdapterExecution(
                status=CapturedExecutionStatus.COMPLETED, observations=observations
            )
        except Exception as error:  # noqa: BLE001 - adapter boundary records retrieval failure
            elapsed = perf_counter() - started if started is not None else None
            operation = OperationObservation(
                operation_id=operation_id,
                operation="retrieve_corpus",
                operation_kind="retrieval",
                status=OperationStatus.FAILED,
                arguments={
                    "query": runtime_input.question,
                    "collection_id": collection_id
                    if isinstance(collection_id, str)
                    else None,
                    "top_k": top_k if isinstance(top_k, int) else None,
                    "retrieval_configuration_id": config_id
                    if isinstance(config_id, str)
                    else None,
                },
                source_record_id=operation_id,
                physically_dispatched=physically_dispatched,
            )
            observations = ExecutionObservations(
                architecture_id=self.architecture_id,
                execution_reference=operation_id,
                execution_outcome=ExecutionOutcome.FAILED,
                operation_observations=(operation,),
                operation_history_complete=True,
                resource_summary=_retrieval_resources(
                    operation_id, None, None, dispatched=physically_dispatched
                ),
                latency_summary=_retrieval_latency(operation_id, elapsed),
            )
            return AdapterExecution(
                status=CapturedExecutionStatus.EXECUTION_FAILURE,
                observations=observations,
                diagnostic_code="retrieval_failed",
                diagnostic_message=type(error).__name__,
            )


class DenseRetrievalAdapter(LexicalRetrievalAdapter):
    """Use the established capture adapter with an exact dense retriever."""

    architecture_id = "aion-sqlite-exact-dense"
    empty_retrieval_method = "numpy_exact_dense_v1"


def _retrieval_resources(
    record_id: str,
    candidate_count: int | None,
    returned_count: int | None,
    *,
    dispatched: bool = True,
) -> ResourceSummary:
    def metric(name: str, value: int | None, *, applicable=True):
        if not applicable:
            return ResourceMetric(
                name=name,
                unit="count",
                completeness="not_applicable",
                basis="unknown",
                source="local lexical retrieval has no model operation",
                source_records=(record_id,),
            )
        if value is None:
            return ResourceMetric(
                name=name,
                unit="count",
                completeness="unavailable" if dispatched else "not_applicable",
                basis="unknown",
                source=(
                    "retrieval execution failed before counts were observed"
                    if dispatched
                    else "retriever was not called"
                ),
                source_records=(record_id,),
            )
        return ResourceMetric(
            name=name,
            unit="count",
            known_subtotal=value,
            complete_total=value,
            completeness="complete",
            basis="measured",
            source="retrieval result",
            source_records=(record_id,),
        )

    return ResourceSummary(
        source_record_type="retrieval_execution",
        source_record_id=record_id,
        metrics=(
            metric("matching_candidate_count", candidate_count),
            metric("returned_candidate_count", returned_count),
            metric("model_invocations", None, applicable=False),
            metric("input_tokens", None, applicable=False),
            metric("output_tokens", None, applicable=False),
        ),
    )


def _retrieval_latency(record_id: str, elapsed: float | None) -> LatencySummary:
    return LatencySummary(
        source_record_type="retrieval_execution",
        source_record_id=record_id,
        metrics=(
            LatencyMetric(
                name="retrieval_execution",
                scope="retrieval_execution",
                known_subtotal=elapsed,
                complete_total=elapsed,
                completeness="complete" if elapsed is not None else "not_applicable",
                basis="measured" if elapsed is not None else "unknown",
                source=(
                    "monotonic elapsed time around retriever call"
                    if elapsed is not None
                    else "retriever call was not dispatched"
                ),
                source_records=(record_id,),
            ),
        ),
    )


def judgment_for_case(case: EvaluationCase) -> RelevanceJudgment | None:
    if case.source_evaluator_definition is None:
        return None
    return RelevanceJudgment.model_validate_json(
        json.dumps(case.source_evaluator_definition)
    )


def evaluate_retrieval_captures(
    benchmark: BenchmarkDefinition, captures: Sequence[ExecutionCapture]
) -> RetrievalEvaluationReport:
    judgments = [judgment_for_case(case) for case in benchmark.cases]
    cutoff_sets = {judgment.cutoffs for judgment in judgments if judgment is not None}
    if len(cutoff_sets) > 1:
        raise ValueError(
            "retrieval cases in one benchmark must share configured cutoffs"
        )
    global_cutoffs = next(iter(cutoff_sets), (1,))
    by_slot = {
        capture.slot.case_id: capture
        for capture in captures
        if capture.slot.capture_kind == "independent_execution"
    }
    case_results = []
    for case in benchmark.cases:
        case_id = case.case_id
        capture = by_slot.get(case_id)
        judgment = judgment_for_case(case)
        observations = capture.observations if capture else None
        result = observations.retrieval_result if observations else None
        succeeded = bool(
            capture and capture.status == CapturedExecutionStatus.COMPLETED and result
        )
        if (
            succeeded
            and result is not None
            and max(global_cutoffs) > result.request.top_k
        ):
            raise ValueError(
                f"evaluation cutoff exceeds requested top_k for case {case_id}"
            )
        if judgment is None:
            metrics = tuple(
                MetricMeasurement(
                    metric=name,
                    cutoff=cutoff,
                    status="unavailable",
                    reason="relevance judgments unavailable",
                )
                for cutoff in global_cutoffs
                for name in CASE_METRIC_NAMES
            )
        elif succeeded:
            assert result is not None
            if judgment.case_id != case_id:
                raise ValueError(
                    "relevance judgment case_id does not match benchmark case"
                )
            metrics = retrieval_metrics(
                tuple(hit.chunk.chunk_id for hit in result.hits), judgment
            )
        else:
            metrics = tuple(
                MetricMeasurement(
                    metric=name,
                    cutoff=cutoff,
                    status="unavailable",
                    reason="retrieval execution failed or was not captured",
                )
                for cutoff in judgment.cutoffs
                for name in CASE_METRIC_NAMES
            )
        case_results.append(
            RetrievalCaseEvaluation(
                case_id=case_id,
                judgment_id=judgment.judgment_id if judgment else None,
                execution_outcome="succeeded" if succeeded else "failed",
                execution_reference=capture.execution_reference
                if capture
                else f"missing:{case_id}",
                collection_id=result.request.collection_id if result else None,
                index_identity=result.index_identity if result else None,
                retrieval_configuration_id=result.request.configuration_id
                if result
                else None,
                retrieval_method=result.hits[0].retrieval_method
                if result and result.hits
                else "sqlite_fts5_bm25_literal_v1"
                if result
                else None,
                candidate_count=result.candidate_count if result else None,
                returned_count=len(result.hits) if result else None,
                ranked_candidate_ids=tuple(hit.chunk.chunk_id for hit in result.hits)
                if result
                else (),
                metrics=metrics,
                retrieval_result=result,
                failure=(
                    capture.diagnostic_code if capture and not succeeded else None
                ),
            )
        )
    cutoffs = list(global_cutoffs)
    aggregates = []
    for cutoff in cutoffs:
        cutoff_cases = [
            case
            for case in case_results
            if any(m.cutoff == cutoff for m in case.metrics)
        ]
        metric_rows = []
        aggregate_names: tuple[tuple[MetricName, MetricName], ...] = (
            ("precision_at_k", "precision_at_k"),
            ("recall_at_k", "recall_at_k"),
            ("hit_at_k", "hit_at_k"),
            ("reciprocal_rank_at_k", "mean_reciprocal_rank_at_k"),
            ("average_precision_at_k", "mean_average_precision_at_k"),
            ("ndcg_at_k", "ndcg_at_k"),
        )
        for case_metric_name, aggregate_metric_name in aggregate_names:
            values = [
                m.value
                for case in cutoff_cases
                for m in case.metrics
                if m.metric == case_metric_name
                and m.cutoff == cutoff
                and m.status == "defined"
            ]
            undefined = sum(
                m.status == "undefined"
                for case in cutoff_cases
                for m in case.metrics
                if m.metric == case_metric_name and m.cutoff == cutoff
            )
            unavailable = sum(
                m.status == "unavailable"
                for case in cutoff_cases
                for m in case.metrics
                if m.metric == case_metric_name and m.cutoff == cutoff
            )
            metric_rows.append(
                MetricAggregate(
                    metric=aggregate_metric_name,
                    cutoff=cutoff,
                    value=sum(values) / len(values) if values else None,
                    eligible_cases=len(values),
                    undefined_cases=undefined,
                    unavailable_cases=unavailable,
                )
            )
        aggregates.append(
            RetrievalAggregate(
                cutoff=cutoff,
                total_cases=len(cutoff_cases),
                successful_retrieval_cases=sum(
                    case.execution_outcome == "succeeded" for case in case_results
                ),
                failed_retrieval_cases=sum(
                    case.execution_outcome == "failed" for case in case_results
                ),
                metrics=tuple(metric_rows),
            )
        )
    from aion.evaluation.contracts import benchmark_content_fingerprint

    return RetrievalEvaluationReport(
        benchmark_id=benchmark.benchmark_id,
        benchmark_fingerprint=benchmark_content_fingerprint(benchmark),
        cases=tuple(case_results),
        aggregates=tuple(aggregates),
    )
