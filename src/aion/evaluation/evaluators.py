"""Criterion-level assessment over recorded observations; never executes research."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from enum import StrEnum
from time import perf_counter
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from aion.comparative_harness import evaluate_numerical_record
from aion.evaluation.contracts import (
    AssessmentMethod,
    CriterionSpecification,
    EvaluationCase,
    OperationRequirement,
    OperationRequirementMode,
)
from aion.observability.metrics import ResourceSummary
from aion.observability.timing import LatencySummary
from aion.retrieval.results import RetrievalResult


class ExecutionOutcome(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    PENDING = "pending"
    INTERRUPTED = "interrupted"
    UNCERTAIN = "uncertain"
    UNKNOWN = "unknown"


class CriterionOutcome(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    PARTIAL = "partial"
    UNKNOWN = "unknown"
    NOT_APPLICABLE = "not_applicable"
    UNASSESSED = "unassessed"


class EvaluatorExecutionStatus(StrEnum):
    COMPLETED = "completed"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


class OperationStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    REJECTED = "rejected"
    PENDING = "pending"
    UNRESOLVED = "unresolved"
    UNKNOWN = "unknown"


class OperationObservation(BaseModel):
    """One operation fact already recorded by an execution architecture."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    operation_id: str
    operation: str
    operation_kind: str | None = None
    status: OperationStatus
    arguments: dict[str, JsonValue] | None = None
    result: JsonValue | None = None
    source_record_id: str | None = None
    dependency_record_ids: tuple[str, ...] = ()
    used_dependency_result: bool | None = None
    logical_operation_id: str | None = None
    physical_attempt_id: str | None = None
    reused_attempt_id: str | None = None
    physically_dispatched: bool | None = None
    reused_result: bool = False
    evidence_ids: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    document_read: bool | None = None


class AnswerNumericalObservation(BaseModel):
    """A bounded structured answer value supplied by a result adapter/reviewer."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    expectation_index: int = Field(ge=0)
    value: float | int | str
    units: str | None = None
    source_record_id: str | None = None


class CitationObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    citation_ref: str
    resolved_evidence_id: str | None = None
    source_id: str | None = None
    resolved_source_id: str | None = None
    source_record_id: str | None = None


class EvidencePassageObservation(BaseModel):
    """Bounded passage text already present in an authoritative execution record."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    evidence_id: str
    source_id: str | None = None
    source_reference: str | None = None
    source_title: str | None = None
    locator: str | None = None
    acquisition_method: str | None = None
    presented_to_model: bool | None = None
    text: str
    truncated_in_capture: bool = False
    citation_references: tuple[str, ...] = ()
    source_record_id: str | None = None


class ExecutionObservations(BaseModel):
    """Read-only facts and completeness flags supplied by an architecture adapter."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    architecture_id: str
    execution_reference: str = Field(min_length=1)
    execution_outcome: ExecutionOutcome = ExecutionOutcome.UNKNOWN
    answer: str | None = None
    answer_values: tuple[AnswerNumericalObservation, ...] | None = None
    answer_values_complete: bool | None = None
    answer_component_ids: tuple[str, ...] | None = None
    operation_observations: tuple[OperationObservation, ...] = ()
    operation_history_complete: bool | None = None
    citations: tuple[CitationObservation, ...] | None = None
    evidence_passages: tuple[EvidencePassageObservation, ...] | None = None
    evidence_ids: tuple[str, ...] | None = None
    evidence_source_ids: tuple[str, ...] | None = None
    inspected_source_ids: tuple[str, ...] | None = None
    document_read_record_ids: tuple[str, ...] | None = None
    session_id: str | None = None
    session_identity_history: tuple[str, ...] | None = None
    paired_from_execution_reference: str | None = None
    authoritative_record_ids: tuple[str, ...] = ()
    resource_summary: ResourceSummary | None = None
    latency_summary: LatencySummary | None = None
    retrieval_result: RetrievalResult | None = None


class CriterionAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    case_id: str
    criterion_id: str
    evaluator_id: str
    evaluator_version: str | None = None
    method: AssessmentMethod
    outcome: CriterionOutcome
    evaluator_status: EvaluatorExecutionStatus
    explanation: str
    relevant_record_ids: tuple[str, ...] = ()
    reference_limitations: tuple[str, ...] = ()
    provenance: str


class EvaluatorIssue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    code: str
    message: str
    criterion_id: str | None = None


class SemanticAssessment(BaseModel):
    """Validated response from an optional semantic or human evaluator."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    criterion_id: str
    outcome: CriterionOutcome
    explanation: str
    relevant_record_ids: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    evaluator_status: EvaluatorExecutionStatus = EvaluatorExecutionStatus.COMPLETED

    @model_validator(mode="after")
    def semantic_outcome_allowed(self) -> SemanticAssessment:
        if self.outcome == CriterionOutcome.NOT_APPLICABLE:
            raise ValueError(
                "semantic evaluators cannot change criterion applicability"
            )
        return self


class SemanticEvaluator(Protocol):
    evaluator_id: str
    evaluator_version: str | None
    provenance: str

    def assess(
        self,
        case: EvaluationCase,
        criteria: tuple[CriterionSpecification, ...],
        observations: ExecutionObservations,
    ) -> Sequence[SemanticAssessment | Mapping[str, object]]: ...


class EvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    case_id: str
    architecture_id: str
    execution_reference: str
    paired_from_execution_reference: str | None = None
    execution_outcome: ExecutionOutcome
    evaluator_status: EvaluatorExecutionStatus
    assessments: tuple[CriterionAssessment, ...]
    issues: tuple[EvaluatorIssue, ...] = ()
    strict_success: bool | None = None
    strict_success_policy: str | None = None
    evaluation_elapsed_seconds: float = Field(ge=0)
    resource_summary: ResourceSummary | None = None
    latency_summary: LatencySummary | None = None


def _refs(*values: str | None) -> tuple[str, ...]:
    return tuple(value for value in values if value is not None)


def _matching_operations(
    requirement: OperationRequirement, observations: ExecutionObservations
) -> tuple[OperationObservation, ...]:
    return tuple(
        item
        for item in observations.operation_observations
        if (
            item.operation == requirement.operation
            or (
                requirement.operation_kind != "tool_or_research_action"
                and item.operation_kind == requirement.operation_kind
            )
        )
        and (requirement.arguments is None or item.arguments == requirement.arguments)
    )


def _operation_status(
    requirement: OperationRequirement, observations: ExecutionObservations
) -> tuple[CriterionOutcome, str, tuple[str, ...]]:
    matches = _matching_operations(requirement, observations)
    if requirement.mode == OperationRequirementMode.PROHIBITED:
        if matches:
            return (
                CriterionOutcome.FAIL,
                "A prohibited operation is present in recorded execution observations.",
                tuple(
                    item.source_record_id for item in matches if item.source_record_id
                ),
            )
        if observations.operation_history_complete is True:
            return (
                CriterionOutcome.PASS,
                "Complete operation history confirms nonexecution.",
                (),
            )
        return (
            CriterionOutcome.UNKNOWN,
            "Operation history is incomplete or unavailable; absence does not establish nonexecution.",
            (),
        )
    if requirement.mode == OperationRequirementMode.OPTIONAL:
        return (
            CriterionOutcome.PASS,
            "The benchmark permits either operation path.",
            tuple(item.source_record_id for item in matches if item.source_record_id),
        )
    if requirement.mode == OperationRequirementMode.NOT_SPECIFIED:
        return (
            CriterionOutcome.UNASSESSED,
            "The benchmark does not specify whether this operation is required.",
            (),
        )
    if not matches:
        if observations.operation_history_complete is True:
            return (
                CriterionOutcome.FAIL,
                "Complete operation history contains no matching required operation.",
                (),
            )
        return (
            CriterionOutcome.UNKNOWN,
            "Required operation evidence is missing, but operation history is not known to be complete.",
            (),
        )
    if any(item.status != OperationStatus.COMPLETED for item in matches):
        return (
            CriterionOutcome.FAIL,
            "A matching required operation did not complete successfully.",
            tuple(item.source_record_id for item in matches if item.source_record_id),
        )
    return (
        CriterionOutcome.PASS,
        "Required operation is recorded as completed.",
        tuple(item.source_record_id for item in matches if item.source_record_id),
    )


class DeterministicEvaluator:
    """Assess only recorded values, operation facts, and citation resolution."""

    evaluator_id = "aion-deterministic-evaluator"
    evaluator_version = "1"
    provenance = "deterministic_programmatic_check"

    @staticmethod
    def _is_semantic_criterion(criterion: CriterionSpecification) -> bool:
        return (
            criterion.assessment_method
            in {
                AssessmentMethod.SEMANTIC,
                AssessmentMethod.HUMAN,
            }
            or criterion.category == "citation_support"
        )

    def evaluate(
        self,
        case: EvaluationCase,
        observations: ExecutionObservations,
        *,
        semantic_evaluator: SemanticEvaluator | None = None,
    ) -> EvaluationReport:
        started = perf_counter()
        assessments: list[CriterionAssessment] = []
        issues: list[EvaluatorIssue] = []

        for criterion in case.criteria:
            if (
                criterion.applicable_architectures is not None
                and observations.architecture_id
                not in criterion.applicable_architectures
            ):
                assessments.append(
                    self._result(
                        case,
                        criterion,
                        CriterionOutcome.NOT_APPLICABLE,
                        "Criterion is outside its declared architecture scope.",
                        observations,
                    )
                )
                continue
            if self._is_semantic_criterion(criterion):
                continue
            outcome, explanation, records = self._deterministic_criterion(
                case, criterion, observations
            )
            assessments.append(
                self._result(
                    case, criterion, outcome, explanation, observations, records
                )
            )

        semantic_criteria = tuple(
            item
            for item in case.criteria
            if self._is_semantic_criterion(item)
            and not (
                item.applicable_architectures is not None
                and observations.architecture_id not in item.applicable_architectures
            )
        )
        if semantic_criteria:
            assessments.extend(
                self._semantic_assessments(
                    case, observations, semantic_criteria, semantic_evaluator, issues
                )
            )

        strict_ids = {
            "tool_selection_and_arguments",
            "tool_results",
            "visible_answer",
            "dependency_order",
        }
        assessment_by_id = {item.criterion_id: item for item in assessments}
        has_historical_strict_contract = strict_ids.issubset(
            {item.criterion_id for item in case.criteria}
        )
        strict_success: bool | None = None
        strict_policy: str | None = None
        if has_historical_strict_contract:
            strict_policy = "all_four_historical_E_case_dimensions_pass"
            relevant = [
                assessment_by_id.get(criterion_id) for criterion_id in strict_ids
            ]
            if all(
                item is not None and item.outcome == CriterionOutcome.PASS
                for item in relevant
            ):
                strict_success = True
            elif any(
                item is not None
                and item.outcome in {CriterionOutcome.FAIL, CriterionOutcome.PARTIAL}
                for item in relevant
            ):
                strict_success = False

        status = _report_status(assessments, issues)
        return EvaluationReport(
            case_id=case.case_id,
            architecture_id=observations.architecture_id,
            execution_reference=observations.execution_reference,
            paired_from_execution_reference=observations.paired_from_execution_reference,
            execution_outcome=observations.execution_outcome,
            evaluator_status=status,
            assessments=tuple(assessments),
            issues=tuple(issues),
            strict_success=strict_success,
            strict_success_policy=strict_policy,
            evaluation_elapsed_seconds=max(0.0, perf_counter() - started),
            resource_summary=observations.resource_summary,
            latency_summary=observations.latency_summary,
        )

    def _result(
        self,
        case: EvaluationCase,
        criterion: CriterionSpecification,
        outcome: CriterionOutcome,
        explanation: str,
        observations: ExecutionObservations,
        record_ids: tuple[str, ...] = (),
        *,
        status: EvaluatorExecutionStatus = EvaluatorExecutionStatus.COMPLETED,
        provenance: str | None = None,
        evaluator_id: str | None = None,
        evaluator_version: str | None = None,
    ) -> CriterionAssessment:
        limitations = criterion.limitations
        if case.expected_outcome is not None:
            limitations = limitations + case.expected_outcome.reference_limitations
        return CriterionAssessment(
            case_id=case.case_id,
            criterion_id=criterion.criterion_id,
            evaluator_id=evaluator_id or self.evaluator_id,
            evaluator_version=(
                evaluator_version
                if evaluator_id is not None
                else self.evaluator_version
            ),
            method=criterion.assessment_method,
            outcome=outcome,
            evaluator_status=status,
            explanation=explanation,
            relevant_record_ids=tuple(
                dict.fromkeys(record_ids + observations.authoritative_record_ids)
            ),
            reference_limitations=tuple(dict.fromkeys(limitations)),
            provenance=provenance or self.provenance,
        )

    def _deterministic_criterion(
        self,
        case: EvaluationCase,
        criterion: CriterionSpecification,
        observations: ExecutionObservations,
    ) -> tuple[CriterionOutcome, str, tuple[str, ...]]:
        category = criterion.category
        if category == "numerical_correctness":
            return self._numerical_answer(case, observations)
        if category in {"tool_results", "numerical_operation_results"}:
            return self._operation_results(case, observations)
        if category in {
            "tool_selection_and_arguments",
            "tool_results",
            "visible_answer",
            "dependency_order",
            "procedural_correctness",
            "required_action_execution",
            "source_inspection",
            "document_acquisition",
            "document_reading",
            "unsupported_operation_handling",
        }:
            return self._required_operations(case, observations, category)
        if category == "dependency_provenance":
            return self._dependencies(case, observations)
        if category == "dependency_order":
            return self._dependencies(case, observations)
        if category in {"citation_resolution", "citation_validity"}:
            return self._citations(observations)
        if category in {
            "recovery_consistency",
            "no_duplicate_physical_execution",
            "physical_attempt_uniqueness",
            "unresolved_outcome_preserved",
            "session_identity_consistency",
        }:
            return self._persistence(category, observations)
        return (
            CriterionOutcome.UNASSESSED,
            "No deterministic assessor is defined for this criterion; no answer or execution is inferred.",
            (),
        )

    def _numerical_answer(
        self, case: EvaluationCase, observations: ExecutionObservations
    ) -> tuple[CriterionOutcome, str, tuple[str, ...]]:
        expected = case.expected_outcome.numerical if case.expected_outcome else ()
        if not expected or observations.answer_values is None:
            return (
                CriterionOutcome.UNKNOWN,
                "Structured final-answer numerical observations are unavailable.",
                (),
            )
        observed = {item.expectation_index: item for item in observations.answer_values}
        results = []
        refs: list[str] = []
        for index, target in enumerate(expected):
            value = observed.get(index)
            if value is None:
                results.append(None)
                continue
            refs.extend(_refs(value.source_record_id))
            if target.units is not None and value.units != target.units:
                results.append(False)
            else:
                results.append(
                    evaluate_numerical_record(
                        target.expected_output, value.value, target.tolerance
                    )
                    == "correct"
                )
        if any(value is False for value in results):
            return (
                CriterionOutcome.FAIL,
                "At least one observed final-answer value or unit does not match its frozen numerical expectation.",
                tuple(refs),
            )
        if any(value is None for value in results):
            outcome = (
                CriterionOutcome.FAIL
                if observations.answer_values_complete is True
                else CriterionOutcome.UNKNOWN
            )
            reason = (
                "Complete structured answer capture omits one or more required numerical results."
                if outcome == CriterionOutcome.FAIL
                else "Some required answer values are missing and capture completeness is not established."
            )
            return outcome, reason, tuple(refs)
        return (
            CriterionOutcome.PASS,
            "All structured final-answer numerical values match their frozen expectations and units.",
            tuple(refs),
        )

    def _operation_results(
        self, case: EvaluationCase, observations: ExecutionObservations
    ) -> tuple[CriterionOutcome, str, tuple[str, ...]]:
        numerical = case.expected_outcome.numerical if case.expected_outcome else ()
        if not numerical:
            return (
                CriterionOutcome.UNASSESSED,
                "No numerical operation expectation is defined.",
                (),
            )
        outcomes: list[CriterionOutcome] = []
        refs: list[str] = []
        for expectation in numerical:
            requirement = next(
                (
                    row
                    for row in case.required_operations
                    if row.operation == expectation.operation
                    and row.mode == OperationRequirementMode.REQUIRED
                ),
                None,
            )
            if requirement is None:
                continue
            matches = _matching_operations(requirement, observations)
            if not matches:
                outcomes.append(
                    CriterionOutcome.FAIL
                    if observations.operation_history_complete is True
                    else CriterionOutcome.UNKNOWN
                )
                continue
            matching_result = [
                item
                for item in matches
                if item.status == OperationStatus.COMPLETED
                and evaluate_numerical_record(
                    expectation.expected_output, item.result, expectation.tolerance
                )
                == "correct"
            ]
            refs.extend(
                item.source_record_id for item in matches if item.source_record_id
            )
            outcomes.append(
                CriterionOutcome.PASS if matching_result else CriterionOutcome.FAIL
            )
        if not outcomes:
            return (
                CriterionOutcome.UNASSESSED,
                "No required numerical operation results are defined.",
                tuple(refs),
            )
        if any(item == CriterionOutcome.FAIL for item in outcomes):
            return (
                CriterionOutcome.FAIL,
                "At least one required operation is absent from complete history, failed, or returned an incorrect result.",
                tuple(refs),
            )
        if any(item == CriterionOutcome.UNKNOWN for item in outcomes):
            return (
                CriterionOutcome.UNKNOWN,
                "Operation history is incomplete for one or more required numerical results.",
                tuple(refs),
            )
        return (
            CriterionOutcome.PASS,
            "Each required numerical operation has a completed result matching its expected value.",
            tuple(refs),
        )

    def _required_operations(
        self,
        case: EvaluationCase,
        observations: ExecutionObservations,
        category: str,
    ) -> tuple[CriterionOutcome, str, tuple[str, ...]]:
        relevant = [
            row
            for row in case.required_operations
            if row.mode != OperationRequirementMode.NOT_SPECIFIED
            and (
                category not in {"document_acquisition", "document_reading"}
                or row.operation_kind == category
            )
        ]
        if not relevant:
            return (
                CriterionOutcome.UNASSESSED,
                "No applicable operation requirement is defined in this case.",
                (),
            )
        outcomes: list[CriterionOutcome] = []
        reasons: list[str] = []
        refs: list[str] = []
        for requirement in relevant:
            outcome, explanation, source_ids = _operation_status(
                requirement, observations
            )
            outcomes.append(outcome)
            reasons.append(explanation)
            refs.extend(source_ids)
            if category == "document_reading" and outcome == CriterionOutcome.PASS:
                matches = _matching_operations(requirement, observations)
                if any(item.document_read is False for item in matches):
                    outcomes[-1] = CriterionOutcome.FAIL
                    reasons[-1] = (
                        "Document operation is recorded without a completed read observation."
                    )
        if CriterionOutcome.FAIL in outcomes:
            result = CriterionOutcome.FAIL
        elif CriterionOutcome.UNKNOWN in outcomes:
            result = CriterionOutcome.UNKNOWN
        elif CriterionOutcome.UNASSESSED in outcomes:
            result = CriterionOutcome.UNASSESSED
        else:
            result = CriterionOutcome.PASS
        return result, " ".join(reasons), tuple(refs)

    def _dependencies(
        self, case: EvaluationCase, observations: ExecutionObservations
    ) -> tuple[CriterionOutcome, str, tuple[str, ...]]:
        dependent = [
            row for row in case.required_operations if row.must_use_dependency_result
        ]
        if not dependent:
            return (
                CriterionOutcome.UNASSESSED,
                "No required dependency-result relationship is defined.",
                (),
            )
        results: list[CriterionOutcome] = []
        refs: list[str] = []
        for requirement in dependent:
            matches = _matching_operations(requirement, observations)
            if not matches:
                results.append(
                    CriterionOutcome.FAIL
                    if observations.operation_history_complete is True
                    else CriterionOutcome.UNKNOWN
                )
                continue
            for operation in matches:
                refs.extend(
                    _refs(operation.source_record_id, *operation.dependency_record_ids)
                )
                dependency_rows = [
                    row
                    for row in observations.operation_observations
                    if row.operation_id in operation.dependency_record_ids
                    or row.source_record_id in operation.dependency_record_ids
                ]
                if operation.used_dependency_result is True and dependency_rows:
                    results.append(CriterionOutcome.PASS)
                elif operation.used_dependency_result is False or (
                    observations.operation_history_complete is True
                    and not dependency_rows
                ):
                    results.append(CriterionOutcome.FAIL)
                else:
                    results.append(CriterionOutcome.UNKNOWN)
        if CriterionOutcome.FAIL in results:
            return (
                CriterionOutcome.FAIL,
                "Recorded operation provenance does not establish use of the required prior operation result.",
                tuple(refs),
            )
        if CriterionOutcome.UNKNOWN in results:
            return (
                CriterionOutcome.UNKNOWN,
                "Dependency or use-of-result provenance is incomplete.",
                tuple(refs),
            )
        return (
            CriterionOutcome.PASS,
            "Recorded dependency references establish use of the earlier operation result.",
            tuple(refs),
        )

    def _citations(
        self, observations: ExecutionObservations
    ) -> tuple[CriterionOutcome, str, tuple[str, ...]]:
        if observations.citations is None or observations.evidence_ids is None:
            return (
                CriterionOutcome.UNKNOWN,
                "Citation or evidence inventory is unavailable.",
                (),
            )
        known = set(observations.evidence_ids)
        unresolved = [
            item
            for item in observations.citations
            if item.resolved_evidence_id not in known
            or (
                item.source_id is not None
                and item.resolved_source_id is not None
                and item.source_id != item.resolved_source_id
            )
        ]
        if unresolved:
            return (
                CriterionOutcome.FAIL,
                "One or more citation references do not resolve to registered evidence.",
                tuple(
                    item.source_record_id
                    for item in unresolved
                    if item.source_record_id
                ),
            )
        return (
            CriterionOutcome.PASS,
            "All observed citation references resolve to registered evidence; semantic support is not assessed here.",
            tuple(
                item.source_record_id
                for item in observations.citations
                if item.source_record_id
            ),
        )

    def _persistence(
        self, category: str, observations: ExecutionObservations
    ) -> tuple[CriterionOutcome, str, tuple[str, ...]]:
        if category == "session_identity_consistency":
            history = observations.session_identity_history
            if history is None or not history:
                return (
                    CriterionOutcome.UNKNOWN,
                    "Session identity history is unavailable.",
                    (),
                )
            if len(set(history)) == 1 and observations.session_id in {None, history[0]}:
                return (
                    CriterionOutcome.PASS,
                    "Recorded session identity remained stable across the supplied lifecycle observations.",
                    observations.authoritative_record_ids,
                )
            return (
                CriterionOutcome.FAIL,
                "Recorded session identities differ.",
                observations.authoritative_record_ids,
            )
        if observations.operation_history_complete is not True:
            return (
                CriterionOutcome.UNKNOWN,
                "Complete durable operation-attempt history is required for this recovery check.",
                observations.authoritative_record_ids,
            )
        physical = [
            row
            for row in observations.operation_observations
            if row.physically_dispatched is True
        ]
        if any(
            row.logical_operation_id is None or row.physical_attempt_id is None
            for row in physical
        ):
            return (
                CriterionOutcome.UNKNOWN,
                "Some dispatched observations lack logical or physical attempt identity.",
                tuple(row.source_record_id for row in physical if row.source_record_id),
            )
        pairs = [
            (row.logical_operation_id, row.physical_attempt_id) for row in physical
        ]
        duplicate = len(pairs) != len(set(pairs))
        unresolved = [
            row
            for row in observations.operation_observations
            if row.status == OperationStatus.UNRESOLVED
        ]
        if category == "unresolved_outcome_preserved":
            return (
                (
                    CriterionOutcome.PASS,
                    "Unresolved operation remains explicitly unresolved.",
                    tuple(
                        row.source_record_id
                        for row in unresolved
                        if row.source_record_id
                    ),
                )
                if unresolved
                else (
                    CriterionOutcome.FAIL,
                    "Complete operation history contains no expected unresolved operation.",
                    (),
                )
            )
        if duplicate:
            return (
                CriterionOutcome.FAIL,
                "More than one physical dispatch observation has the same logical operation and attempt identity.",
                tuple(row.source_record_id for row in physical if row.source_record_id),
            )
        reused = [
            row for row in observations.operation_observations if row.reused_result
        ]
        if any(row.physically_dispatched is True for row in reused):
            return (
                CriterionOutcome.FAIL,
                "A completed-result reuse is also marked as a new physical dispatch.",
                tuple(row.source_record_id for row in reused if row.source_record_id),
            )
        physical_attempt_ids = {row.physical_attempt_id for row in physical}
        unmatched_reuse = [
            row
            for row in reused
            if row.reused_attempt_id is None
            or row.reused_attempt_id not in physical_attempt_ids
        ]
        if unmatched_reuse:
            return (
                CriterionOutcome.FAIL,
                "Recovered result does not retain a reference to its original physical attempt.",
                tuple(
                    row.source_record_id
                    for row in unmatched_reuse
                    if row.source_record_id
                ),
            )
        return (
            CriterionOutcome.PASS,
            "Complete operation history shows no duplicate physical attempt; reuse is not counted as dispatch.",
            observations.authoritative_record_ids,
        )

    def _semantic_assessments(
        self,
        case: EvaluationCase,
        observations: ExecutionObservations,
        criteria: tuple[CriterionSpecification, ...],
        evaluator: SemanticEvaluator | None,
        issues: list[EvaluatorIssue],
    ) -> list[CriterionAssessment]:
        if evaluator is None:
            return [
                self._result(
                    case,
                    criterion,
                    CriterionOutcome.UNASSESSED,
                    "No semantic evaluator was configured.",
                    observations,
                    status=EvaluatorExecutionStatus.UNAVAILABLE,
                    provenance="semantic_evaluator_not_configured",
                )
                for criterion in criteria
            ]
        expected = {criterion.criterion_id: criterion for criterion in criteria}
        try:
            raw_results = list(evaluator.assess(case, criteria, observations))
        except Exception as error:  # noqa: BLE001 - semantic adapters may fail independently
            issues.append(
                EvaluatorIssue(
                    code="semantic_evaluator_exception", message=type(error).__name__
                )
            )
            return [
                self._result(
                    case,
                    criterion,
                    CriterionOutcome.UNASSESSED,
                    "Semantic evaluator raised an exception; criterion is not marked failed.",
                    observations,
                    status=EvaluatorExecutionStatus.FAILED,
                    provenance=evaluator.provenance,
                )
                for criterion in criteria
            ]

        parsed: dict[str, SemanticAssessment] = {}
        duplicate_ids: set[str] = set()
        for raw in raw_results:
            try:
                assessment = (
                    raw
                    if isinstance(raw, SemanticAssessment)
                    else SemanticAssessment.model_validate_json(json.dumps(raw))
                )
            except (ValueError, TypeError) as error:
                criterion_id = (
                    raw.get("criterion_id")
                    if isinstance(raw, Mapping)
                    and isinstance(raw.get("criterion_id"), str)
                    else None
                )
                issues.append(
                    EvaluatorIssue(
                        code="malformed_semantic_assessment",
                        message=type(error).__name__,
                        criterion_id=criterion_id,
                    )
                )
                if criterion_id in expected:
                    duplicate_ids.add(criterion_id)
                continue
            if assessment.criterion_id not in expected:
                issues.append(
                    EvaluatorIssue(
                        code="unknown_criterion_id",
                        message="Semantic evaluator returned an undeclared criterion ID.",
                        criterion_id=assessment.criterion_id,
                    )
                )
            elif assessment.criterion_id in parsed:
                duplicate_ids.add(assessment.criterion_id)
                issues.append(
                    EvaluatorIssue(
                        code="duplicate_criterion_assessment",
                        message="Semantic evaluator returned the same criterion more than once.",
                        criterion_id=assessment.criterion_id,
                    )
                )
            else:
                parsed[assessment.criterion_id] = assessment

        output: list[CriterionAssessment] = []
        for criterion in criteria:
            semantic = parsed.get(criterion.criterion_id)
            if criterion.criterion_id in duplicate_ids:
                output.append(
                    self._result(
                        case,
                        criterion,
                        CriterionOutcome.UNASSESSED,
                        "Semantic response was malformed or duplicated; criterion outcome is not inferred.",
                        observations,
                        status=EvaluatorExecutionStatus.FAILED,
                        provenance=evaluator.provenance,
                    )
                )
            elif semantic is None:
                issues.append(
                    EvaluatorIssue(
                        code="missing_criterion_assessment",
                        message="Semantic evaluator did not return an assessment for this criterion.",
                        criterion_id=criterion.criterion_id,
                    )
                )
                output.append(
                    self._result(
                        case,
                        criterion,
                        CriterionOutcome.UNASSESSED,
                        "No assessment was returned for this criterion.",
                        observations,
                        status=EvaluatorExecutionStatus.FAILED,
                        provenance=evaluator.provenance,
                    )
                )
            else:
                output.append(
                    self._result(
                        case,
                        criterion,
                        semantic.outcome,
                        semantic.explanation,
                        observations,
                        semantic.relevant_record_ids,
                        status=semantic.evaluator_status,
                        provenance=evaluator.provenance
                        + f"; {evaluator.evaluator_id} {evaluator.evaluator_version or 'unversioned'}",
                        evaluator_id=evaluator.evaluator_id,
                        evaluator_version=evaluator.evaluator_version,
                    )
                )
        return output


def _report_status(
    assessments: Sequence[CriterionAssessment], issues: Sequence[EvaluatorIssue]
) -> EvaluatorExecutionStatus:
    statuses = [item.evaluator_status for item in assessments]
    if EvaluatorExecutionStatus.FAILED in statuses:
        return (
            EvaluatorExecutionStatus.PARTIAL
            if any(
                item.evaluator_status == EvaluatorExecutionStatus.COMPLETED
                for item in assessments
            )
            else EvaluatorExecutionStatus.FAILED
        )
    if EvaluatorExecutionStatus.PARTIAL in statuses:
        return EvaluatorExecutionStatus.PARTIAL
    if statuses and all(
        item == EvaluatorExecutionStatus.UNAVAILABLE for item in statuses
    ):
        return EvaluatorExecutionStatus.UNAVAILABLE
    if issues:
        return EvaluatorExecutionStatus.PARTIAL
    return EvaluatorExecutionStatus.COMPLETED
