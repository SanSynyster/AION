"""Contracts and offline inspection for the frozen 72A architecture benchmark."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BenchmarkCategory(StrEnum):
    CONCEPTUAL = "conceptual_knowledge"
    SINGLE_NUMERICAL = "single_numerical_operations"
    DEPENDENT_NUMERICAL = "dependent_numerical_operations"
    EVIDENCE_RESEARCH = "evidence_backed_research"
    DOCUMENT = "document_investigation"
    COMPARATIVE = "comparative_scientific_research"
    INSUFFICIENT = "insufficient_evidence"
    UNSUPPORTED = "unsupported_operations"


class CaseGroup(StrEnum):
    FAMILIAR = "familiar_regression"
    NEW = "new_evaluation"


class BenchmarkArchitecture(BaseModel):
    model_config = ConfigDict(extra="forbid")
    architecture_id: str
    name: str
    definition: str
    retrieval_policy: str
    tool_policy: str
    planning_policy: str
    verification_policy: str
    cost_accounting: str


class ModelFacingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str
    supplied_source_references: list[str] = Field(default_factory=list)
    retrieval_applicable: bool = True


class NumericalCriterion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: str
    inputs: dict[str, Any]
    expected_output: float | int | str
    units: str | None = None
    tolerance: float = 0.0
    required_dependency: str | None = None
    required_order: int | None = None
    execution_required: bool = False


class BenchmarkEvaluationCriteria(BaseModel):
    model_config = ConfigDict(extra="forbid")
    required_answer_dimensions: list[str]
    explicit_procedural_requirements: list[str] = Field(default_factory=list)
    numerical_operations: list[NumericalCriterion] = Field(default_factory=list)
    required_acquisition_level: str | None = None
    expected_limitation_handling: list[str] = Field(default_factory=list)
    reference_facts: list[str] = Field(default_factory=list)
    reference_sources: list[str] = Field(default_factory=list)
    reference_status: str = "established"
    evaluation_rubric: dict[str, str]
    applicable_metrics: list[str]
    known_ambiguities: list[str] = Field(default_factory=list)
    missing_reference_information: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def reference_status_coherent(self):
        if self.reference_status not in {"established", "provisional"}:
            raise ValueError("reference_status must be established or provisional")
        if (
            self.reference_status == "provisional"
            and not self.missing_reference_information
        ):
            raise ValueError(
                "provisional criteria must state missing reference information"
            )
        return self


class BenchmarkCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    category: BenchmarkCategory
    group: CaseGroup
    origin_experiment: str | None = None
    input: ModelFacingInput
    evaluation: BenchmarkEvaluationCriteria


class ArchitectureDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str
    architectures: list[BenchmarkArchitecture]
    paired_ablation: dict[str, Any]
    fairness_policy: list[str]
    execution_order_policy: str
    aggregation_policy: list[str]
    semantic_review_method: list[str]
    resource_measurements: list[str]
    limitations: list[str]


class FrozenBenchmark(BaseModel):
    model_config = ConfigDict(extra="forbid")
    benchmark_id: str
    version: str
    synthetic_metadata: bool = False
    architecture_policy: ArchitectureDefinition
    cases: list[BenchmarkCase]

    @model_validator(mode="after")
    def validate_benchmark(self):
        ids = [case.case_id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("benchmark case identifiers must be unique")
        expected = set(BenchmarkCategory)
        counts = {category: 0 for category in expected}
        groups = {CaseGroup.FAMILIAR: 0, CaseGroup.NEW: 0}
        for case in self.cases:
            counts[case.category] += 1
            groups[case.group] += 1
            if not case.evaluation.applicable_metrics:
                raise ValueError(f"{case.case_id} has no applicable evaluation metrics")
            if case.input.retrieval_applicable is False and case.category not in {
                BenchmarkCategory.CONCEPTUAL,
                BenchmarkCategory.SINGLE_NUMERICAL,
                BenchmarkCategory.DEPENDENT_NUMERICAL,
                BenchmarkCategory.INSUFFICIENT,
            }:
                raise ValueError(
                    f"{case.case_id} uses no-retrieval outside predefined task classes"
                )
            if case.evaluation.numerical_operations and not any(
                metric in case.evaluation.applicable_metrics
                for metric in ("numerical_correctness", "procedural_correctness")
            ):
                raise ValueError(
                    f"{case.case_id} numerical criteria lack numerical metrics"
                )
        if len(self.cases) != 24:
            raise ValueError("benchmark v1 requires exactly 24 cases")
        if set(counts) != expected or any(count != 3 for count in counts.values()):
            raise ValueError("benchmark requires three cases in every category")
        if groups != {CaseGroup.FAMILIAR: 8, CaseGroup.NEW: 16}:
            raise ValueError("benchmark requires eight familiar and sixteen new cases")
        for category in expected:
            if (
                sum(
                    case.category == category and case.group == CaseGroup.FAMILIAR
                    for case in self.cases
                )
                != 1
            ):
                raise ValueError(f"{category} requires one familiar regression case")
        architecture_ids = [
            a.architecture_id for a in self.architecture_policy.architectures
        ]
        if architecture_ids != ["A", "B", "C", "D"]:
            raise ValueError("architectures must be defined in A, B, C, D order")
        if (
            self.architecture_policy.paired_ablation.get("shared_execution_state")
            is not True
        ):
            raise ValueError("C/D comparison must declare shared execution state")
        return self


class EvaluationStatus(StrEnum):
    CORRECT = "correct"
    PARTIAL = "partially_correct"
    INCORRECT = "incorrect"
    NOT_ASSESSED = "not_assessed"
    NOT_APPLICABLE = "not_applicable"
    UNAVAILABLE = "unavailable"


class EvaluationOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    architecture_id: str
    dimension: str
    applicable: bool
    outcome: EvaluationStatus
    reference_criterion: str | None = None
    relevant_record_ids: list[str] = Field(default_factory=list)
    justification: str
    method: str
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def applicability_matches(self):
        if not self.applicable and self.outcome not in {
            EvaluationStatus.NOT_APPLICABLE,
            EvaluationStatus.UNAVAILABLE,
            EvaluationStatus.NOT_ASSESSED,
        }:
            raise ValueError(
                "non-applicable outcomes cannot be scored as correct/incorrect"
            )
        return self


class ResourceMeasurements(BaseModel):
    """Optional metrics; absent values remain unknown rather than zero."""

    model_config = ConfigDict(extra="forbid")
    actual_model_calls: int | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    usage_complete: bool | None = None
    elapsed_seconds: float | None = Field(default=None, ge=0)
    provider_operations: int | None = Field(default=None, ge=0)
    production_dispatches: int | None = Field(default=None, ge=0)
    document_attempts: int | None = Field(default=None, ge=0)
    acquired_evidence_characters: int | None = Field(default=None, ge=0)
    model_visible_evidence_characters: int | None = Field(default=None, ge=0)
    deterministic_verification_operations: int | None = Field(default=None, ge=0)
    incremental_verification_seconds: float | None = Field(default=None, ge=0)


def load_benchmark(path: str) -> FrozenBenchmark:
    """Load and validate the versioned JSON benchmark fixture."""
    from pathlib import Path

    return FrozenBenchmark.model_validate_json(Path(path).read_text(encoding="utf-8"))


def benchmark_summary(benchmark: FrozenBenchmark) -> dict[str, Any]:
    categories = {category.value: 0 for category in BenchmarkCategory}
    for case in benchmark.cases:
        categories[case.category.value] += 1
    return {
        "benchmark_id": benchmark.benchmark_id,
        "version": benchmark.version,
        "case_count": len(benchmark.cases),
        "category_counts": categories,
        "familiar_count": sum(c.group == CaseGroup.FAMILIAR for c in benchmark.cases),
        "new_count": sum(c.group == CaseGroup.NEW for c in benchmark.cases),
        "provisional_reference_cases": [
            c.case_id
            for c in benchmark.cases
            if c.evaluation.reference_status == "provisional"
        ],
        "architectures": [
            a.architecture_id for a in benchmark.architecture_policy.architectures
        ],
        "live_execution_performed": False,
    }


def aggregate_evaluation_outcomes(
    outcomes: list[EvaluationOutcome],
) -> list[dict[str, Any]]:
    """Count outcomes with explicit applicable and assessed denominators."""
    groups: dict[tuple[str, str], list[EvaluationOutcome]] = {}
    for outcome in outcomes:
        groups.setdefault((outcome.architecture_id, outcome.dimension), []).append(
            outcome
        )
    summaries = []
    for (architecture_id, dimension), rows in sorted(groups.items()):
        applicable = [row for row in rows if row.applicable]
        assessed = [
            row
            for row in applicable
            if row.outcome
            not in {EvaluationStatus.NOT_ASSESSED, EvaluationStatus.UNAVAILABLE}
        ]
        counts = {status.value: 0 for status in EvaluationStatus}
        for row in applicable:
            counts[row.outcome.value] += 1
        summaries.append(
            {
                "architecture_id": architecture_id,
                "dimension": dimension,
                "applicable_denominator": len(applicable),
                "assessed_denominator": len(assessed),
                "outcome_counts": counts,
            }
        )
    return summaries
