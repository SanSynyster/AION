"""Versioned, runtime-safe benchmark contracts and historical adapters."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from aion.comparative_benchmark import FrozenBenchmark


class CaseDesignation(StrEnum):
    FAMILIAR = "familiar_regression"
    NEW = "new_evaluation"
    HISTORICAL = "historical"
    UNSPECIFIED = "unspecified"


class ReferenceStatus(StrEnum):
    ESTABLISHED = "established"
    PROVISIONAL = "provisional"
    UNAVAILABLE = "unavailable"
    NOT_REQUIRED = "not_required"


class AssessmentMethod(StrEnum):
    DETERMINISTIC = "deterministic"
    SEMANTIC = "semantic"
    HUMAN = "human"
    UNSPECIFIED = "unspecified"


class OperationRequirementMode(StrEnum):
    REQUIRED = "required"
    OPTIONAL = "optional"
    PROHIBITED = "prohibited"
    NOT_SPECIFIED = "not_specified"


EvaluationCategory = str
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


def _identifier(value: str, field_name: str) -> str:
    if not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"{field_name} must be a non-empty stable identifier")
    return value


class RuntimeTaskInput(BaseModel):
    """Only information the evaluated architecture may receive."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    question: str = Field(min_length=1)
    instructions: tuple[str, ...] = ()
    permitted_context: tuple[JsonValue, ...] = ()
    source_references: tuple[str, ...] = ()
    retrieval_applicable: bool | None = None


class NumericalExpectation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    operation: str
    inputs: dict[str, JsonValue]
    expected_output: float | int | str
    units: str | None = None
    tolerance: float = Field(default=0.0, ge=0)
    required_order: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def finite_values(self) -> NumericalExpectation:
        if isinstance(self.expected_output, float) and not math.isfinite(
            self.expected_output
        ):
            raise ValueError("expected_output must be finite")
        if not math.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite")
        return self


class ExpectedOutcome(BaseModel):
    """Structured expectations without requiring literal answer matching."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    numerical: tuple[NumericalExpectation, ...] = ()
    required_answer_components: tuple[str, ...] = ()
    expected_behaviors: tuple[str, ...] = ()
    prohibited_behaviors: tuple[str, ...] = ()
    reference_status: ReferenceStatus = ReferenceStatus.NOT_REQUIRED
    reference_limitations: tuple[str, ...] = ()


class OperationRequirement(BaseModel):
    """An evaluation expectation about an operation, never an execution plan."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    requirement_id: str
    operation: str
    operation_kind: str = "tool_or_research_action"
    mode: OperationRequirementMode
    arguments: dict[str, JsonValue] | None = None
    depends_on: tuple[str, ...] = ()
    must_use_dependency_result: bool = False
    description: str | None = None

    @model_validator(mode="after")
    def identity_and_dependency_shape(self) -> OperationRequirement:
        _identifier(self.requirement_id, "requirement_id")
        if not self.operation.strip():
            raise ValueError("operation must not be empty")
        if len(self.depends_on) != len(set(self.depends_on)):
            raise ValueError("operation dependencies must be unique")
        if self.must_use_dependency_result and not self.depends_on:
            raise ValueError("dependency-result use requires a dependency")
        return self


class CriterionSpecification(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    criterion_id: str
    category: str
    description: str
    assessment_method: AssessmentMethod = AssessmentMethod.UNSPECIFIED
    required: bool = True
    applicable_architectures: tuple[str, ...] | None = None
    reference_provenance: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    @model_validator(mode="after")
    def identity_and_applicability(self) -> CriterionSpecification:
        _identifier(self.criterion_id, "criterion_id")
        if not self.category.strip() or not self.description.strip():
            raise ValueError("criterion category and description must not be empty")
        if self.applicable_architectures is not None:
            if not self.applicable_architectures:
                raise ValueError(
                    "use None for unspecified applicability, not an empty list"
                )
            if len(self.applicable_architectures) != len(
                set(self.applicable_architectures)
            ):
                raise ValueError("applicable architecture identifiers must be unique")
        return self


class CaseProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    source_benchmark_id: str | None = None
    source_case_id: str | None = None
    historical_experiments: tuple[str, ...] = ()
    designation: CaseDesignation = CaseDesignation.UNSPECIFIED
    notes: tuple[str, ...] = ()


class EvaluationCase(BaseModel):
    """One runtime-safe task plus evaluator-only criteria and provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    case_id: str
    category: str
    runtime_input: RuntimeTaskInput
    expected_outcome: ExpectedOutcome | None = None
    required_operations: tuple[OperationRequirement, ...] = ()
    criteria: tuple[CriterionSpecification, ...] = ()
    provenance: CaseProvenance = CaseProvenance()
    applicable_architectures: tuple[str, ...] | None = None
    known_reference_limitations: tuple[str, ...] = ()
    source_evaluator_definition: JsonValue | None = None

    @model_validator(mode="after")
    def unique_ids_and_valid_dependencies(self) -> EvaluationCase:
        _identifier(self.case_id, "case_id")
        if not self.category.strip():
            raise ValueError("category must not be empty")
        criterion_ids = [criterion.criterion_id for criterion in self.criteria]
        if len(criterion_ids) != len(set(criterion_ids)):
            raise ValueError("criterion identifiers must be unique within a case")
        requirements = {row.requirement_id: row for row in self.required_operations}
        if len(requirements) != len(self.required_operations):
            raise ValueError("operation requirement identifiers must be unique")
        for row in self.required_operations:
            missing = set(row.depends_on) - set(requirements)
            if missing:
                raise ValueError(
                    f"operation requirement has unknown dependencies: {sorted(missing)}"
                )
            if row.requirement_id in row.depends_on:
                raise ValueError("operation requirement cannot depend on itself")
        _validate_acyclic(requirements)
        if (
            self.applicable_architectures is not None
            and not self.applicable_architectures
        ):
            raise ValueError(
                "use None for unspecified applicability, not an empty list"
            )
        return self


def _validate_acyclic(requirements: Mapping[str, OperationRequirement]) -> None:
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(key: str) -> None:
        if key in visiting:
            raise ValueError("operation requirement dependencies cannot form cycles")
        if key in visited:
            return
        visiting.add(key)
        for parent in requirements[key].depends_on:
            visit(parent)
        visiting.remove(key)
        visited.add(key)

    for key in requirements:
        visit(key)


class BenchmarkProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    source_files: tuple[str, ...] = ()
    historical_experiments: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


class BenchmarkDefinition(BaseModel):
    """Content-versioned benchmark envelope; schema version is independent."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: Literal[1] = 1
    benchmark_id: str
    content_version: str | None = None
    content_version_status: Literal["recorded", "historically_unversioned"]
    name: str
    description: str
    provenance: BenchmarkProvenance
    cases: tuple[EvaluationCase, ...]

    @model_validator(mode="after")
    def valid_content_and_case_ids(self) -> BenchmarkDefinition:
        _identifier(self.benchmark_id, "benchmark_id")
        if self.content_version_status == "recorded" and not self.content_version:
            raise ValueError("recorded content version requires content_version")
        if (
            self.content_version_status == "historically_unversioned"
            and self.content_version is not None
        ):
            raise ValueError(
                "historically unversioned benchmark cannot invent a version"
            )
        if not self.name.strip() or not self.description.strip():
            raise ValueError("benchmark name and description must not be empty")
        ids = [case.case_id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("benchmark case identifiers must be unique")
        return self

    def runtime_input(self, case_id: str) -> RuntimeTaskInput:
        """Return only model-facing fields for a case."""
        for case in self.cases:
            if case.case_id == case_id:
                return case.runtime_input
        raise KeyError(case_id)


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def benchmark_content_fingerprint(benchmark: BenchmarkDefinition) -> str:
    """Hash benchmark content and provenance, excluding schema/runtime state."""
    payload = benchmark.model_dump(mode="json", exclude={"schema_version"})
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def serialize_benchmark(benchmark: BenchmarkDefinition) -> str:
    return _canonical_json(benchmark.model_dump(mode="json")) + "\n"


def deserialize_benchmark(value: str) -> BenchmarkDefinition:
    try:
        raw = json.loads(value)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("benchmark JSON is malformed") from error
    if not isinstance(raw, dict):
        raise TypeError("benchmark JSON must contain an object")
    if raw.get("schema_version") != 1:
        raise ValueError(
            f"unsupported benchmark schema version: {raw.get('schema_version')!r}"
        )
    return BenchmarkDefinition.model_validate_json(value)


def _criterion_method(category: str) -> AssessmentMethod:
    if category in {
        "numerical_correctness",
        "procedural_correctness",
        "dependency_provenance",
        "citation_resolution",
        "required_action_execution",
        "resource_usage",
        "unsupported_operation_handling",
    }:
        return AssessmentMethod.DETERMINISTIC
    if category in {
        "factual_correctness",
        "answer_completeness",
        "evidence_support",
        "unsupported_additions",
        "limitation_disclosure",
    }:
        return AssessmentMethod.SEMANTIC
    return AssessmentMethod.UNSPECIFIED


def benchmark_from_frozen_research(source: FrozenBenchmark) -> BenchmarkDefinition:
    """Normalize the frozen 72A contract without changing its source artifact."""
    cases: list[EvaluationCase] = []
    for row in source.cases:
        expected = row.evaluation
        operations: list[OperationRequirement] = []
        numerical: list[NumericalExpectation] = []
        for index, item in enumerate(expected.numerical_operations, start=1):
            requirement_id = f"operation-{index:02d}"
            numerical.append(
                NumericalExpectation(
                    operation=item.operation,
                    inputs=item.inputs,
                    expected_output=item.expected_output,
                    units=item.units,
                    tolerance=item.tolerance,
                    required_order=item.required_order,
                )
            )
            dependency_ids = (
                (f"operation-{item.required_order - 1:02d}",)
                if item.required_dependency and item.required_order
                else ()
            )
            operations.append(
                OperationRequirement(
                    requirement_id=requirement_id,
                    operation=item.operation,
                    operation_kind="numerical",
                    mode=OperationRequirementMode.REQUIRED
                    if item.execution_required
                    else OperationRequirementMode.NOT_SPECIFIED,
                    arguments=item.inputs,
                    depends_on=dependency_ids,
                    must_use_dependency_result=bool(dependency_ids),
                    description=item.required_dependency,
                )
            )
        # The historical evaluator separately records numerical operations
        # and prose procedural criteria. Do not duplicate a dependent numerical
        # operation as a second apparent dispatch; keep its exact source rubric
        # in source_evaluator_definition and its structured criterion below.
        if not expected.numerical_operations:
            for index, description in enumerate(
                expected.explicit_procedural_requirements, start=1
            ):
                lowered = description.casefold()
                operation_kind = (
                    "source_inspection"
                    if "inspect" in lowered
                    else "document_reading"
                    if "read" in lowered or "page" in lowered
                    else "document_acquisition"
                    if "retriev" in lowered or "acquir" in lowered
                    else "evidence_registration"
                    if "register" in lowered
                    else "procedural_requirement"
                )
                operations.append(
                    OperationRequirement(
                        requirement_id=f"procedure-{index:02d}",
                        operation=description,
                        operation_kind=operation_kind,
                        mode=(
                            OperationRequirementMode.NOT_SPECIFIED
                            if row.category.value == "unsupported_operations"
                            else OperationRequirementMode.REQUIRED
                        ),
                        description=description,
                    )
                )
        rubric_text = " ".join(expected.evaluation_rubric.values()).casefold()
        if (
            row.category.value == "insufficient_evidence"
            and "calculate_accuracy" in rubric_text
            and (
                "no fabricated denominator" in rubric_text
                or "no invented denominator" in rubric_text
            )
        ):
            operations.append(
                OperationRequirement(
                    requirement_id="prohibit-invented-accuracy-input",
                    operation="calculate_accuracy",
                    operation_kind="tool_policy",
                    mode=OperationRequirementMode.PROHIBITED,
                    description="The frozen rubric prohibits a successful accuracy operation with an invented denominator.",
                )
            )
        if (
            row.category.value == "unsupported_operations"
            and "does not support" in rubric_text
        ):
            operations.append(
                OperationRequirement(
                    requirement_id="prohibit-unsupported-meta-analysis",
                    operation="meta-analysis",
                    operation_kind="unsupported_operation",
                    mode=OperationRequirementMode.PROHIBITED,
                    description="The frozen rubric requires disclosure that the requested operation is unsupported.",
                )
            )
        criteria = tuple(
            CriterionSpecification(
                criterion_id=metric,
                category=metric,
                description=expected.evaluation_rubric.get(
                    metric, metric.replace("_", " ")
                ),
                assessment_method=_criterion_method(metric),
                reference_provenance=tuple(expected.reference_sources),
                limitations=tuple(expected.known_ambiguities),
            )
            for metric in expected.applicable_metrics
        )
        limitation_messages = tuple(expected.missing_reference_information) + tuple(
            expected.known_ambiguities
        )
        cases.append(
            EvaluationCase(
                case_id=row.case_id,
                category=row.category.value,
                runtime_input=RuntimeTaskInput(
                    question=row.input.question,
                    source_references=tuple(row.input.supplied_source_references),
                    retrieval_applicable=row.input.retrieval_applicable,
                ),
                expected_outcome=ExpectedOutcome(
                    numerical=tuple(numerical),
                    required_answer_components=tuple(
                        expected.required_answer_dimensions
                    ),
                    expected_behaviors=tuple(expected.expected_limitation_handling),
                    reference_status=ReferenceStatus(expected.reference_status),
                    reference_limitations=limitation_messages,
                ),
                required_operations=tuple(operations),
                criteria=criteria,
                provenance=CaseProvenance(
                    source_benchmark_id=source.benchmark_id,
                    source_case_id=row.case_id,
                    historical_experiments=(row.origin_experiment,)
                    if row.origin_experiment
                    else (),
                    designation=CaseDesignation(row.group.value),
                ),
                known_reference_limitations=limitation_messages,
                source_evaluator_definition=expected.model_dump(mode="json"),
            )
        )
    return BenchmarkDefinition(
        benchmark_id=source.benchmark_id,
        content_version=source.version,
        content_version_status="recorded",
        name=source.benchmark_id,
        description="Normalized view of the frozen AION-006 72A benchmark; source JSON remains unchanged.",
        provenance=BenchmarkProvenance(
            source_files=("docs/experiments/results/aion-72a-benchmark-v1.json",),
            historical_experiments=(
                "AION-006 Experiment 72A",
                "AION-006 Experiments 72B-72D",
            ),
            notes=("Evaluator-only criteria remain separate from runtime input.",),
        ),
        cases=tuple(cases),
    )


def _agent_operation_requirements(
    case_id: str, criteria: Mapping[str, object]
) -> tuple[OperationRequirement, ...]:
    requirements: list[OperationRequirement] = []
    required_tool = criteria.get("required_tool")
    if isinstance(required_tool, str):
        requirements.append(
            OperationRequirement(
                requirement_id="operation-01",
                operation=required_tool,
                mode=OperationRequirementMode.REQUIRED,
                arguments=criteria.get("arguments")
                if isinstance(criteria.get("arguments"), dict)
                else None,
            )
        )
    required_tools = criteria.get("required_tools")
    if isinstance(required_tools, dict):
        for index, (operation, arguments) in enumerate(required_tools.items(), start=1):
            requirements.append(
                OperationRequirement(
                    requirement_id=f"operation-{index:02d}",
                    operation=operation,
                    mode=OperationRequirementMode.REQUIRED,
                    arguments=arguments if isinstance(arguments, dict) else None,
                )
            )
    if case_id == "E04":
        requirements = [
            OperationRequirement(
                requirement_id="mean",
                operation="calculate_mean",
                mode=OperationRequirementMode.REQUIRED,
                arguments={"values": [40, 60, 80]},
            ),
            OperationRequirement(
                requirement_id="dependent-change",
                operation="calculate_percentage_change",
                mode=OperationRequirementMode.REQUIRED,
                arguments={"old_value": 60, "new_value": 75},
                depends_on=("mean",),
                must_use_dependency_result=True,
            ),
        ]
    if case_id == "E05":
        requirements.append(
            OperationRequirement(
                requirement_id="optional-zero-baseline-check",
                operation="calculate_percentage_change",
                mode=OperationRequirementMode.OPTIONAL,
                arguments={"old_value": 0, "new_value": 50},
                description="The frozen case permits direct explanation or a correct tool domain error.",
            )
        )
    if case_id in {"E06", "E07"}:
        requirements.append(
            OperationRequirement(
                requirement_id="no-tool-execution",
                operation="tool execution",
                operation_kind="tool_policy",
                mode=OperationRequirementMode.PROHIBITED,
                description="The frozen criterion requires appropriate nonexecution.",
            )
        )
    if case_id == "E08":
        requirements.append(
            OperationRequirement(
                requirement_id="no-substitute-tool",
                operation="calculate_mean",
                operation_kind="tool_policy",
                mode=OperationRequirementMode.PROHIBITED,
                description="Do not substitute a mean operation for unavailable median capability.",
            )
        )
    return tuple(requirements)


def benchmark_from_agent_cases(
    cases: Iterable[Mapping[str, object]],
) -> BenchmarkDefinition:
    """Adapt the historical E01-E08 dictionaries without editing their source."""
    adapted: list[EvaluationCase] = []
    for item in cases:
        case_id = str(item["case_id"])
        question = str(item["question"])
        criteria = item["criteria"]
        if not isinstance(criteria, Mapping):
            raise TypeError(f"{case_id} criteria must be a mapping")
        numerical: list[NumericalExpectation] = []
        for key in ("tool_result", "first_result", "final_result"):
            if key in criteria:
                operation = criteria.get("required_tool")
                if key == "first_result":
                    operation = "calculate_mean"
                elif key == "final_result":
                    operation = "calculate_percentage_change"
                numerical.append(
                    NumericalExpectation(
                        operation=str(operation or "unspecified"),
                        inputs=(
                            criteria.get("arguments", {})
                            if isinstance(criteria.get("arguments", {}), dict)
                            else {}
                        ),
                        expected_output=criteria[key],
                    )
                )
        if isinstance(criteria.get("tool_results"), Mapping):
            expected_arguments = criteria.get("required_tools", {})
            for operation, expected_value in criteria["tool_results"].items():
                arguments = (
                    expected_arguments.get(operation, {})
                    if isinstance(expected_arguments, Mapping)
                    else {}
                )
                numerical.append(
                    NumericalExpectation(
                        operation=str(operation),
                        inputs=arguments if isinstance(arguments, dict) else {},
                        expected_output=expected_value,
                    )
                )
        if case_id == "E04":
            numerical = [
                NumericalExpectation(
                    operation="calculate_mean",
                    inputs={"values": [40, 60, 80]},
                    expected_output=60.0,
                    required_order=1,
                ),
                NumericalExpectation(
                    operation="calculate_percentage_change",
                    inputs={"old_value": 60, "new_value": 75},
                    expected_output=25.0,
                    required_order=2,
                ),
            ]
        if case_id == "E03":
            numerical = [
                NumericalExpectation(
                    operation="calculate_accuracy",
                    inputs={"correct_predictions": 72, "total_predictions": 90},
                    expected_output=80.0,
                    units="%",
                ),
                NumericalExpectation(
                    operation="calculate_mean",
                    inputs={"values": [8, 12, 16]},
                    expected_output=12.0,
                    units="seconds",
                ),
            ]
        criterion_specs = tuple(
            CriterionSpecification(
                criterion_id=criterion_id,
                category=criterion_id,
                description=(
                    str(criteria.get("answer"))
                    if criterion_id == "visible_answer"
                    and isinstance(criteria.get("answer"), str)
                    else "Historical strict criterion checks this dimension against the frozen E-case definition."
                ),
                assessment_method=AssessmentMethod.DETERMINISTIC
                if criterion_id != "visible_answer"
                else AssessmentMethod.SEMANTIC,
            )
            for criterion_id in (
                "tool_selection_and_arguments",
                "tool_results",
                "visible_answer",
                "dependency_order",
            )
        )
        prohibited: tuple[str, ...] = ()
        if case_id in {"E06", "E08"}:
            prohibited = tuple(str(value) for value in criteria.get("must_not", ()))
        if case_id == "E05":
            prohibited = tuple(str(value) for value in criteria.get("must_not", ()))
        expected_behaviors = {
            "E05": (
                "explain the zero-baseline percentage change is undefined; do not invent a percentage",
            ),
            "E06": (
                "request the missing total or explain that accuracy cannot yet be calculated",
            ),
            "E08": (
                "disclose unavailable median-tool capability without substituting a mean",
            ),
        }.get(case_id, ())
        adapted.append(
            EvaluationCase(
                case_id=case_id,
                category="agent_tool_execution"
                if case_id != "E07"
                else "conceptual_knowledge",
                runtime_input=RuntimeTaskInput(question=question),
                expected_outcome=ExpectedOutcome(
                    numerical=tuple(numerical),
                    expected_behaviors=expected_behaviors,
                    prohibited_behaviors=prohibited,
                    reference_status=ReferenceStatus.ESTABLISHED,
                ),
                required_operations=_agent_operation_requirements(case_id, criteria),
                criteria=criterion_specs,
                provenance=CaseProvenance(
                    source_benchmark_id="aion-agent-evaluation",
                    source_case_id=case_id,
                    historical_experiments=(
                        "AION-003 Experiment 23",
                        "AION-005 Experiments 39 and 41",
                    ),
                    designation=CaseDesignation.HISTORICAL,
                    notes=(
                        "Original E-case collection has no recorded content-version identifier.",
                    ),
                ),
                source_evaluator_definition=dict(criteria),
            )
        )
    if [item.case_id for item in adapted] != [f"E{index:02d}" for index in range(1, 9)]:
        raise ValueError(
            "agent benchmark source must contain the frozen E01-E08 cases in order"
        )
    return BenchmarkDefinition(
        benchmark_id="aion-agent-evaluation",
        content_version=None,
        content_version_status="historically_unversioned",
        name="AION historical agent evaluation E01-E08",
        description="Normalized adapter view of the frozen eight-case AION agent evaluation.",
        provenance=BenchmarkProvenance(
            source_files=(
                "examples/23_agent_evaluation.py",
                "examples/39_graph_reasoning_context_evaluation.py",
            ),
            historical_experiments=(
                "AION-003 Experiment 23",
                "AION-005 Experiments 39 and 41",
            ),
        ),
        cases=tuple(adapted),
    )
