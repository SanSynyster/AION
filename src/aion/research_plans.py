"""Validated, non-executing contracts for executable research plans.

Plans describe capabilities and dependencies. This module deliberately does
not schedule or execute any research action.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictInt,
    StringConstraints,
    field_validator,
    model_validator,
)

from aion.schemas import ResearchPlan

NonEmpty = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
]
StepId = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
]

Action = Literal[
    "search_general_information",
    "search_scholarly_literature",
    "inspect_source",
    "retrieve_document",
    "list_source_sections",
    "read_source_sections",
    "calculate_mean",
    "calculate_percentage_change",
    "calculate_accuracy",
    "generate_structured_claims",
]
OutputType = Literal[
    "candidate_sources",
    "inspected_source",
    "extracted_document",
    "section_inventory",
    "returned_passages",
    "registered_evidence_ids",
    "numerical_result",
    "claim_generation_result",
]


class OutputReference(BaseModel):
    """Explicit reference to an earlier step output, with visible selection."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    step_id: StepId
    output_type: OutputType
    selection: Literal["explicit_id", "first_result", "unresolved", "all"]
    selected_id: NonEmpty | None = None

    @model_validator(mode="after")
    def selection_is_explicit(self):
        if (self.selection == "explicit_id") != (self.selected_id is not None):
            raise ValueError("explicit_id selection requires selected_id only")
        if self.selection == "all" and self.output_type != "registered_evidence_ids":
            raise ValueError(
                "all selection is supported only for registered evidence IDs"
            )
        return self


type SourceValue = NonEmpty | OutputReference
type SectionValue = tuple[NonEmpty, ...] | OutputReference
type EvidenceValue = tuple[NonEmpty | OutputReference, ...] | OutputReference
type NumericValue = FiniteFloat | OutputReference


class SearchInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    query: NonEmpty
    limit: StrictInt = Field(default=3, ge=1, le=5)


class SourceInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    source_id: SourceValue


class ListSectionInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    source_id: SourceValue
    limit: StrictInt = Field(default=20, ge=1, le=100)
    offset: StrictInt = Field(default=0, ge=0)


class ReadSectionInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    source_id: SourceValue
    section_ids: SectionValue
    max_characters: StrictInt = Field(default=6000, ge=100, le=6000)

    @field_validator("section_ids")
    @classmethod
    def section_list_is_nonempty(cls, value):
        if isinstance(value, tuple) and not value:
            raise ValueError("section_ids must contain at least one identifier")
        if isinstance(value, tuple) and len(value) > 3:
            raise ValueError("at most three section identifiers may be requested")
        return value


class MeanInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    values: tuple[NumericValue, ...] = Field(min_length=1, max_length=100)


class PercentageChangeInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    old_value: NumericValue
    new_value: NumericValue


class AccuracyInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    correct_predictions: StrictInt = Field(ge=0)
    total_predictions: StrictInt = Field(gt=0)

    @model_validator(mode="after")
    def correct_not_above_total(self):
        if self.correct_predictions > self.total_predictions:
            raise ValueError("correct_predictions cannot exceed total_predictions")
        return self


class ClaimInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    research_question: NonEmpty
    evidence_ids: EvidenceValue

    @field_validator("evidence_ids")
    @classmethod
    def evidence_list_is_nonempty(cls, value):
        if isinstance(value, tuple) and not value:
            raise ValueError("evidence_ids must contain at least one identifier")
        return value


type ActionInputs = (
    SearchInputs
    | SourceInputs
    | ListSectionInputs
    | ReadSectionInputs
    | MeanInputs
    | PercentageChangeInputs
    | AccuracyInputs
    | ClaimInputs
)

_INPUT_CLASS: dict[str, type[BaseModel]] = {
    "search_general_information": SearchInputs,
    "search_scholarly_literature": SearchInputs,
    "inspect_source": SourceInputs,
    "retrieve_document": SourceInputs,
    "list_source_sections": ListSectionInputs,
    "read_source_sections": ReadSectionInputs,
    "calculate_mean": MeanInputs,
    "calculate_percentage_change": PercentageChangeInputs,
    "calculate_accuracy": AccuracyInputs,
    "generate_structured_claims": ClaimInputs,
}
_PRIMARY_OUTPUT: dict[str, str] = {
    "search_general_information": "candidate_sources",
    "search_scholarly_literature": "candidate_sources",
    "inspect_source": "inspected_source",
    "retrieve_document": "extracted_document",
    "list_source_sections": "section_inventory",
    "read_source_sections": "returned_passages",
    "calculate_mean": "numerical_result",
    "calculate_percentage_change": "numerical_result",
    "calculate_accuracy": "numerical_result",
    "generate_structured_claims": "claim_generation_result",
}
_AUXILIARY_OUTPUTS: dict[str, set[str]] = {
    "read_source_sections": {"registered_evidence_ids"},
}
_INPUT_REFERENCES: dict[tuple[str, str], set[str]] = {
    ("inspect_source", "source_id"): {"candidate_sources"},
    ("retrieve_document", "source_id"): {"inspected_source"},
    ("list_source_sections", "source_id"): {
        "inspected_source",
        "extracted_document",
    },
    ("read_source_sections", "source_id"): {
        "inspected_source",
        "extracted_document",
    },
    ("read_source_sections", "section_ids"): {"section_inventory"},
    ("generate_structured_claims", "evidence_ids"): {"registered_evidence_ids"},
    ("calculate_mean", "values"): {"numerical_result"},
    ("calculate_percentage_change", "old_value"): {"numerical_result"},
    ("calculate_percentage_change", "new_value"): {"numerical_result"},
}


class ExecutableStep(BaseModel):
    """One typed research action; outputs are contracts, not truth claims."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    step_id: StepId
    action: Action
    description: NonEmpty
    inputs: ActionInputs
    dependencies: tuple[StepId, ...] = ()
    expected_output_type: OutputType
    required: bool = True

    @field_validator("dependencies")
    @classmethod
    def dependencies_unique(cls, value):
        if len(set(value)) != len(value):
            raise ValueError("step dependencies must be unique")
        return value

    @model_validator(mode="after")
    def action_input_and_output_match(self):
        expected_input = _INPUT_CLASS[self.action]
        if not isinstance(self.inputs, expected_input):
            raise ValueError(  # noqa: TRY004 - model validation should produce a Pydantic ValidationError
                f"{self.action} requires {expected_input.__name__} inputs"
            )
        if self.expected_output_type != _PRIMARY_OUTPUT[self.action]:
            raise ValueError(
                f"{self.action} expects output type {_PRIMARY_OUTPUT[self.action]}"
            )
        return self


class ExecutableResearchPlan(BaseModel):
    """Reusable plan definition; run state and mutable workspaces live elsewhere."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    plan_id: NonEmpty
    objective: NonEmpty
    research_question_id: NonEmpty | None = None
    steps: tuple[ExecutableStep, ...] = Field(min_length=1, max_length=12)
    limitations: tuple[NonEmpty, ...] = Field(default_factory=tuple, max_length=12)
    high_level_plan: ResearchPlan | None = None

    @model_validator(mode="after")
    def dependencies_and_references_are_valid(self):
        by_id: dict[str, ExecutableStep] = {}
        for step in self.steps:
            if step.step_id in by_id:
                raise ValueError(f"duplicate step identifier: {step.step_id}")
            by_id[step.step_id] = step
        for step in self.steps:
            for dependency in step.dependencies:
                if dependency == step.step_id:
                    raise ValueError(f"step {step.step_id} depends on itself")
                if dependency not in by_id:
                    raise ValueError(
                        f"step {step.step_id} has unknown dependency {dependency}"
                    )
            for field_name, value in _reference_inputs(step):
                if not isinstance(value, OutputReference):
                    continue
                if value.step_id not in by_id:
                    raise ValueError(
                        f"step {step.step_id} references unknown step {value.step_id}"
                    )
                if value.step_id not in step.dependencies:
                    raise ValueError(
                        f"referenced step {value.step_id} must be declared as a dependency"
                    )
                producer = by_id[value.step_id]
                possible_outputs = {
                    _PRIMARY_OUTPUT[producer.action],
                    *_AUXILIARY_OUTPUTS.get(producer.action, set()),
                }
                if value.output_type not in possible_outputs:
                    raise ValueError(
                        f"step {value.step_id} cannot provide {value.output_type}"
                    )
                allowed = _INPUT_REFERENCES.get((step.action, field_name), set())
                if value.output_type not in allowed:
                    raise ValueError(
                        f"{value.output_type} is incompatible with {step.action}.{field_name}"
                    )
        self.execution_order()
        return self

    def execution_order(self) -> tuple[str, ...]:
        """Stable topological ordering; ties follow original plan order."""
        position = {step.step_id: i for i, step in enumerate(self.steps)}
        remaining = {step.step_id: set(step.dependencies) for step in self.steps}
        order: list[str] = []
        while remaining:
            ready = sorted(
                (step_id for step_id, deps in remaining.items() if not deps),
                key=position.__getitem__,
            )
            if not ready:
                cycle_ids = ", ".join(remaining)
                raise ValueError(f"circular step dependencies detected: {cycle_ids}")
            for step_id in ready:
                order.append(step_id)
                remaining.pop(step_id)
                for deps in remaining.values():
                    deps.discard(step_id)
        return tuple(order)

    def root_steps(self) -> tuple[str, ...]:
        return tuple(step.step_id for step in self.steps if not step.dependencies)

    def dependencies_of(self, step_id: str) -> tuple[str, ...]:
        step = next((step for step in self.steps if step.step_id == step_id), None)
        if step is None:
            raise KeyError(step_id)
        return step.dependencies

    def ready_steps(self, completed_step_ids: set[str]) -> tuple[str, ...]:
        """Return uncompleted steps whose declared dependencies are complete."""
        known = {step.step_id for step in self.steps}
        unknown = completed_step_ids - known
        if unknown:
            raise ValueError(f"unknown completed step identifiers: {sorted(unknown)}")
        return tuple(
            step_id
            for step_id in self.execution_order()
            if step_id not in completed_step_ids
            and set(self.dependencies_of(step_id)) <= completed_step_ids
        )


def _reference_inputs(step: ExecutableStep):
    inputs = step.inputs
    if isinstance(inputs, (SourceInputs, ListSectionInputs)):
        yield "source_id", inputs.source_id
    elif isinstance(inputs, ReadSectionInputs):
        yield "source_id", inputs.source_id
        if isinstance(inputs.section_ids, OutputReference):
            yield "section_ids", inputs.section_ids
    elif isinstance(inputs, ClaimInputs):
        for value in (
            inputs.evidence_ids
            if isinstance(inputs.evidence_ids, tuple)
            else (inputs.evidence_ids,)
        ):
            if isinstance(value, OutputReference):
                yield "evidence_ids", value
    elif isinstance(inputs, MeanInputs):
        for value in inputs.values:
            if isinstance(value, OutputReference):
                yield "values", value
    elif isinstance(inputs, PercentageChangeInputs):
        if isinstance(inputs.old_value, OutputReference):
            yield "old_value", inputs.old_value
        if isinstance(inputs.new_value, OutputReference):
            yield "new_value", inputs.new_value


class StepResourceMeasurements(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    model_invocations: StrictInt | None = Field(default=None, ge=0)
    tool_requests: StrictInt | None = Field(default=None, ge=0)
    http_requests: StrictInt | None = Field(default=None, ge=0)
    input_tokens: StrictInt | None = Field(default=None, ge=0)
    output_tokens: StrictInt | None = Field(default=None, ge=0)
    elapsed_ms: FiniteFloat | None = Field(default=None, ge=0)


class StepExecutionResult(BaseModel):
    """Future executor result; technical status is distinct from output quality."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    step_id: StepId
    action: Action
    status: Literal["pending", "running", "completed", "failed", "blocked", "skipped"]
    output_type: OutputType | None = None
    output_references: tuple[NonEmpty, ...] = Field(
        default_factory=tuple, max_length=100
    )
    output_count: StrictInt | None = Field(default=None, ge=0)
    limitations: tuple[NonEmpty, ...] = Field(default_factory=tuple, max_length=20)
    failure_category: NonEmpty | None = None
    resources: StepResourceMeasurements = Field(
        default_factory=StepResourceMeasurements
    )
    run_id: NonEmpty | None = None

    @model_validator(mode="after")
    def result_status_is_consistent(self):
        if self.status == "failed" and not self.failure_category:
            raise ValueError("failed step result requires failure_category")
        if self.status != "failed" and self.failure_category is not None:
            raise ValueError("failure_category is only valid for failed status")
        if self.status == "completed" and self.output_type is None:
            raise ValueError("completed result requires an output_type")
        if self.status != "completed" and self.output_type is not None:
            raise ValueError("output_type is only set for completed results")
        return self


class HighLevelPlanCapability(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    step_index: StrictInt = Field(ge=0)
    action: str
    assessment: Literal["supported_category", "requires_decomposition", "unsupported"]
    limitation: NonEmpty


class HighLevelPlanAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    capabilities: tuple[HighLevelPlanCapability, ...]


def assess_high_level_plan(plan: ResearchPlan) -> HighLevelPlanAssessment:
    """Coarsely map existing planner labels without pretending to compile them."""
    assessment = {
        "retrieve": (
            "requires_decomposition",
            "Retrieval must be split into a specific provider action and inputs.",
        ),
        "calculate": (
            "supported_category",
            "A specific supported numerical operation and its inputs must be identified.",
        ),
        "analyse": (
            "requires_decomposition",
            "Analysis may require source reading, claim generation, or unsupported reasoning.",
        ),
        "verify": (
            "unsupported",
            "Semantic or scientific verification is not an executable capability.",
        ),
        "synthesise": (
            "unsupported",
            "Final evidence-backed synthesis is not implemented in this milestone.",
        ),
    }
    return HighLevelPlanAssessment(
        capabilities=tuple(
            HighLevelPlanCapability(
                step_index=index,
                action=step.action,
                assessment=assessment[step.action][0],
                limitation=assessment[step.action][1],
            )
            for index, step in enumerate(plan.steps)
        )
    )


def supported_action_contracts() -> dict[str, dict[str, object]]:
    """Return the implemented action names and their typed input/output schemas."""
    return {
        action: {
            "inputs": _INPUT_CLASS[action].model_json_schema(),
            "primary_output": _PRIMARY_OUTPUT[action],
            "additional_outputs": sorted(_AUXILIARY_OUTPUTS.get(action, set())),
        }
        for action in _INPUT_CLASS
    }


def action_input_model(action: Action) -> type[BaseModel]:
    """Return the canonical input model for one supported action."""
    return _INPUT_CLASS[action]


def action_primary_output(action: Action) -> OutputType:
    """Return the canonical primary output category for one supported action."""
    return _PRIMARY_OUTPUT[action]  # type: ignore[return-value]
