"""Human-reviewable evaluation records for authored query-understanding cases."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from aion.query_understanding import (
    ExpansionResult,
    ObservedProperty,
    TransformationResult,
)

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ExpectedObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str
    text: NonEmpty


class QueryUnderstandingFixtureCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: NonEmpty
    query: NonEmpty
    expected_observations: tuple[ExpectedObservation, ...] = ()
    required_semantic_properties: tuple[NonEmpty, ...] = ()
    acceptable_alternatives: tuple[NonEmpty, ...] = ()
    incorrect_interpretations: tuple[NonEmpty, ...] = ()
    must_not_invent: tuple[NonEmpty, ...] = ()


class ObservationFixtureCaseScore(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: NonEmpty
    expected_count: int = Field(ge=0)
    observed_count: int = Field(ge=0)
    exact_true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)
    source_spans_valid: bool


class ObservationFixtureAggregate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_count: int = Field(ge=0)
    exact_precision: float | None = Field(default=None, ge=0, le=1)
    exact_recall: float | None = Field(default=None, ge=0, le=1)
    exact_f1: float | None = Field(default=None, ge=0, le=1)
    exact_true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)


class SemanticReviewRecord(BaseModel):
    """Per-output human rubric record; deliberately not a model-accuracy score."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: NonEmpty
    reviewer_reference: NonEmpty
    intent_preservation: Literal[
        "preserved", "partially_preserved", "lost", "not_assessed"
    ]
    explicit_constraint_preservation: Literal[
        "preserved", "partially_preserved", "lost", "not_applicable", "not_assessed"
    ]
    unsupported_inference: Literal["none_observed", "present", "not_assessed"]
    ambiguity_recognition: Literal[
        "adequate", "partial", "missed", "not_applicable", "not_assessed"
    ]
    evidence_requirement_coverage: Literal[
        "covered", "partially_covered", "missed", "not_assessed"
    ]
    retrieval_usefulness: Literal["useful", "no_benefit", "harmful", "not_assessed"] = (
        "not_assessed"
    )
    query_drift: Literal["none_observed", "possible", "material", "not_assessed"] = (
        "not_assessed"
    )
    unnecessary_transformation: Literal["yes", "no", "not_assessed"] = "not_assessed"
    notes: str = ""


class TransformationRunSummary(BaseModel):
    """Descriptive counters; not a semantic-equivalence accuracy score."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    result_count: int = Field(ge=0)
    transformed_or_expanded: int = Field(ge=0)
    unchanged_or_no_change: int = Field(ge=0)
    rejected_or_failed: int = Field(ge=0)
    accepted_variants: int = Field(ge=0)
    excluded_variants: int = Field(ge=0)
    duplicate_exclusions: int = Field(ge=0)
    detectable_constraint_flags: int = Field(ge=0)
    unsupported_constraint_additions: int = Field(ge=0)
    input_characters: int = Field(ge=0)
    accepted_output_characters: int = Field(ge=0)
    generation_seconds_total: float | None = Field(default=None, ge=0)
    generation_calls: int = Field(ge=0)


def summarize_transformation_runs(
    results: Sequence[TransformationResult | ExpansionResult],
) -> TransformationRunSummary:
    """Aggregate operational/lexical outcomes without scoring semantic fidelity."""
    transformed = 0
    unchanged = 0
    failed = 0
    accepted = 0
    excluded = 0
    duplicate_exclusions = 0
    flags = 0
    additions = 0
    input_characters = 0
    output_characters = 0
    generation_seconds = 0.0
    has_generation_timing = False
    generation_calls = 0
    for result in results:
        input_characters += len(result.original_query.text)
        if isinstance(result, TransformationResult):
            is_transformed = result.status == "transformed"
            variants = (result.variant,) if result.variant is not None else ()
            assessments = result.constraint_assessments
            is_unchanged = result.status in {"unchanged", "not_needed"}
            is_failed = result.status in {"rejected", "failed"}
            exclusions = result.exclusions
            observations = result.observations
        else:
            is_transformed = result.status in {"succeeded", "partial"}
            variants = result.variants
            assessments = result.constraint_assessments
            is_unchanged = result.status == "no_change"
            is_failed = result.status in {"rejected", "failed"}
            exclusions = result.exclusions
            observations = result.observations
        transformed += int(is_transformed)
        unchanged += int(is_unchanged)
        failed += int(is_failed)
        accepted += len(variants)
        excluded += len(exclusions)
        duplicate_exclusions += sum(
            item.reason
            in {"same_as_original", "exact_duplicate", "normalized_duplicate"}
            for item in exclusions
        )
        flags += sum(
            item.outcome
            in {
                "potentially_changed",
                "missing_from_transformed",
                "added_to_transformed",
            }
            for item in assessments
        )
        additions += sum(
            item.direction == "transformed_addition"
            and item.outcome == "added_to_transformed"
            for item in assessments
        )
        output_characters += sum(len(item.query_text) for item in variants)
        if observations.generation_seconds is not None:
            generation_seconds += observations.generation_seconds
            has_generation_timing = True
        generation_calls += observations.transformation_invocation_count
    return TransformationRunSummary(
        result_count=len(results),
        transformed_or_expanded=transformed,
        unchanged_or_no_change=unchanged,
        rejected_or_failed=failed,
        accepted_variants=accepted,
        excluded_variants=excluded,
        duplicate_exclusions=duplicate_exclusions,
        detectable_constraint_flags=flags,
        unsupported_constraint_additions=additions,
        input_characters=input_characters,
        accepted_output_characters=output_characters,
        generation_seconds_total=generation_seconds if has_generation_timing else None,
        generation_calls=generation_calls,
    )


def score_observation_fixture_case(
    case: QueryUnderstandingFixtureCase,
    observations: Sequence[ObservedProperty],
    query_text: str,
) -> ObservationFixtureCaseScore:
    expected = {(item.kind, item.text) for item in case.expected_observations}
    actual = {(item.kind, item.text) for item in observations}
    valid_spans = all(
        item.end <= len(query_text) and query_text[item.start : item.end] == item.text
        for item in observations
    )
    true_positives = len(expected & actual)
    return ObservationFixtureCaseScore(
        case_id=case.case_id,
        expected_count=len(expected),
        observed_count=len(actual),
        exact_true_positives=true_positives,
        false_positives=len(actual - expected),
        false_negatives=len(expected - actual),
        source_spans_valid=valid_spans,
    )


def aggregate_observation_fixture(
    scores: Sequence[ObservationFixtureCaseScore],
) -> ObservationFixtureAggregate:
    tp = sum(score.exact_true_positives for score in scores)
    fp = sum(score.false_positives for score in scores)
    fn = sum(score.false_negatives for score in scores)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0
        else None
    )
    return ObservationFixtureAggregate(
        case_count=len(scores),
        exact_precision=precision,
        exact_recall=recall,
        exact_f1=f1,
        exact_true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
    )
