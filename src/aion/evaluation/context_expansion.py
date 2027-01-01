"""Rationale-span evaluation for canonical expanded context items."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from aion.evaluation.reference_spans import (
    CanonicalInterval,
    intersect_intervals,
    interval_for_span,
    merge_intervals,
    union_length,
)
from aion.evaluation.scifact_rationales import AlignedSciFactRationaleGroup
from aion.retrieval.context_expansion import ExpandedCanonicalContext
from aion.retrieval.context_selection import ContextSelectionResult


class ExpandedContextMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rationale_groups: int = Field(ge=0)
    rationale_group_recovery: float | None = None
    annotated_sentences: int = Field(ge=0)
    annotated_character_coverage: float | None = None
    complete_sentence_recovery: float | None = None
    single_span_sentence_recovery: float | None = None
    context_precision: float | None = None
    assembled_character_precision: float | None = None
    redundancy: float | None = None
    assembled_redundancy: float | None = None
    evidence_yield: float | None = None
    raw_context_characters: int = Field(ge=0)
    unique_canonical_characters: int = Field(ge=0)
    repeated_context_characters: int = Field(ge=0)
    assembled_canonical_characters: int = Field(ge=0)
    repeated_characters_retained_in_assembly: int = Field(ge=0)
    characters_removed_during_assembly: int = Field(ge=0)
    original_child_characters: int = Field(ge=0)
    expansion_ratio: float | None = None


def _covered(span: CanonicalInterval, retrieved: Sequence[CanonicalInterval]) -> bool:
    return any(
        item.provenance_key == span.provenance_key
        and item.start_offset <= span.start_offset
        and item.end_offset >= span.end_offset
        for item in retrieved
    )


def measure_expanded_context(
    contexts: Sequence[ExpandedCanonicalContext],
    groups: Sequence[AlignedSciFactRationaleGroup],
) -> ExpandedContextMetrics:
    """Measure span recovery and both serialized and unique canonical volume."""
    valid = [item for item in contexts if item.status == "succeeded" and item.span]
    items = [interval_for_span(item.span) for item in valid]
    merged = merge_intervals(items)
    gold_by_group = [
        [interval_for_span(span) for span in group.spans] for group in groups
    ]
    gold = [span for group in gold_by_group for span in group]
    gold_union = merge_intervals(gold)
    gold_chars = union_length(gold_union)
    recovered_chars = union_length(intersect_intervals(gold_union, merged))
    recovered_groups = sum(
        all(_covered(span, merged) for span in row) for row in gold_by_group
    )
    recovered_sentences = sum(_covered(span, merged) for span in gold)
    single_span_sentences = sum(
        any(
            item.provenance_key == span.provenance_key
            and item.start_offset <= span.start_offset
            and item.end_offset >= span.end_offset
            for item in items
        )
        for span in gold
    )
    raw_volume = sum(item.length for item in items)
    unique_volume = union_length(merged)
    child_volume = sum(
        item.child_end_offset - item.child_start_offset for item in valid
    )
    return ExpandedContextMetrics(
        rationale_groups=len(groups),
        rationale_group_recovery=recovered_groups / len(groups) if groups else None,
        annotated_sentences=len(gold),
        annotated_character_coverage=recovered_chars / gold_chars
        if gold_chars
        else None,
        complete_sentence_recovery=recovered_sentences / len(gold) if gold else None,
        single_span_sentence_recovery=single_span_sentences / len(gold)
        if gold
        else None,
        context_precision=recovered_chars / unique_volume
        if groups and unique_volume
        else None,
        redundancy=(raw_volume - unique_volume) / raw_volume if raw_volume else 0.0,
        evidence_yield=recovered_chars / raw_volume if groups and raw_volume else None,
        raw_context_characters=raw_volume,
        unique_canonical_characters=unique_volume,
        repeated_context_characters=raw_volume - unique_volume,
        assembled_canonical_characters=raw_volume,
        repeated_characters_retained_in_assembly=raw_volume - unique_volume,
        characters_removed_during_assembly=0,
        original_child_characters=child_volume,
        expansion_ratio=raw_volume / child_volume if child_volume else None,
    )


def strict_ranked_prefix(
    contexts: Sequence[ExpandedCanonicalContext], budget: int
) -> tuple[ExpandedCanonicalContext, ...]:
    """Take an indivisible ranked prefix; stop at first item over the budget."""
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("context character budget must be a nonnegative integer")
    selected: list[ExpandedCanonicalContext] = []
    used = 0
    for item in contexts:
        if item.status != "succeeded" or item.expanded_text is None:
            break
        size = len(item.expanded_text)
        if used + size > budget:
            break
        selected.append(item)
        used += size
    return tuple(selected)


def measure_selected_context(
    result: ContextSelectionResult,
    groups: Sequence[AlignedSciFactRationaleGroup],
) -> ExpandedContextMetrics:
    """Measure final assembled spans, without treating source-child scores as parent scores."""
    items = [interval_for_span(row.span) for row in result.assembled_spans]
    merged = merge_intervals(items)
    gold_by_group = [
        [interval_for_span(span) for span in group.spans] for group in groups
    ]
    gold = [span for group in gold_by_group for span in group]
    gold_union = merge_intervals(gold)
    gold_chars = union_length(gold_union)
    recovered_chars = union_length(intersect_intervals(gold_union, merged))
    recovered_groups = sum(
        all(_covered(span, merged) for span in row) for row in gold_by_group
    )
    recovered_sentences = sum(_covered(span, merged) for span in gold)
    single_span_sentences = sum(
        any(
            item.provenance_key == span.provenance_key
            and item.start_offset <= span.start_offset
            and item.end_offset >= span.end_offset
            for item in items
        )
        for span in gold
    )
    raw_volume = result.raw_candidate_characters
    unique_volume = union_length(merged)
    assembled_volume = result.canonical_content_characters
    if assembled_volume != sum(len(row.text) for row in result.assembled_spans):
        raise ValueError("assembled canonical character count is inconsistent")
    if assembled_volume < unique_volume or raw_volume < unique_volume:
        raise ValueError("context volume is smaller than its canonical interval union")
    child_volume = sum(
        item.child_end_offset - item.child_start_offset
        for item in result.selected_candidates
    )
    return ExpandedContextMetrics(
        rationale_groups=len(groups),
        rationale_group_recovery=recovered_groups / len(groups) if groups else None,
        annotated_sentences=len(gold),
        annotated_character_coverage=recovered_chars / gold_chars
        if gold_chars
        else None,
        complete_sentence_recovery=recovered_sentences / len(gold) if gold else None,
        single_span_sentence_recovery=single_span_sentences / len(gold)
        if gold
        else None,
        context_precision=recovered_chars / unique_volume
        if groups and unique_volume
        else None,
        assembled_character_precision=recovered_chars / assembled_volume
        if groups and assembled_volume
        else None,
        redundancy=(raw_volume - unique_volume) / raw_volume if raw_volume else 0.0,
        assembled_redundancy=(assembled_volume - unique_volume) / assembled_volume
        if assembled_volume
        else 0.0,
        evidence_yield=recovered_chars / raw_volume if groups and raw_volume else None,
        raw_context_characters=raw_volume,
        unique_canonical_characters=unique_volume,
        repeated_context_characters=max(0, raw_volume - unique_volume),
        assembled_canonical_characters=assembled_volume,
        repeated_characters_retained_in_assembly=assembled_volume - unique_volume,
        characters_removed_during_assembly=raw_volume - assembled_volume,
        original_child_characters=child_volume,
        expansion_ratio=raw_volume / child_volume if child_volume else None,
    )
