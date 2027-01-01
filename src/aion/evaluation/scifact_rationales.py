"""Exact alignment and recovery metrics for source SciFact rationale groups."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from aion.evaluation.reference_spans import (
    CanonicalInterval,
    CanonicalReferenceSpan,
    intersect_intervals,
    interval_for_chunk,
    interval_for_span,
    merge_intervals,
    union_length,
)
from aion.evaluation.scifact import SciFactDocument, SciFactRationaleGroup
from aion.retrieval.corpus import DocumentRevision
from aion.retrieval.results import RankedRetrievalHit


class AlignedSciFactRationaleGroup(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    group_id: str
    query_id: str
    source_document_id: str
    label: str
    sentence_indices: tuple[int, ...]
    spans: tuple[CanonicalReferenceSpan, ...]


class SciFactRationaleRecovery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    annotated_character_coverage: float | None
    annotated_sentences: int = Field(ge=0)
    recovered_sentences: int = Field(ge=0)
    complete_sentence_recall: float | None
    single_chunk_sentence_recall: float | None
    rationale_groups: int = Field(ge=0)
    completely_recovered_groups: int = Field(ge=0)
    any_complete_group: bool | None
    single_chunk_complete_groups: int = Field(ge=0)
    retrieved_character_volume: int = Field(ge=0)
    unique_retrieved_character_volume: int = Field(ge=0)
    repeated_character_volume: int = Field(ge=0)
    unique_context_precision: float | None
    context_redundancy_ratio: float | None
    evidence_yield: float | None


def align_rationale_group(
    group: SciFactRationaleGroup,
    document: SciFactDocument,
    revision: DocumentRevision,
) -> AlignedSciFactRationaleGroup:
    """Map ordered source sentence indexes to exact whole-document offsets.

    Offsets are derived from the source's ordered abstract array and canonical
    separator policy. No text search is used, so repeated sentences remain
    positionally distinct.
    """
    if group.document_id != document.document_id:
        raise ValueError("rationale group and source document IDs differ")
    section = next(
        (item for item in revision.sections if item.section_id == "whole_document"),
        None,
    )
    if section is None or section.text != document.canonical_text:
        raise ValueError("canonical SciFact text does not match ordered source text")
    if revision.source.provider_source_id != document.document_id:
        raise ValueError("canonical revision has a different SciFact source ID")
    cursor = len(document.title) + 2 if document.title else 0
    offsets = []
    for index, sentence in enumerate(document.abstract):
        if section.text[cursor : cursor + len(sentence)] != sentence:
            raise ValueError("source sentence does not match canonical ordered text")
        offsets.append((cursor, cursor + len(sentence)))
        cursor += len(sentence)
        if index + 1 < len(document.abstract):
            if section.text[cursor : cursor + 1] != "\n":
                raise ValueError("canonical abstract separator mismatch")
            cursor += 1
    if any(index >= len(offsets) for index in group.sentence_indices):
        raise ValueError("rationale sentence index is outside the source abstract")
    spans = tuple(
        CanonicalReferenceSpan.from_revision(
            revision, "whole_document", *offsets[index]
        )
        for index in group.sentence_indices
    )
    return AlignedSciFactRationaleGroup(
        group_id=f"scifact-rationale:{group.query_id}:{group.document_id}:{group.group_index}",
        query_id=group.query_id,
        source_document_id=group.document_id,
        label=group.label,
        sentence_indices=group.sentence_indices,
        spans=spans,
    )


def _covered(span: CanonicalInterval, union: Sequence[CanonicalInterval]) -> bool:
    return any(
        item.provenance_key == span.provenance_key
        and item.start_offset <= span.start_offset
        and item.end_offset >= span.end_offset
        for item in union
    )


def evaluate_rationale_recovery(
    ranked_hits: Sequence[RankedRetrievalHit],
    groups: Sequence[AlignedSciFactRationaleGroup],
) -> SciFactRationaleRecovery:
    gold = [interval_for_span(span) for group in groups for span in group.spans]
    retrieved = [interval_for_chunk(hit.chunk) for hit in ranked_hits]
    gold_union = merge_intervals(gold)
    retrieved_union = merge_intervals(retrieved)
    characters = union_length(gold_union)
    relevant = union_length(intersect_intervals(gold_union, retrieved_union))
    retrieved_volume = sum(interval.length for interval in retrieved)
    unique_retrieved = union_length(retrieved_union)
    sentence_total = len(gold)
    recovered = sum(_covered(span, retrieved_union) for span in gold)
    single_chunk = sum(
        any(
            hit.chunk.document_id == span.document_id
            and hit.chunk.revision_id == span.revision_id
            and hit.chunk.section_id == span.section_id
            and hit.chunk.start_offset <= span.start_offset
            and hit.chunk.end_offset >= span.end_offset
            for hit in ranked_hits
        )
        for span in gold
    )
    recovered_groups = [
        all(_covered(interval_for_span(span), retrieved_union) for span in group.spans)
        for group in groups
    ]
    single_chunk_groups = sum(
        any(
            all(
                hit.chunk.document_id == span.document_id
                and hit.chunk.revision_id == span.revision_id
                and hit.chunk.section_id == span.section_id
                and hit.chunk.start_offset <= span.start_offset
                and hit.chunk.end_offset >= span.end_offset
                for span in group.spans
            )
            for hit in ranked_hits
        )
        for group in groups
    )
    return SciFactRationaleRecovery(
        annotated_character_coverage=relevant / characters if characters else None,
        annotated_sentences=sentence_total,
        recovered_sentences=recovered,
        complete_sentence_recall=recovered / sentence_total if sentence_total else None,
        single_chunk_sentence_recall=single_chunk / sentence_total
        if sentence_total
        else None,
        rationale_groups=len(groups),
        completely_recovered_groups=sum(recovered_groups),
        any_complete_group=any(recovered_groups) if groups else None,
        single_chunk_complete_groups=single_chunk_groups,
        retrieved_character_volume=retrieved_volume,
        unique_retrieved_character_volume=unique_retrieved,
        repeated_character_volume=retrieved_volume - unique_retrieved,
        unique_context_precision=(relevant / unique_retrieved)
        if groups and unique_retrieved
        else None,
        context_redundancy_ratio=(retrieved_volume - unique_retrieved)
        / retrieved_volume
        if retrieved_volume
        else None,
        evidence_yield=(relevant / retrieved_volume)
        if groups and retrieved_volume
        else None,
    )
