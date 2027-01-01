"""Small AION-016G runtime/evaluator boundary and replay metrics.

This module contains no retrieval strategy, model assessment, dataset loader, or
benchmark runner. Runtime claim records intentionally cannot carry evaluator
labels. Evaluator annotations are accepted only by the offline scorer or the
explicitly oracle-assisted diagnostic adapter.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AdaptiveRuntimeQuery(BaseModel):
    """Non-gold claim text passed to a retrieval arm."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query_id: str = Field(min_length=1)
    query_text: str = Field(min_length=1)
    conversational_context: str | None = None
    partition: Literal["dev"] = "dev"
    requirement_source: Literal[
        "single inferred retrieval need deterministically wrapped from original claim text; no annotations"
    ]


class RationaleSentenceAnnotation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sentence_index: int = Field(ge=0)
    start_offset: int = Field(ge=0)
    end_offset: int = Field(gt=0)

    @model_validator(mode="after")
    def nonempty(self):
        if self.end_offset <= self.start_offset:
            raise ValueError("rationale sentence must be a nonempty canonical interval")
        return self


class RationaleGroupAnnotation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    group_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    label: Literal["SUPPORT", "CONTRADICT"]
    sentences: tuple[RationaleSentenceAnnotation, ...] = Field(min_length=1)


class AdaptiveEvaluationJudgment(BaseModel):
    """Evaluator-only citation and rationale labels, never runtime request data."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query_id: str = Field(min_length=1)
    citation_document_ids: tuple[str, ...]
    rationale_groups: tuple[RationaleGroupAnnotation, ...]
    rationale_status: Literal["available", "unavailable"]

    @model_validator(mode="after")
    def annotation_consistency(self):
        if len(self.citation_document_ids) != len(set(self.citation_document_ids)):
            raise ValueError("citation document IDs must be unique")
        if (self.rationale_status == "available") != bool(self.rationale_groups):
            raise ValueError("rationale availability must match group presence")
        return self


def rationale_recovery(
    judgment: AdaptiveEvaluationJudgment,
    retrieved_spans: dict[str, tuple[tuple[int, int], ...]],
) -> dict[str, int | float | None]:
    """Measure exact interval recovery by current canonical source document.

    A group is complete only when all its source sentence intervals are covered
    by retrieved canonical spans. This is annotated-evidence recovery, not
    semantic sufficiency or claim verification.
    """
    if judgment.rationale_status == "unavailable":
        return {
            "rationale_groups": 0,
            "complete_rationale_groups": 0,
            "annotated_sentences": 0,
            "recovered_sentences": 0,
            "rationale_group_recall": None,
            "rationale_sentence_recall": None,
            "annotated_character_coverage": None,
        }
    group_complete = []
    total_sentences = 0
    recovered_sentences = 0
    total_characters = 0
    covered_characters = 0
    for group in judgment.rationale_groups:
        group_flags = []
        for sentence in group.sentences:
            total_sentences += 1
            length = sentence.end_offset - sentence.start_offset
            total_characters += length
            covered = any(
                start <= sentence.start_offset and end >= sentence.end_offset
                for start, end in retrieved_spans.get(group.document_id, ())
            )
            group_flags.append(covered)
            recovered_sentences += int(covered)
            covered_characters += length * int(covered)
        group_complete.append(all(group_flags))
    return {
        "rationale_groups": len(group_complete),
        "complete_rationale_groups": sum(group_complete),
        "annotated_sentences": total_sentences,
        "recovered_sentences": recovered_sentences,
        "rationale_group_recall": sum(group_complete) / len(group_complete),
        "rationale_sentence_recall": recovered_sentences / total_sentences,
        "annotated_character_coverage": covered_characters / total_characters,
    }


def citation_recall(
    citation_document_ids: tuple[str, ...],
    ranked_document_ids: tuple[str, ...],
    cutoff: int,
) -> float:
    """Binary cited-document recall with the existing SciFact qrel policy."""
    if cutoff < 1:
        raise ValueError("cutoff must be positive")
    if not citation_document_ids:
        raise ValueError("citation recall is undefined without citation judgments")
    found = set(ranked_document_ids[:cutoff])
    return len(found.intersection(citation_document_ids)) / len(citation_document_ids)


def captured_ranking_is_assessable(
    execution_status: str, *, ranking_payload_present: bool
) -> bool:
    """An actual empty ranking differs from a missing result payload."""
    return execution_status == "succeeded" and ranking_payload_present


def retrieved_rationale_spans(
    judgment: AdaptiveEvaluationJudgment,
    ranked_document_ids: tuple[str, ...],
) -> dict[str, tuple[tuple[int, int], ...]]:
    """Offline candidate-text scope for a whole-document retrieval ranking."""
    retrieved = set(ranked_document_ids)
    by_document: dict[str, list[tuple[int, int]]] = {}
    for group in judgment.rationale_groups:
        if group.document_id in retrieved:
            by_document.setdefault(group.document_id, []).extend(
                (sentence.start_offset, sentence.end_offset)
                for sentence in group.sentences
            )
    return {document: tuple(spans) for document, spans in by_document.items()}
