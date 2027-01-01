"""Configuration-independent canonical-span retrieval evaluation.

All production interval calculations operate on sorted half-open ranges; they
never enumerate characters. Judgments remain evaluator-only benchmark data and
are consumed after the existing runner has captured typed retrieval results.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from aion.evaluation.contracts import BenchmarkDefinition, EvaluationCase
from aion.evaluation.runner import CapturedExecutionStatus, ExecutionCapture
from aion.retrieval.corpus import (
    CanonicalDocument,
    CorpusChunk,
    DocumentRevision,
    Identity,
    SourceMetadataSnapshot,
)
from aion.retrieval.results import RetrievalResult

Fingerprint = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
MetricStatus = Literal["defined", "undefined", "unavailable", "incomplete"]


def _source_identity(source) -> str:
    """Stable unambiguous serialization of AION's provider-scoped tuple."""
    return json.dumps(
        source.provider_scoped_identity, ensure_ascii=False, separators=(",", ":")
    )


class CanonicalReferenceSpan(BaseModel):
    """One exact binary evidence annotation independent of chunking/index IDs."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    document_id: Identity
    revision_id: Identity
    source_id: NonEmpty
    section_id: NonEmpty
    start_offset: int = Field(ge=0)
    end_offset: int = Field(gt=0)
    text_sha256: Fingerprint

    @model_validator(mode="after")
    def nonempty_interval(self):
        if self.end_offset <= self.start_offset:
            raise ValueError("reference span must be a nonempty half-open interval")
        return self

    @property
    def span_id(self) -> str:
        payload = {
            "contract": "aion-canonical-reference-span-v1",
            "document_id": self.document_id,
            "revision_id": self.revision_id,
            "source_id": self.source_id,
            "section_id": self.section_id,
            "start_offset": self.start_offset,
            "end_offset": self.end_offset,
            "text_sha256": self.text_sha256,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return "span:" + hashlib.sha256(encoded.encode()).hexdigest()

    @classmethod
    def from_revision(
        cls,
        revision: DocumentRevision,
        section_id: str,
        start_offset: int,
        end_offset: int,
    ) -> CanonicalReferenceSpan:
        section = next(
            (row for row in revision.sections if row.section_id == section_id), None
        )
        if section is None or start_offset < 0 or end_offset <= start_offset:
            raise ValueError(
                "reference range does not identify a canonical section span"
            )
        text = section.text[start_offset:end_offset]
        if len(text) != end_offset - start_offset:
            raise ValueError("reference range extends beyond canonical section text")
        return cls(
            document_id=revision.document_id,
            revision_id=revision.revision_id,
            source_id=_source_identity(revision.source),
            section_id=section_id,
            start_offset=start_offset,
            end_offset=end_offset,
            text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        )


class ReferenceSpanJudgment(BaseModel):
    """Evaluator-only exhaustive/incomplete/unavailable binary span labels."""

    # EvaluationCase stores evaluator definitions as JSON values, where tuples
    # round-trip as arrays. Accept that standard JSON representation.
    model_config = ConfigDict(extra="forbid", frozen=True)
    judgment_id: NonEmpty
    case_id: NonEmpty
    spans: tuple[CanonicalReferenceSpan, ...] = ()
    status: Literal["complete", "incomplete", "unavailable"] = "complete"
    provenance: NonEmpty
    annotation_scope: NonEmpty
    rationale: str | None = None

    @model_validator(mode="after")
    def unique_annotations(self):
        span_ids = [span.span_id for span in self.spans]
        if len(span_ids) != len(set(span_ids)):
            raise ValueError("exact duplicate reference-span annotations are invalid")
        if self.status == "unavailable" and self.spans:
            raise ValueError("unavailable judgments cannot contain reference spans")
        return self


class CanonicalInterval(BaseModel):
    """An interval in one exact document revision and canonical section."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    document_id: Identity
    revision_id: Identity
    source_id: NonEmpty
    section_id: NonEmpty
    start_offset: int = Field(ge=0)
    end_offset: int = Field(gt=0)

    @model_validator(mode="after")
    def nonempty_interval(self):
        if self.end_offset <= self.start_offset:
            raise ValueError("canonical interval must be nonempty")
        return self

    @property
    def length(self) -> int:
        return self.end_offset - self.start_offset

    @property
    def provenance_key(self) -> tuple[str, str, str, str]:
        return (self.source_id, self.document_id, self.revision_id, self.section_id)


class SpanMetricMeasurement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    metric: NonEmpty
    cutoff: int = Field(gt=0)
    status: MetricStatus
    value: float | int | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def value_matches_status(self):
        if (self.status == "defined") != (self.value is not None):
            raise ValueError("only defined metrics carry a numeric value")
        return self


class MarginalEvidenceGain(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    rank: int = Field(ge=1)
    chunk_id: NonEmpty
    status: Literal["defined", "unavailable", "incomplete"]
    unique_relevant_characters: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def gain_matches_status(self):
        if (self.status == "defined") != (self.unique_relevant_characters is not None):
            raise ValueError("defined marginal gain requires a measured value")
        return self


class ReferenceSpanCaseEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    case_id: NonEmpty
    judgment_id: NonEmpty | None = None
    execution_status: Literal["succeeded", "failed"]
    evaluation_status: Literal["completed", "failed"]
    execution_reference: NonEmpty
    collection_id: NonEmpty | None = None
    requested_top_k: int | None = Field(default=None, ge=1)
    index_identity: NonEmpty | None = None
    retrieval_configuration_id: NonEmpty | None = None
    chunking_configuration_id: Identity | None = None
    ranked_candidate_ids: tuple[NonEmpty, ...] = ()
    metrics: tuple[SpanMetricMeasurement, ...]
    marginal_gains: tuple[MarginalEvidenceGain, ...] = ()
    failure_code: NonEmpty | None = None


class SpanMetricAggregate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    metric: NonEmpty
    cutoff: int = Field(gt=0)
    macro_value: float | None = None
    eligible_cases: int = Field(ge=0)
    undefined_cases: int = Field(ge=0)
    unavailable_cases: int = Field(ge=0)
    incomplete_cases: int = Field(ge=0)


class ReferenceSpanAggregate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    cutoff: int = Field(gt=0)
    total_cases: int = Field(ge=0)
    successful_retrieval_cases: int = Field(ge=0)
    failed_retrieval_cases: int = Field(ge=0)
    metrics: tuple[SpanMetricAggregate, ...]


class ReferenceSpanEvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    benchmark_id: NonEmpty
    shared_benchmark_fingerprint: Fingerprint
    judgment_fingerprint: Fingerprint
    evaluation_contract_version: Literal["aion-reference-span-eval-v1"] = (
        "aion-reference-span-eval-v1"
    )
    cutoffs: tuple[int, ...]
    cases: tuple[ReferenceSpanCaseEvaluation, ...]
    aggregates: tuple[ReferenceSpanAggregate, ...]


class ReferenceSpanValidationError(ValueError):
    """Structured invalid canonical reference or captured candidate failure."""

    def __init__(self, code: str, message: str, *, case_id: str | None = None):
        super().__init__(message)
        self.code = code
        self.case_id = case_id


class CanonicalSpanResolver(Protocol):
    """Read-only canonical access needed after retrieval capture."""

    def get_revision(self, revision_id: str) -> DocumentRevision: ...

    def get_chunk(self, chunk_id: str) -> CorpusChunk: ...

    def get_metadata_snapshot(self, snapshot_id: str) -> SourceMetadataSnapshot: ...


def interval_for_span(span: CanonicalReferenceSpan) -> CanonicalInterval:
    return CanonicalInterval(
        document_id=span.document_id,
        revision_id=span.revision_id,
        source_id=span.source_id,
        section_id=span.section_id,
        start_offset=span.start_offset,
        end_offset=span.end_offset,
    )


def interval_for_chunk(chunk: CorpusChunk) -> CanonicalInterval:
    return CanonicalInterval(
        document_id=chunk.document_id,
        revision_id=chunk.revision_id,
        source_id=_source_identity(chunk.source),
        section_id=chunk.section_id,
        start_offset=chunk.start_offset,
        end_offset=chunk.end_offset,
    )


def _sort_key(interval: CanonicalInterval):
    return (*interval.provenance_key, interval.start_offset, interval.end_offset)


def merge_intervals(
    intervals: Sequence[CanonicalInterval], *, merge_adjacent: bool = True
) -> tuple[CanonicalInterval, ...]:
    """Union intervals by exact provenance; O(n log n) sorting plus O(n) merge."""
    ordered = sorted(intervals, key=_sort_key)
    merged: list[CanonicalInterval] = []
    for interval in ordered:
        if merged:
            previous = merged[-1]
            same_group = previous.provenance_key == interval.provenance_key
            touches = (
                interval.start_offset <= previous.end_offset
                if merge_adjacent
                else interval.start_offset < previous.end_offset
            )
            if same_group and touches:
                merged[-1] = previous.model_copy(
                    update={"end_offset": max(previous.end_offset, interval.end_offset)}
                )
                continue
        merged.append(interval)
    return tuple(merged)


def union_length(intervals: Sequence[CanonicalInterval]) -> int:
    return sum(interval.length for interval in merge_intervals(intervals))


def intersect_intervals(
    left: Sequence[CanonicalInterval], right: Sequence[CanonicalInterval]
) -> tuple[CanonicalInterval, ...]:
    """Return exact provenance-matched intersection in O(n log n + m log m)."""
    a = merge_intervals(left)
    b = merge_intervals(right)
    i = j = 0
    output: list[CanonicalInterval] = []
    while i < len(a) and j < len(b):
        one, two = a[i], b[j]
        if one.provenance_key < two.provenance_key:
            i += 1
            continue
        if one.provenance_key > two.provenance_key:
            j += 1
            continue
        start = max(one.start_offset, two.start_offset)
        end = min(one.end_offset, two.end_offset)
        if start < end:
            output.append(
                CanonicalInterval(
                    document_id=one.document_id,
                    revision_id=one.revision_id,
                    source_id=one.source_id,
                    section_id=one.section_id,
                    start_offset=start,
                    end_offset=end,
                )
            )
        if one.end_offset <= two.end_offset:
            i += 1
        else:
            j += 1
    return tuple(output)


def intersection_length(
    left: Sequence[CanonicalInterval], right: Sequence[CanonicalInterval]
) -> int:
    return union_length(intersect_intervals(left, right))


def interval_contains(
    container: Sequence[CanonicalInterval], target: CanonicalInterval
) -> bool:
    return any(
        interval.provenance_key == target.provenance_key
        and interval.start_offset <= target.start_offset
        and interval.end_offset >= target.end_offset
        for interval in merge_intervals(container)
    )


def validate_reference_span(
    span: CanonicalReferenceSpan, resolver: CanonicalSpanResolver
) -> CanonicalInterval:
    """Validate exact historical revision, source, section, offsets and text hash."""
    try:
        revision = resolver.get_revision(span.revision_id)
    except (LookupError, ValueError) as error:
        raise ReferenceSpanValidationError(
            "missing_revision", "referenced canonical revision is missing or invalid"
        ) from error
    if (
        revision.revision_id != span.revision_id
        or revision.document_id != span.document_id
        or CanonicalDocument.from_source(revision.source).document_id
        != span.document_id
        or _source_identity(revision.source) != span.source_id
    ):
        raise ReferenceSpanValidationError(
            "provenance_mismatch", "reference span identity does not match its revision"
        )
    section = next(
        (row for row in revision.sections if row.section_id == span.section_id), None
    )
    if section is None:
        raise ReferenceSpanValidationError(
            "missing_section", "referenced canonical section is missing"
        )
    text = section.text[span.start_offset : span.end_offset]
    if (
        span.end_offset > len(section.text)
        or len(text) != span.end_offset - span.start_offset
        or hashlib.sha256(text.encode("utf-8")).hexdigest() != span.text_sha256
    ):
        raise ReferenceSpanValidationError(
            "fingerprint_mismatch", "reference text fingerprint or offsets are invalid"
        )
    return interval_for_span(span)


def validate_retrieval_result(
    result: RetrievalResult,
    resolver: CanonicalSpanResolver,
    *,
    expected_retrieval_configuration_id: str | None = None,
) -> tuple[CanonicalInterval, ...]:
    """Read-only canonical integrity check of captured candidates; never replaces them."""
    if expected_retrieval_configuration_id is not None and (
        result.request.configuration_id != expected_retrieval_configuration_id
    ):
        raise ReferenceSpanValidationError(
            "configuration_mismatch", "captured retrieval configuration differs"
        )
    if tuple(hit.rank for hit in result.hits) != tuple(range(1, len(result.hits) + 1)):
        raise ReferenceSpanValidationError(
            "invalid_rank_order", "captured ranks must be contiguous and ordered"
        )
    if (
        len(result.hits) > result.request.top_k
        or len(result.hits) > result.candidate_count
    ):
        raise ReferenceSpanValidationError(
            "invalid_candidate_count", "captured result count is inconsistent"
        )
    if (
        result.request.chunking_configuration_id is not None
        and result.chunking_configuration_id != result.request.chunking_configuration_id
    ):
        raise ReferenceSpanValidationError(
            "chunking_configuration_mismatch",
            "captured result differs from requested chunking configuration",
        )
    chunk_ids = [hit.chunk.chunk_id for hit in result.hits]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ReferenceSpanValidationError(
            "duplicate_candidate", "captured retrieval contains duplicate chunk IDs"
        )
    config_ids = {hit.chunk.chunking_config_id for hit in result.hits}
    if len(config_ids) > 1 or (
        result.chunking_configuration_id is not None
        and config_ids
        and config_ids != {result.chunking_configuration_id}
    ):
        raise ReferenceSpanValidationError(
            "chunking_configuration_mismatch",
            "captured candidates do not share the selected chunking configuration",
        )
    revision_cache: dict[str, DocumentRevision] = {}
    intervals = []
    for hit in result.hits:
        captured = hit.chunk
        try:
            canonical = resolver.get_chunk(captured.chunk_id)
            revision = revision_cache.get(captured.revision_id)
            if revision is None:
                revision = resolver.get_revision(captured.revision_id)
                revision_cache[captured.revision_id] = revision
        except (LookupError, ValueError) as error:
            raise ReferenceSpanValidationError(
                "missing_candidate_content", "captured canonical candidate is missing"
            ) from error
        section = next(
            (row for row in revision.sections if row.section_id == captured.section_id),
            None,
        )
        if section is None:
            raise ReferenceSpanValidationError(
                "missing_candidate_section", "captured candidate section is missing"
            )
        expected_text = section.text[captured.start_offset : captured.end_offset]
        if (
            canonical.chunk_id != captured.chunk_id
            or canonical.document_id != captured.document_id
            or canonical.revision_id != captured.revision_id
            or canonical.section_id != captured.section_id
            or canonical.start_offset != captured.start_offset
            or canonical.end_offset != captured.end_offset
            or canonical.text != captured.text
            or canonical.text_sha256 != captured.text_sha256
            or canonical.chunking_config_id != captured.chunking_config_id
            or canonical.section_type != captured.section_type
            or captured.source.provider_scoped_identity
            != revision.source.provider_scoped_identity
            or captured.source_location_url != canonical.source_location_url
            or captured.heading != canonical.heading
            or captured.page_start != canonical.page_start
            or captured.page_end != canonical.page_end
            or captured.end_offset > len(section.text)
            or captured.start_offset < 0
            or captured.end_offset <= captured.start_offset
            or expected_text != captured.text
            or len(captured.text) != captured.end_offset - captured.start_offset
            or hashlib.sha256(captured.text.encode("utf-8")).hexdigest()
            != captured.text_sha256
        ):
            raise ReferenceSpanValidationError(
                "candidate_provenance_mismatch",
                "captured candidate differs from exact canonical content",
            )
        if captured.metadata_snapshot_id is not None:
            try:
                snapshot = resolver.get_metadata_snapshot(captured.metadata_snapshot_id)
            except (AttributeError, LookupError, ValueError) as error:
                raise ReferenceSpanValidationError(
                    "missing_metadata_snapshot",
                    "captured candidate metadata is missing",
                ) from error
            if (
                snapshot.document_id != captured.document_id
                or snapshot.source != captured.source
            ):
                raise ReferenceSpanValidationError(
                    "metadata_provenance_mismatch",
                    "captured metadata snapshot does not match candidate provenance",
                )
        elif captured.source != revision.source:
            raise ReferenceSpanValidationError(
                "metadata_provenance_mismatch",
                "candidate without a metadata snapshot differs from revision provenance",
            )
        intervals.append(interval_for_chunk(captured))
    return tuple(intervals)


def reference_span_judgment_for_case(
    case: EvaluationCase,
) -> ReferenceSpanJudgment | None:
    if case.source_evaluator_definition is None:
        return None
    return ReferenceSpanJudgment.model_validate(case.source_evaluator_definition)


def reference_span_judgments_fingerprint(benchmark: BenchmarkDefinition) -> str:
    entries = []
    for case in benchmark.cases:
        judgment = reference_span_judgment_for_case(case)
        if judgment is None:
            entries.append({"case_id": case.case_id, "judgment": None})
            continue
        entries.append(
            {
                "case_id": case.case_id,
                "judgment_id": judgment.judgment_id,
                "status": judgment.status,
                "provenance": judgment.provenance,
                "annotation_scope": judgment.annotation_scope,
                "rationale": judgment.rationale,
                "spans": [
                    span.model_dump(mode="json")
                    for span in sorted(judgment.spans, key=lambda value: value.span_id)
                ],
            }
        )
    payload = {"contract": "aion-reference-span-judgments-v1", "cases": entries}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def reference_span_benchmark_fingerprint(
    benchmark: BenchmarkDefinition, cutoffs: Sequence[int]
) -> str:
    _validate_cutoffs(cutoffs)
    payload = {
        "contract": "aion-reference-span-eval-v1",
        "benchmark_id": benchmark.benchmark_id,
        "cutoffs": list(cutoffs),
        "cases": [
            {
                "case_id": case.case_id,
                "query": case.runtime_input.question,
                "judgment": (
                    reference_span_judgment_for_case(case).model_dump(mode="json")
                    if reference_span_judgment_for_case(case)
                    else None
                ),
            }
            for case in benchmark.cases
        ],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


_EFFECTIVENESS_METRICS = (
    "character_evidence_coverage",
    "complete_span_recall",
    "single_chunk_complete_span_recall",
    "complete_evidence_recovery",
    "single_chunk_complete_evidence_recovery",
    "any_evidence_hit",
    "first_evidence_overlap_rank",
    "reciprocal_first_evidence_overlap_rank",
    "first_complete_span_rank",
    "first_complete_evidence_recovery_rank",
)
_CONTEXT_METRICS = (
    "retrieved_character_volume",
    "unique_retrieved_character_volume",
    "unique_relevant_character_volume",
    "unique_non_gold_character_volume",
    "unique_context_precision",
    "repeated_character_volume",
    "context_redundancy_ratio",
    "evidence_yield",
)


def _metric(
    name: str,
    cutoff: int,
    value: float | None,
    *,
    status: MetricStatus | None = None,
    reason: str | None = None,
) -> SpanMetricMeasurement:
    return SpanMetricMeasurement(
        metric=name,
        cutoff=cutoff,
        status=status or ("defined" if value is not None else "undefined"),
        value=value,
        reason=reason,
    )


def _unavailable_metrics(cutoffs: Sequence[int], reason: str, status="unavailable"):
    return tuple(
        _metric(name, cutoff, None, status=status, reason=reason)
        for cutoff in cutoffs
        for name in (*_EFFECTIVENESS_METRICS, *_CONTEXT_METRICS)
    )


def _case_metrics(
    judgment: ReferenceSpanJudgment,
    gold_spans: tuple[CanonicalInterval, ...],
    candidates: tuple[CanonicalInterval, ...],
    cutoffs: Sequence[int],
) -> tuple[tuple[SpanMetricMeasurement, ...], tuple[MarginalEvidenceGain, ...]]:
    gold_union = merge_intervals(gold_spans)
    metrics: list[SpanMetricMeasurement] = []
    gains: list[MarginalEvidenceGain] = []
    cumulative: list[CanonicalInterval] = []
    previous_relevant = 0
    for rank, interval in enumerate(candidates, 1):
        cumulative.append(interval)
        if judgment.status == "complete":
            current_relevant = intersection_length(gold_union, cumulative)
            gains.append(
                MarginalEvidenceGain(
                    rank=rank,
                    chunk_id=f"rank:{rank}",  # replaced with the validated candidate ID
                    status="defined",
                    unique_relevant_characters=current_relevant - previous_relevant,
                )
            )
            previous_relevant = current_relevant
        else:
            gains.append(
                MarginalEvidenceGain(
                    rank=rank,
                    chunk_id=f"rank:{rank}",  # replaced with the validated candidate ID
                    status="incomplete"
                    if judgment.status == "incomplete"
                    else "unavailable",
                )
            )
    for cutoff in cutoffs:
        top = candidates[:cutoff]
        retrieved_volume = sum(interval.length for interval in top)
        retrieved_union = merge_intervals(top)
        unique_volume = union_length(retrieved_union)
        if judgment.status != "complete":
            status = "incomplete" if judgment.status == "incomplete" else "unavailable"
            metrics.extend(
                _metric(
                    name, cutoff, None, status=status, reason=f"judgments are {status}"
                )
                for name in _EFFECTIVENESS_METRICS
            )
            relevant_volume = None
        elif not gold_spans:
            metrics.extend(
                _metric(
                    name,
                    cutoff,
                    0 if name == "any_evidence_hit" else None,
                    status="defined" if name == "any_evidence_hit" else "undefined",
                    reason=(
                        None
                        if name == "any_evidence_hit"
                        else "complete judgment has no annotated relevant spans"
                    ),
                )
                for name in _EFFECTIVENESS_METRICS
            )
            relevant_volume = 0
        else:
            relevant_volume = intersection_length(gold_union, retrieved_union)
            char_gold = union_length(gold_union)
            complete_span_count = sum(
                interval_contains(retrieved_union, gold) for gold in gold_spans
            )
            single_chunk_count = sum(
                any(
                    retrieved.provenance_key == gold.provenance_key
                    and retrieved.start_offset <= gold.start_offset
                    and retrieved.end_offset >= gold.end_offset
                    for retrieved in top
                )
                for gold in gold_spans
            )
            cumulative_for_ranks: list[CanonicalInterval] = []
            first_overlap_rank = None
            first_complete_span_rank = None
            first_complete_evidence_rank = None
            for rank, interval in enumerate(top, 1):
                cumulative_for_ranks.append(interval)
                if (
                    first_overlap_rank is None
                    and intersection_length(gold_union, (interval,)) > 0
                ):
                    first_overlap_rank = rank
                if first_complete_span_rank is None and any(
                    interval_contains(cumulative_for_ranks, gold) for gold in gold_spans
                ):
                    first_complete_span_rank = rank
                if first_complete_evidence_rank is None and all(
                    interval_contains(cumulative_for_ranks, gold) for gold in gold_spans
                ):
                    first_complete_evidence_rank = rank
            metrics.extend(
                (
                    _metric(
                        "character_evidence_coverage",
                        cutoff,
                        relevant_volume / char_gold,
                    ),
                    _metric(
                        "complete_span_recall",
                        cutoff,
                        complete_span_count / len(gold_spans),
                    ),
                    _metric(
                        "single_chunk_complete_span_recall",
                        cutoff,
                        single_chunk_count / len(gold_spans),
                    ),
                    _metric(
                        "complete_evidence_recovery",
                        cutoff,
                        float(complete_span_count == len(gold_spans)),
                    ),
                    _metric(
                        "single_chunk_complete_evidence_recovery",
                        cutoff,
                        float(single_chunk_count == len(gold_spans)),
                    ),
                    _metric("any_evidence_hit", cutoff, float(relevant_volume > 0)),
                    _metric(
                        "first_evidence_overlap_rank",
                        cutoff,
                        first_overlap_rank,
                        status="defined"
                        if first_overlap_rank is not None
                        else "undefined",
                        reason=None
                        if first_overlap_rank is not None
                        else "no evidence overlap in cutoff",
                    ),
                    _metric(
                        "reciprocal_first_evidence_overlap_rank",
                        cutoff,
                        1 / first_overlap_rank
                        if first_overlap_rank is not None
                        else 0.0,
                    ),
                    _metric(
                        "first_complete_span_rank",
                        cutoff,
                        first_complete_span_rank,
                        status="defined"
                        if first_complete_span_rank is not None
                        else "undefined",
                        reason=None
                        if first_complete_span_rank is not None
                        else "no complete span recovered in cutoff",
                    ),
                    _metric(
                        "first_complete_evidence_recovery_rank",
                        cutoff,
                        first_complete_evidence_rank,
                        status="defined"
                        if first_complete_evidence_rank is not None
                        else "undefined",
                        reason=None
                        if first_complete_evidence_rank is not None
                        else "not all required spans recovered in cutoff",
                    ),
                )
            )
        assert relevant_volume is None or relevant_volume <= unique_volume
        metrics.extend(
            (
                _metric("retrieved_character_volume", cutoff, retrieved_volume),
                _metric("unique_retrieved_character_volume", cutoff, unique_volume),
                _metric(
                    "unique_relevant_character_volume",
                    cutoff,
                    relevant_volume,
                    status="defined" if relevant_volume is not None else "unavailable",
                ),
                _metric(
                    "unique_non_gold_character_volume",
                    cutoff,
                    unique_volume - relevant_volume
                    if relevant_volume is not None
                    else None,
                    status="defined" if relevant_volume is not None else "unavailable",
                ),
                _metric(
                    "unique_context_precision",
                    cutoff,
                    relevant_volume / unique_volume
                    if unique_volume and relevant_volume is not None
                    else (
                        0.0 if unique_volume and judgment.status == "complete" else None
                    ),
                    status="defined"
                    if unique_volume and relevant_volume is not None
                    else (
                        "undefined"
                        if not unique_volume and judgment.status == "complete"
                        else (
                            "incomplete"
                            if judgment.status == "incomplete"
                            else "unavailable"
                        )
                    ),
                    reason="no unique context or complete labels unavailable",
                ),
                _metric(
                    "repeated_character_volume",
                    cutoff,
                    retrieved_volume - unique_volume,
                ),
                _metric(
                    "context_redundancy_ratio",
                    cutoff,
                    (retrieved_volume - unique_volume) / retrieved_volume
                    if retrieved_volume
                    else None,
                    status="defined" if retrieved_volume else "undefined",
                    reason=None if retrieved_volume else "no context retrieved",
                ),
                _metric(
                    "evidence_yield",
                    cutoff,
                    relevant_volume / retrieved_volume
                    if retrieved_volume and relevant_volume is not None
                    else (
                        0.0
                        if retrieved_volume and judgment.status == "complete"
                        else None
                    ),
                    status="defined"
                    if retrieved_volume and relevant_volume is not None
                    else (
                        "undefined"
                        if not retrieved_volume and judgment.status == "complete"
                        else (
                            "incomplete"
                            if judgment.status == "incomplete"
                            else "unavailable"
                        )
                    ),
                    reason="no context or complete labels unavailable",
                ),
            )
        )
    return tuple(metrics), tuple(gains)


def _validate_cutoffs(cutoffs: Sequence[int]) -> tuple[int, ...]:
    result = tuple(cutoffs)
    if not result or any(
        not isinstance(value, int) or isinstance(value, bool) or value <= 0
        for value in result
    ):
        raise ValueError("evaluation cutoffs must be positive integers")
    if len(set(result)) != len(result):
        raise ValueError("evaluation cutoffs must be unique")
    return tuple(sorted(result))


def evaluate_reference_span_captures(
    benchmark: BenchmarkDefinition,
    captures: Sequence[ExecutionCapture],
    resolver: CanonicalSpanResolver,
    *,
    cutoffs: Sequence[int],
    expected_retrieval_configuration_ids: Mapping[str, str] | None = None,
) -> ReferenceSpanEvaluationReport:
    """Evaluate runner captures after execution; gold spans never reach adapters."""
    checked_cutoffs = _validate_cutoffs(cutoffs)
    expected_retrieval_configuration_ids = expected_retrieval_configuration_ids or {}
    by_case = {}
    for capture in captures:
        if capture.slot.capture_kind != "independent_execution":
            continue
        if capture.slot.case_id in by_case:
            raise ValueError(
                "reference-span evaluation requires at most one independent capture per case"
            )
        by_case[capture.slot.case_id] = capture
    results: list[ReferenceSpanCaseEvaluation] = []
    for case in benchmark.cases:
        capture = by_case.get(case.case_id)
        execution_ref = (
            capture.execution_reference if capture else f"missing:{case.case_id}"
        )
        try:
            judgment = reference_span_judgment_for_case(case)
        except (ValueError, TypeError):
            results.append(
                ReferenceSpanCaseEvaluation(
                    case_id=case.case_id,
                    execution_status="failed"
                    if capture is None
                    or capture.status != CapturedExecutionStatus.COMPLETED
                    else "succeeded",
                    evaluation_status="failed",
                    execution_reference=execution_ref,
                    metrics=_unavailable_metrics(
                        checked_cutoffs, "invalid reference judgment"
                    ),
                    failure_code="invalid_judgment",
                )
            )
            continue
        judgment_intervals: tuple[CanonicalInterval, ...] = ()
        if judgment is not None:
            if judgment.case_id != case.case_id:
                results.append(
                    ReferenceSpanCaseEvaluation(
                        case_id=case.case_id,
                        judgment_id=judgment.judgment_id,
                        execution_status=(
                            "succeeded"
                            if capture is not None
                            and capture.status == CapturedExecutionStatus.COMPLETED
                            else "failed"
                        ),
                        evaluation_status="failed",
                        execution_reference=execution_ref,
                        metrics=_unavailable_metrics(
                            checked_cutoffs, "judgment case identity differs"
                        ),
                        failure_code="judgment_case_mismatch",
                    )
                )
                continue
            try:
                judgment_intervals = tuple(
                    validate_reference_span(span, resolver) for span in judgment.spans
                )
            except ReferenceSpanValidationError as error:
                results.append(
                    ReferenceSpanCaseEvaluation(
                        case_id=case.case_id,
                        judgment_id=judgment.judgment_id,
                        execution_status="failed"
                        if capture is None
                        or capture.status != CapturedExecutionStatus.COMPLETED
                        else "succeeded",
                        evaluation_status="failed",
                        execution_reference=execution_ref,
                        metrics=_unavailable_metrics(checked_cutoffs, str(error)),
                        failure_code=error.code,
                    )
                )
                continue
        succeeded = bool(
            capture
            and capture.status == CapturedExecutionStatus.COMPLETED
            and capture.observations
            and capture.observations.retrieval_result
        )
        if not succeeded:
            results.append(
                ReferenceSpanCaseEvaluation(
                    case_id=case.case_id,
                    judgment_id=judgment.judgment_id if judgment else None,
                    execution_status="failed",
                    evaluation_status="completed",
                    execution_reference=execution_ref,
                    metrics=_unavailable_metrics(
                        checked_cutoffs,
                        "retrieval execution failed or was not captured",
                        status="unavailable",
                    ),
                    failure_code=capture.diagnostic_code
                    if capture
                    else "missing_capture",
                )
            )
            continue
        assert capture is not None and capture.observations is not None
        result = capture.observations.retrieval_result
        assert result is not None
        if max(checked_cutoffs) > result.request.top_k:
            raise ValueError(
                f"evaluation cutoff exceeds captured top_k for {case.case_id}"
            )
        if result.request.query != case.runtime_input.question:
            results.append(
                ReferenceSpanCaseEvaluation(
                    case_id=case.case_id,
                    judgment_id=judgment.judgment_id if judgment else None,
                    execution_status="succeeded",
                    evaluation_status="failed",
                    execution_reference=execution_ref,
                    collection_id=result.request.collection_id,
                    requested_top_k=result.request.top_k,
                    index_identity=result.index_identity,
                    retrieval_configuration_id=result.request.configuration_id,
                    ranked_candidate_ids=tuple(
                        hit.chunk.chunk_id for hit in result.hits
                    ),
                    metrics=_unavailable_metrics(
                        checked_cutoffs,
                        "captured query differs from benchmark runtime input",
                    ),
                    failure_code="query_mismatch",
                )
            )
            continue
        try:
            candidate_intervals = validate_retrieval_result(
                result,
                resolver,
                expected_retrieval_configuration_id=expected_retrieval_configuration_ids.get(
                    case.case_id
                ),
            )
        except ReferenceSpanValidationError as error:
            results.append(
                ReferenceSpanCaseEvaluation(
                    case_id=case.case_id,
                    judgment_id=judgment.judgment_id if judgment else None,
                    execution_status="succeeded",
                    evaluation_status="failed",
                    execution_reference=execution_ref,
                    collection_id=result.request.collection_id,
                    requested_top_k=result.request.top_k,
                    index_identity=result.index_identity,
                    retrieval_configuration_id=result.request.configuration_id,
                    ranked_candidate_ids=tuple(
                        hit.chunk.chunk_id for hit in result.hits
                    ),
                    metrics=_unavailable_metrics(checked_cutoffs, str(error)),
                    failure_code=error.code,
                )
            )
            continue
        effective_judgment = judgment or ReferenceSpanJudgment(
            judgment_id=f"unavailable:{case.case_id}",
            case_id=case.case_id,
            status="unavailable",
            provenance="no evaluator judgment provided",
            annotation_scope="unavailable",
        )
        metric_rows, gain_rows = _case_metrics(
            effective_judgment, judgment_intervals, candidate_intervals, checked_cutoffs
        )
        gains = tuple(
            gain.model_copy(
                update={"chunk_id": result.hits[gain.rank - 1].chunk.chunk_id}
            )
            for gain in gain_rows
        )
        results.append(
            ReferenceSpanCaseEvaluation(
                case_id=case.case_id,
                judgment_id=judgment.judgment_id if judgment else None,
                execution_status="succeeded",
                evaluation_status="completed",
                execution_reference=execution_ref,
                collection_id=result.request.collection_id,
                requested_top_k=result.request.top_k,
                index_identity=result.index_identity,
                retrieval_configuration_id=result.request.configuration_id,
                chunking_configuration_id=result.chunking_configuration_id
                or (result.hits[0].chunk.chunking_config_id if result.hits else None),
                ranked_candidate_ids=tuple(hit.chunk.chunk_id for hit in result.hits),
                metrics=metric_rows,
                marginal_gains=gains,
            )
        )
    aggregate_rows = []
    for cutoff in checked_cutoffs:
        metrics = []
        names = (*_EFFECTIVENESS_METRICS, *_CONTEXT_METRICS)
        for name in names:
            rows = [
                metric
                for case in results
                for metric in case.metrics
                if metric.metric == name and metric.cutoff == cutoff
            ]
            values = [row.value for row in rows if row.status == "defined"]
            metrics.append(
                SpanMetricAggregate(
                    metric=name,
                    cutoff=cutoff,
                    macro_value=sum(values) / len(values) if values else None,
                    eligible_cases=len(values),
                    undefined_cases=sum(row.status == "undefined" for row in rows),
                    unavailable_cases=sum(row.status == "unavailable" for row in rows),
                    incomplete_cases=sum(row.status == "incomplete" for row in rows),
                )
            )
        aggregate_rows.append(
            ReferenceSpanAggregate(
                cutoff=cutoff,
                total_cases=len(results),
                successful_retrieval_cases=sum(
                    row.execution_status == "succeeded" for row in results
                ),
                failed_retrieval_cases=sum(
                    row.execution_status == "failed" for row in results
                ),
                metrics=tuple(metrics),
            )
        )
    return ReferenceSpanEvaluationReport(
        benchmark_id=benchmark.benchmark_id,
        shared_benchmark_fingerprint=reference_span_benchmark_fingerprint(
            benchmark, checked_cutoffs
        ),
        judgment_fingerprint=reference_span_judgments_fingerprint(benchmark),
        cutoffs=checked_cutoffs,
        cases=tuple(results),
        aggregates=tuple(aggregate_rows),
    )
