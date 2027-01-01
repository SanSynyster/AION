"""Deterministic context selection over exact canonical expansion spans."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from time import perf_counter
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from aion.evaluation.reference_spans import CanonicalReferenceSpan
from aion.evidence import content_sha256
from aion.retrieval.context_configurations import ContextSelectionConfig
from aion.retrieval.context_expansion import (
    CanonicalContextResolver,
    ExpandedCanonicalContext,
    evidence_for_expanded_span,
)


class ContextSelectionError(ValueError):
    """Structured deterministic selector error."""

    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


class SelectionDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_span_id: str
    child_id: str
    input_rank: int = Field(ge=1)
    status: Literal["selected", "skipped", "stopped", "adapted", "failed"]
    reason: Literal[
        "fits",
        "exact_duplicate",
        "overlap_added_no_new_text",
        "over_budget",
        "strict_prefix_stop",
        "child_adapted_to_remaining_budget",
        "child_does_not_fit",
        "invalid_candidate",
    ]
    raw_candidate_characters: int = Field(ge=0)
    previously_covered_characters: int = Field(ge=0)
    marginal_canonical_characters: int = Field(ge=0)
    resulting_cost: int = Field(ge=0)
    adapted_span_id: str | None = None


class AssembledContextSpan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    span: CanonicalReferenceSpan
    text: str
    child_ids: tuple[str, ...]
    source_span_ids: tuple[str, ...]
    source_ranks: tuple[int, ...]
    evidence_ids: tuple[str, ...]
    span_fingerprint: str
    contributing_child_evidence_ids: tuple[str, ...] = ()
    canonical_evidence_id: str | None = None


class ContextSelectionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["succeeded", "failed"]
    failure_code: str | None = None
    configuration: ContextSelectionConfig
    configuration_identity: str
    input_candidate_count: int = Field(ge=0)
    selected_candidate_count: int = Field(ge=0)
    selected_candidates: tuple[ExpandedCanonicalContext, ...] = ()
    assembled_spans: tuple[AssembledContextSpan, ...] = ()
    decisions: tuple[SelectionDecision, ...] = ()
    serialized_context: str = ""
    canonical_content_characters: int = Field(default=0, ge=0)
    serialized_characters: int = Field(default=0, ge=0)
    budget_utilization: float = Field(default=0.0, ge=0, le=1)
    exact_duplicate_spans_encountered: int = Field(default=0, ge=0)
    exact_duplicate_spans_retained: int = Field(default=0, ge=0)
    maximum_exact_span_copies: int = Field(default=1, ge=1)
    exact_duplicate_spans_removed: int = Field(default=0, ge=0)
    overlap_detected_clusters: int = Field(default=0, ge=0)
    overlapping_spans_merged: int = Field(default=0, ge=0)
    fully_covered_spans: int = Field(default=0, ge=0)
    provenance_only_contributions: int = Field(default=0, ge=0)
    raw_candidate_characters: int = Field(default=0, ge=0)
    repeated_canonical_characters_removed: int = Field(default=0, ge=0)
    empty_context: bool
    timing_seconds: dict[str, FiniteFloat] = Field(default_factory=dict)


class ChildEmbeddingVector(BaseModel):
    """Verified existing normalized child vector; never a parent-span vector."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str
    embedding_space_id: str
    encoding_role: Literal["document"]
    dimensions: int = Field(gt=0)
    vector_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    values: tuple[FiniteFloat, ...]

    @model_validator(mode="after")
    def valid_normalized_vector(self):
        if len(self.values) != self.dimensions:
            raise ValueError("embedding dimension mismatch")
        raw = np.asarray(self.values, dtype=np.dtype("<f4"))
        if not np.isfinite(raw).all():
            raise ValueError("nonfinite embedding vector")
        digest = hashlib.sha256(raw.tobytes()).hexdigest()
        if digest != self.vector_sha256:
            raise ValueError("embedding vector fingerprint mismatch")
        norm = float(np.linalg.norm(raw.astype(np.float64)))
        if not math.isfinite(norm) or abs(norm - 1.0) > 1e-4:
            raise ValueError("embedding vector is not unit normalized")
        return self


class MMRConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    lambda_relevance: FiniteFloat = Field(ge=0, le=1)
    candidate_depth: int = Field(ge=1, le=100_000)
    selected_child_depth: int = Field(ge=1, le=100_000)
    relevance_transform: Literal["dense_minmax_v1", "dense_rank_v1"] = "dense_minmax_v1"
    embedding_space_id: str = Field(min_length=1)
    dimensions: int = Field(gt=0)

    @property
    def configuration_identity(self) -> str:
        encoded = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        )
        return "mmrcfg:" + hashlib.sha256(encoded.encode()).hexdigest()


class MMRSelectionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["succeeded", "failed"]
    failure_code: str | None = None
    configuration: MMRConfig
    configuration_identity: str
    selected: tuple[ExpandedCanonicalContext, ...] = ()
    mmr_scores: tuple[FiniteFloat, ...] = ()
    relevance_values: tuple[FiniteFloat, ...] = ()
    maximum_selected_similarity: tuple[FiniteFloat, ...] = ()
    timing_seconds: dict[str, FiniteFloat] = Field(default_factory=dict)


def _span_order(item: ExpandedCanonicalContext) -> tuple[int, str]:
    return item.child.ranking_rank, item.expanded_span_identity or ""


def _key(span: CanonicalReferenceSpan) -> tuple[str, str, str, str]:
    return span.source_id, span.document_id, span.revision_id, span.section_id


def _assembled_evidence_id(span: CanonicalReferenceSpan) -> str:
    """Compute the established evidence ID for an exact canonical span."""
    try:
        provider, provider_source_id = json.loads(span.source_id)
    except (ValueError, TypeError) as error:
        raise ContextSelectionError(
            "invalid_canonical_source", "canonical source identity is malformed"
        ) from error
    identity = "\0".join(
        (
            f"{provider}:{provider_source_id}",
            span.section_id,
            f"canonical-revision:{span.revision_id}",
            str(span.start_offset),
            str(span.end_offset),
            span.text_sha256,
        )
    )
    return f"ev:{content_sha256(identity)}"


def _merge_intervals(
    candidates: Sequence[ExpandedCanonicalContext], merge_adjacent: bool
) -> list[AssembledContextSpan]:
    valid = [
        item
        for item in candidates
        if item.status == "succeeded"
        and item.span is not None
        and item.expanded_text is not None
    ]
    grouped: dict[tuple[str, str, str, str], list[ExpandedCanonicalContext]] = {}
    for item in valid:
        grouped.setdefault(_key(item.span), []).append(item)

    assembled: list[AssembledContextSpan] = []
    for items in grouped.values():
        items.sort(
            key=lambda item: (
                item.span.start_offset,
                item.span.end_offset,
                *_span_order(item),
            )
        )
        clusters: list[list[ExpandedCanonicalContext]] = []
        for item in items:
            if not clusters:
                clusters.append([item])
                continue
            previous_end = max(row.span.end_offset for row in clusters[-1])
            touches = (
                item.span.start_offset <= previous_end
                if merge_adjacent
                else item.span.start_offset < previous_end
            )
            if touches:
                clusters[-1].append(item)
            else:
                clusters.append([item])
        for cluster in clusters:
            first = min(row.span.start_offset for row in cluster)
            last = max(row.span.end_offset for row in cluster)
            # Text is canonical and all candidate strings were source-verified. For
            # overlaps, extend from the furthest-reaching candidate without joining
            # strings (which would repeat shared characters).
            by_start = sorted(cluster, key=lambda row: row.span.start_offset)
            text_parts: list[str] = []
            covered_end = first
            for row in by_start:
                offset = max(covered_end, row.span.start_offset)
                if offset < row.span.end_offset:
                    text_parts.append(
                        row.expanded_text[offset - row.span.start_offset :]
                    )
                    covered_end = row.span.end_offset
            text = "".join(text_parts)
            if len(text) != last - first:
                raise ContextSelectionError(
                    "invalid_assembled_context", "overlap assembly has a gap"
                )
            template = min(cluster, key=_span_order).span
            span = CanonicalReferenceSpan(
                document_id=template.document_id,
                revision_id=template.revision_id,
                source_id=template.source_id,
                section_id=template.section_id,
                start_offset=first,
                end_offset=last,
                text_sha256=hashlib.sha256(text.encode()).hexdigest(),
            )
            ordered_sources = sorted(cluster, key=_span_order)
            assembled.append(
                AssembledContextSpan(
                    span=span,
                    text=text,
                    child_ids=tuple(
                        dict.fromkeys(row.child.chunk_id for row in ordered_sources)
                    ),
                    source_span_ids=tuple(
                        dict.fromkeys(
                            row.expanded_span_identity
                            for row in ordered_sources
                            if row.expanded_span_identity
                        )
                    ),
                    source_ranks=tuple(
                        row.child.ranking_rank for row in ordered_sources
                    ),
                    evidence_ids=tuple(
                        dict.fromkeys(
                            row.original_child_evidence_id
                            for row in ordered_sources
                            if row.original_child_evidence_id
                        )
                    ),
                    span_fingerprint=span.text_sha256,
                    contributing_child_evidence_ids=tuple(
                        dict.fromkeys(
                            row.original_child_evidence_id
                            for row in ordered_sources
                            if row.original_child_evidence_id
                        )
                    ),
                    canonical_evidence_id=_assembled_evidence_id(span),
                )
            )
    assembled.sort(key=lambda item: (min(item.source_ranks), item.span.span_id))
    return assembled


def serialize_context(
    spans: Sequence[AssembledContextSpan], version: str = "source_header_v1"
) -> str:
    """Deterministic serialized representation counted by serialized budgets."""
    blocks = []
    for index, item in enumerate(spans, 1):
        if version == "source_header_v1":
            header = (
                f"[context {index}; source {item.span.source_id}; section {item.span.section_id}; "
                f"offsets {item.span.start_offset}:{item.span.end_offset}; evidence {','.join(item.evidence_ids)}]"
            )
        elif version == "source_header_v2":
            child_ids = item.contributing_child_evidence_ids or item.evidence_ids
            header = (
                f"[context {index}; source {item.span.source_id}; section {item.span.section_id}; "
                f"offsets {item.span.start_offset}:{item.span.end_offset}; "
                f"assembled_evidence {item.canonical_evidence_id or _assembled_evidence_id(item.span)}; "
                f"contributing_child_evidence {','.join(child_ids)}]"
            )
        else:
            raise ContextSelectionError(
                "unsupported_serialization", f"unsupported serializer {version}"
            )
        blocks.append(f"{header}\n{item.text}")
    return "\n\n".join(blocks)


def select_context(
    candidates: Sequence[ExpandedCanonicalContext],
    config: ContextSelectionConfig,
    canonical_resolver: CanonicalContextResolver | None = None,
) -> ContextSelectionResult:
    """Select and assemble canonical contexts without using evaluation labels."""
    started = perf_counter()
    ordered = list(candidates[: config.candidate_depth])
    if config.candidate_order == "ranked_input":
        ordered.sort(key=_span_order)
    if any(item.status != "succeeded" or item.span is None for item in ordered):
        return ContextSelectionResult(
            status="failed",
            failure_code="invalid_candidate",
            configuration=config,
            configuration_identity=config.configuration_identity,
            input_candidate_count=len(candidates),
            empty_context=True,
        )
    selected: list[ExpandedCanonicalContext] = []
    decisions: list[SelectionDecision] = []
    exact_ids: set[str] = set()
    for item in ordered:
        assert item.span is not None and item.expanded_text is not None
        span_id = item.span.span_id
        raw = len(item.expanded_text)
        if config.policy == "exact_dedupe" and span_id in exact_ids:
            proposed_duplicate = [*selected, item]
            exact_assembled = _assemble_exact(proposed_duplicate)
            exact_canonical_cost = sum(len(row.text) for row in exact_assembled)
            exact_cost = (
                exact_canonical_cost
                if config.budget_unit == "canonical_characters"
                else len(
                    serialize_context(exact_assembled, config.serialization_version)
                )
            )
            if exact_cost > config.budget:
                decisions.append(
                    _decision(
                        item,
                        "skipped",
                        "over_budget",
                        raw,
                        exact_canonical_cost,
                        0,
                        exact_cost,
                    )
                )
                continue
            selected.append(item)
            decisions.append(
                _decision(
                    item,
                    "selected",
                    "exact_duplicate",
                    raw,
                    exact_canonical_cost,
                    0,
                    exact_cost,
                )
            )
            continue
        proposed = [*selected, item]
        if config.policy in {"overlap_greedy", "child_preserving"}:
            assembled = _merge_intervals(proposed, config.merge_adjacent)
            content_cost = sum(len(row.text) for row in assembled)
            serialized = serialize_context(assembled, config.serialization_version)
            cost = (
                content_cost
                if config.budget_unit == "canonical_characters"
                else len(serialized)
            )
            current_assembled = _merge_intervals(selected, config.merge_adjacent)
            previous_cost = (
                sum(len(row.text) for row in current_assembled)
                if config.budget_unit == "canonical_characters"
                else len(
                    serialize_context(current_assembled, config.serialization_version)
                )
            )
            previous_content_cost = sum(len(row.text) for row in current_assembled)
            marginal = max(0, content_cost - previous_content_cost)
            if cost <= config.budget:
                selected.append(item)
                exact_ids.add(span_id)
                reason = "overlap_added_no_new_text" if marginal == 0 else "fits"
                decisions.append(
                    _decision(
                        item,
                        "selected",
                        reason,
                        raw,
                        previous_content_cost,
                        marginal,
                        cost,
                    )
                )
                continue
            if config.policy == "child_preserving":
                child_length = item.child_end_offset - item.child_start_offset
                remaining = max(0, config.budget - previous_cost)
                if child_length <= remaining:
                    # Keep the complete child, then spend remaining canonical budget
                    # on the candidate's already-requested surrounding span.
                    extra = remaining - child_length
                    if config.budget_unit == "serialized_characters":
                        before = after = 0
                    else:
                        before = min(
                            item.child_start_offset - item.span.start_offset,
                            extra // 2,
                        )
                        after = min(
                            item.span.end_offset - item.child_end_offset,
                            extra - before,
                        )
                        before += min(
                            item.child_start_offset - item.span.start_offset - before,
                            extra - before - after,
                        )
                    start = item.child_start_offset - before
                    end = item.child_end_offset + after
                    text = item.expanded_text[
                        start - item.span.start_offset : end - item.span.start_offset
                    ]
                    adapted_span = item.span.model_copy(
                        update={
                            "start_offset": start,
                            "end_offset": end,
                            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                        }
                    )
                    adapted = item.model_copy(
                        update={
                            "span": adapted_span,
                            "expanded_text": text,
                            "expanded_text_sha256": adapted_span.text_sha256,
                            "expanded_span_identity": adapted_span.span_id,
                            "strategy_applied": f"{item.strategy_applied}+budget_adapted",
                        }
                    )
                    adapted_assembled = _merge_intervals(
                        [*selected, adapted], config.merge_adjacent
                    )
                    adapted_cost = (
                        sum(len(row.text) for row in adapted_assembled)
                        if config.budget_unit == "canonical_characters"
                        else len(
                            serialize_context(
                                adapted_assembled, config.serialization_version
                            )
                        )
                    )
                    if adapted_cost <= config.budget:
                        selected.append(adapted)
                        exact_ids.add(adapted_span.span_id)
                        decisions.append(
                            _decision(
                                item,
                                "adapted",
                                "child_adapted_to_remaining_budget",
                                raw,
                                previous_content_cost,
                                len(text),
                                adapted_cost,
                                adapted_span.span_id,
                            )
                        )
                        continue
                decisions.append(
                    _decision(
                        item,
                        "skipped",
                        "child_does_not_fit",
                        raw,
                        previous_content_cost,
                        0,
                        previous_cost,
                    )
                )
                continue
            decisions.append(
                _decision(item, "skipped", "over_budget", raw, 0, marginal, cost)
            )
            continue

        proposed = [*selected, item]
        if config.policy == "exact_dedupe":
            proposed = _dedupe_exact(proposed)
        content_cost = sum(len(row.expanded_text or "") for row in proposed)
        if config.policy == "exact_dedupe":
            serialized_spans = _assemble_exact(proposed)
        else:
            serialized_spans = [
                _as_assembled(row)
                for row in proposed
                if row.span is not None and row.expanded_text is not None
            ]
        serialized_cost = len(
            serialize_context(serialized_spans, config.serialization_version)
        )
        previous_content_cost = sum(
            len(row.expanded_text or "")
            for row in (
                _dedupe_exact(selected) if config.policy == "exact_dedupe" else selected
            )
        )
        marginal_content_cost = max(0, content_cost - previous_content_cost)
        cost = (
            content_cost
            if config.budget_unit == "canonical_characters"
            else serialized_cost
        )
        if cost <= config.budget:
            selected.append(item)
            exact_ids.add(span_id)
            decisions.append(
                _decision(
                    item,
                    "selected",
                    "fits",
                    raw,
                    previous_content_cost,
                    marginal_content_cost,
                    cost,
                )
            )
        elif config.policy == "strict_prefix":
            decisions.append(
                _decision(
                    item,
                    "stopped",
                    "strict_prefix_stop",
                    raw,
                    previous_content_cost,
                    marginal_content_cost,
                    cost,
                )
            )
            break
        else:
            decisions.append(
                _decision(
                    item,
                    "skipped",
                    "over_budget",
                    raw,
                    previous_content_cost,
                    marginal_content_cost,
                    cost,
                )
            )

    if config.policy in {"overlap_greedy", "child_preserving"}:
        assembled = _merge_intervals(selected, config.merge_adjacent)
    else:
        assembled = (
            _assemble_exact(selected)
            if config.policy == "exact_dedupe"
            else [
                _as_assembled(item)
                for item in selected
                if item.span is not None and item.expanded_text is not None
            ]
        )
    if canonical_resolver is not None:
        assembled = _verify_and_register_assembled(
            assembled, selected, canonical_resolver
        )
    serialized = serialize_context(assembled, config.serialization_version)
    canonical_cost = sum(len(item.text) for item in assembled)
    final_cost = (
        canonical_cost
        if config.budget_unit == "canonical_characters"
        else len(serialized)
    )
    if final_cost > config.budget:
        raise ContextSelectionError(
            "budget_invariant_violation",
            f"constructed context cost {final_cost} exceeds budget {config.budget}",
        )
    raw_cost = sum(len(item.expanded_text or "") for item in selected)
    repeated_removed = max(0, raw_cost - canonical_cost)
    overlap_detected, fully_covered = _overlap_counts(selected)
    overlap_merged = (
        overlap_detected
        if config.policy in {"overlap_greedy", "child_preserving"}
        else 0
    )
    duplicate_counts = Counter(
        item.span.span_id for item in selected if item.span is not None
    )
    duplicate_encountered = sum(
        max(0, count - 1) for count in duplicate_counts.values()
    )
    assembled_duplicate_counts = Counter(item.span.span_id for item in assembled)
    duplicate_retained = sum(
        max(0, count - 1) for count in assembled_duplicate_counts.values()
    )
    duplicate_removed = max(0, duplicate_encountered - duplicate_retained)
    provenance_only = sum(
        decision.status == "selected"
        and decision.reason in {"exact_duplicate", "overlap_added_no_new_text"}
        for decision in decisions
    )
    return ContextSelectionResult(
        status="succeeded",
        configuration=config,
        configuration_identity=config.configuration_identity,
        input_candidate_count=len(candidates),
        selected_candidate_count=len(selected),
        selected_candidates=tuple(selected),
        assembled_spans=tuple(assembled),
        decisions=tuple(decisions),
        serialized_context=serialized,
        canonical_content_characters=canonical_cost,
        serialized_characters=len(serialized),
        budget_utilization=final_cost / config.budget if config.budget else 0.0,
        exact_duplicate_spans_encountered=duplicate_encountered,
        exact_duplicate_spans_retained=duplicate_retained,
        maximum_exact_span_copies=max(assembled_duplicate_counts.values(), default=1),
        exact_duplicate_spans_removed=duplicate_removed,
        overlap_detected_clusters=overlap_detected,
        overlapping_spans_merged=overlap_merged,
        fully_covered_spans=fully_covered,
        provenance_only_contributions=provenance_only,
        raw_candidate_characters=raw_cost,
        repeated_canonical_characters_removed=repeated_removed,
        empty_context=not assembled,
        timing_seconds={"selection_and_assembly": perf_counter() - started},
    )


def _verify_and_register_assembled(
    assembled: Sequence[AssembledContextSpan],
    selected: Sequence[ExpandedCanonicalContext],
    resolver: CanonicalContextResolver,
) -> list[AssembledContextSpan]:
    result = []
    for item in assembled:
        try:
            revision = resolver.get_revision(item.span.revision_id)
        except KeyError as error:
            raise ContextSelectionError(
                "missing_canonical_source", str(error)
            ) from error
        section = next(
            (
                row
                for row in revision.sections
                if row.section_id == item.span.section_id
            ),
            None,
        )
        if (
            section is None
            or not 0
            <= item.span.start_offset
            < item.span.end_offset
            <= len(section.text)
        ):
            raise ContextSelectionError(
                "invalid_assembled_context",
                "assembled span is outside its canonical section",
            )
        canonical_text = section.text[item.span.start_offset : item.span.end_offset]
        if (
            canonical_text != item.text
            or hashlib.sha256(canonical_text.encode()).hexdigest()
            != item.span_fingerprint
        ):
            raise ContextSelectionError(
                "fingerprint_mismatch",
                "assembled context differs from canonical source",
            )
        source = next(row for row in selected if row.child.chunk_id in item.child_ids)
        derived = source.model_copy(
            update={
                "span": item.span,
                "expanded_text": item.text,
                "expanded_text_sha256": item.span_fingerprint,
                "expanded_span_identity": item.span.span_id,
                "child_preserved": (
                    item.span.start_offset <= source.child_start_offset
                    and item.span.end_offset >= source.child_end_offset
                ),
            }
        )
        if not derived.child_preserved:
            raise ContextSelectionError(
                "invalid_assembled_context", "assembled span lost its source child"
            )
        evidence = evidence_for_expanded_span(derived, revision)
        result.append(
            item.model_copy(update={"canonical_evidence_id": evidence.evidence_id})
        )
    return result


def _dedupe_exact(
    candidates: Sequence[ExpandedCanonicalContext],
) -> list[ExpandedCanonicalContext]:
    result = []
    seen = set()
    for item in candidates:
        if item.expanded_span_identity not in seen:
            seen.add(item.expanded_span_identity)
            result.append(item)
    return result


def _assemble_exact(
    candidates: Sequence[ExpandedCanonicalContext],
) -> list[AssembledContextSpan]:
    """Deduplicate identical canonical spans while retaining every child source."""
    grouped: dict[str, list[ExpandedCanonicalContext]] = {}
    for item in candidates:
        if item.span is not None:
            grouped.setdefault(item.span.span_id, []).append(item)
    result = []
    for rows in grouped.values():
        ordered = sorted(rows, key=_span_order)
        first = ordered[0]
        result.append(
            AssembledContextSpan(
                span=first.span,
                text=first.expanded_text or "",
                child_ids=tuple(dict.fromkeys(row.child.chunk_id for row in ordered)),
                source_span_ids=tuple(
                    dict.fromkeys(
                        row.expanded_span_identity or row.span.span_id
                        for row in ordered
                    )
                ),
                source_ranks=tuple(row.child.ranking_rank for row in ordered),
                evidence_ids=tuple(
                    dict.fromkeys(
                        row.original_child_evidence_id
                        for row in ordered
                        if row.original_child_evidence_id
                    )
                ),
                span_fingerprint=first.span.text_sha256,
                contributing_child_evidence_ids=tuple(
                    dict.fromkeys(
                        row.original_child_evidence_id
                        for row in ordered
                        if row.original_child_evidence_id
                    )
                ),
                canonical_evidence_id=_assembled_evidence_id(first.span),
            )
        )
    result.sort(key=lambda row: (min(row.source_ranks), row.span.span_id))
    return result


def _as_assembled(item: ExpandedCanonicalContext) -> AssembledContextSpan:
    assert item.span is not None and item.expanded_text is not None
    return AssembledContextSpan(
        span=item.span,
        text=item.expanded_text,
        child_ids=(item.child.chunk_id,),
        source_span_ids=(item.expanded_span_identity or item.span.span_id,),
        source_ranks=(item.child.ranking_rank,),
        evidence_ids=(item.original_child_evidence_id,)
        if item.original_child_evidence_id
        else (),
        span_fingerprint=item.expanded_text_sha256 or item.span.text_sha256,
        contributing_child_evidence_ids=(item.original_child_evidence_id,)
        if item.original_child_evidence_id
        else (),
        canonical_evidence_id=_assembled_evidence_id(item.span),
    )


def _overlap_counts(
    candidates: Sequence[ExpandedCanonicalContext],
) -> tuple[int, int]:
    """Return partial-overlap clusters and nonidentical fully covered spans."""
    grouped: dict[tuple[str, str, str, str], set[tuple[int, int]]] = {}
    for item in candidates:
        if item.span is not None:
            grouped.setdefault(_key(item.span), set()).add(
                (item.span.start_offset, item.span.end_offset)
            )
    partial_clusters = 0
    fully_covered = 0
    for intervals in grouped.values():
        rows = sorted(intervals)
        has_partial = False
        for index, (start, end) in enumerate(rows):
            for other_start, other_end in rows[index + 1 :]:
                if max(start, other_start) >= min(end, other_end):
                    continue
                first_contains_second = start <= other_start and other_end <= end
                second_contains_first = other_start <= start and end <= other_end
                if first_contains_second or second_contains_first:
                    fully_covered += 1
                else:
                    has_partial = True
        partial_clusters += int(has_partial)
    return partial_clusters, fully_covered


def _decision(item, status, reason, raw, previous, marginal, resulting, adapted=None):
    return SelectionDecision(
        candidate_span_id=item.expanded_span_identity or "unknown",
        child_id=item.child.chunk_id,
        input_rank=item.child.ranking_rank,
        status=status,
        reason=reason,
        raw_candidate_characters=raw,
        previously_covered_characters=previous,
        marginal_canonical_characters=marginal,
        resulting_cost=resulting,
        adapted_span_id=adapted,
    )


def select_mmr(
    candidates: Sequence[ExpandedCanonicalContext],
    vectors: Mapping[str, ChildEmbeddingVector],
    config: MMRConfig,
) -> MMRSelectionResult:
    """MMR over child vectors; expansion text is never represented by those vectors."""
    started = perf_counter()
    pool = list(candidates[: config.candidate_depth])
    if not pool:
        return MMRSelectionResult(
            status="succeeded",
            configuration=config,
            configuration_identity=config.configuration_identity,
        )
    child_ids = [item.child.chunk_id for item in pool]
    if len(child_ids) != len(set(child_ids)):
        raise ContextSelectionError(
            "duplicate_candidate", "MMR candidate pool contains a repeated child ID"
        )
    for item in pool:
        vector = vectors.get(item.child.chunk_id)
        if vector is None:
            raise ContextSelectionError(
                "missing_vector", f"no stored child vector for {item.child.chunk_id}"
            )
        if vector.chunk_id != item.child.chunk_id:
            raise ContextSelectionError(
                "incompatible_vector",
                f"vector mapping key conflicts for {item.child.chunk_id}",
            )
        if (
            vector.embedding_space_id != config.embedding_space_id
            or vector.dimensions != config.dimensions
        ):
            raise ContextSelectionError(
                "incompatible_vector",
                f"incompatible child vector for {item.child.chunk_id}",
            )
        if item.child.retrieval_score is None or not math.isfinite(
            item.child.retrieval_score
        ):
            raise ContextSelectionError(
                "invalid_relevance",
                f"dense child score missing for {item.child.chunk_id}",
            )
    scores = np.asarray(
        [float(item.child.retrieval_score) for item in pool], dtype=np.float64
    )
    if config.relevance_transform == "dense_minmax_v1":
        low, high = float(scores.min()), float(scores.max())
        relevance = (
            np.ones_like(scores) if high == low else (scores - low) / (high - low)
        )
    else:
        relevance = 1.0 - np.arange(len(pool), dtype=np.float64) / max(1, len(pool) - 1)
    matrix = np.asarray(
        [vectors[item.child.chunk_id].values for item in pool], dtype=np.float64
    )
    norms = np.linalg.norm(matrix, axis=1)
    if not np.isfinite(matrix).all() or np.any(np.abs(norms - 1) > 1e-4):
        raise ContextSelectionError(
            "invalid_vector", "MMR child vectors must be finite and unit normalized"
        )
    chosen: list[int] = []
    mmr_values: list[float] = []
    max_similarities: list[float] = []
    while len(chosen) < min(config.selected_child_depth, len(pool)):
        best_index = None
        best_score = -math.inf
        best_similarity = 0.0
        for index, item in enumerate(pool):
            if index in chosen:
                continue
            max_similarity = max(
                (float(matrix[index] @ matrix[prior]) for prior in chosen), default=0.0
            )
            value = (
                float(relevance[index])
                if not chosen
                else config.lambda_relevance * float(relevance[index])
                - (1 - config.lambda_relevance) * max_similarity
            )
            if (
                best_index is None
                or value > best_score
                or (
                    value == best_score
                    and (item.child.ranking_rank, item.child.chunk_id)
                    < (
                        pool[best_index].child.ranking_rank,
                        pool[best_index].child.chunk_id,
                    )
                )
            ):
                best_index, best_score, best_similarity = index, value, max_similarity
        assert best_index is not None
        chosen.append(best_index)
        mmr_values.append(best_score)
        max_similarities.append(best_similarity)
    return MMRSelectionResult(
        status="succeeded",
        configuration=config,
        configuration_identity=config.configuration_identity,
        selected=tuple(pool[index] for index in chosen),
        mmr_scores=tuple(mmr_values),
        relevance_values=tuple(float(relevance[index]) for index in chosen),
        maximum_selected_similarity=tuple(max_similarities),
        timing_seconds={"mmr_selection": perf_counter() - started},
    )
