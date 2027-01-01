from __future__ import annotations

import hashlib

import numpy as np
import pytest
from test_context_expansion import child_ref, fixture

from aion.retrieval.context_expansion import (
    ContextExpansionConfig,
    evidence_for_expanded_span,
    expand_ranked_children,
)
from aion.retrieval.context_selection import (
    ChildEmbeddingVector,
    ContextSelectionConfig,
    ContextSelectionError,
    MMRConfig,
    select_context,
    select_mmr,
)


def _expanded(rank_order=(0, 1, 2, 3), scores=(1.0, 0.9, 0.8, 0.7)):
    resolver, _, chunks, _ = fixture()
    refs = []
    for rank, index in enumerate(rank_order, 1):
        refs.append(
            child_ref(chunks[index], rank).model_copy(
                update={"retrieval_score": scores[rank - 1]}
            )
        )
    result = expand_ranked_children(
        refs,
        resolver,
        ContextExpansionConfig(
            strategy="neighbours", neighbours_before=1, neighbours_after=1
        ),
    )
    return resolver, result.results


def test_strict_prefix_stops_but_skip_to_fit_continues():
    _, candidates = _expanded()
    strict = select_context(
        candidates,
        ContextSelectionConfig(policy="strict_prefix", budget=44, candidate_depth=4),
    )
    skip = select_context(
        candidates,
        ContextSelectionConfig(policy="skip_to_fit", budget=44, candidate_depth=4),
    )
    assert strict.decisions[1].reason == "strict_prefix_stop"
    assert len(strict.selected_candidates) == 1
    assert len(skip.selected_candidates) >= 1
    assert any(row.status == "skipped" for row in skip.decisions)


def test_overlap_assembly_uses_canonical_union_and_preserves_sources():
    resolver, candidates = _expanded()
    result = select_context(
        candidates[:2],
        ContextSelectionConfig(policy="overlap_greedy", budget=200, candidate_depth=2),
        canonical_resolver=resolver,
    )
    raw = sum(len(item.expanded_text) for item in candidates[:2])
    assert result.canonical_content_characters < raw
    assert result.repeated_canonical_characters_removed == (
        raw - result.canonical_content_characters
    )
    assert len(result.assembled_spans) == 1
    assert len(result.assembled_spans[0].child_ids) == 2
    assert result.serialized_characters == len(result.serialized_context)
    assembled = result.assembled_spans[0]
    revision = resolver.get_revision(assembled.span.revision_id)
    section = next(
        row for row in revision.sections if row.section_id == assembled.span.section_id
    )
    assert (
        section.text[assembled.span.start_offset : assembled.span.end_offset]
        == assembled.text
    )
    assert assembled.canonical_evidence_id
    assert assembled.canonical_evidence_id != candidates[0].original_child_evidence_id
    derived = candidates[0].model_copy(
        update={
            "span": assembled.span,
            "expanded_text": assembled.text,
            "expanded_text_sha256": assembled.span_fingerprint,
            "expanded_span_identity": assembled.span.span_id,
        }
    )
    assert (
        assembled.canonical_evidence_id
        == evidence_for_expanded_span(derived, revision).evidence_id
    )


def test_exact_deduplication_keeps_all_provenance_and_not_similar_text():
    _, candidates = _expanded()
    duplicate = candidates[0].model_copy(
        update={
            "child": candidates[1].child.model_copy(
                update={"chunk_id": "different-child", "ranking_rank": 2}
            ),
            "child_start_offset": candidates[0].child_start_offset,
            "child_end_offset": candidates[0].child_end_offset,
            "original_child_evidence_id": "ev:" + "b" * 64,
        }
    )
    result = select_context(
        (candidates[0], duplicate),
        ContextSelectionConfig(policy="exact_dedupe", budget=200, candidate_depth=2),
    )
    assert result.exact_duplicate_spans_removed == 1
    assert len(result.assembled_spans) == 1
    assert len(result.assembled_spans[0].child_ids) == 2
    assert len(result.assembled_spans[0].contributing_child_evidence_ids) <= 2


def test_child_preserving_adaptation_keeps_complete_child():
    _, candidates = _expanded()
    item = candidates[0]
    result = select_context(
        (item,),
        ContextSelectionConfig(
            policy="child_preserving",
            budget=item.child_end_offset - item.child_start_offset,
            candidate_depth=1,
        ),
    )
    assert result.selected_candidates
    selected = result.selected_candidates[0]
    assert selected.span.start_offset <= item.child_start_offset
    assert selected.span.end_offset >= item.child_end_offset
    assert (
        len(selected.expanded_text) <= item.child_end_offset - item.child_start_offset
    )


def test_serialized_budget_counts_headers_and_separators():
    _, candidates = _expanded()
    probe = select_context(
        candidates[:1],
        ContextSelectionConfig(
            policy="skip_to_fit",
            budget=10_000,
            budget_unit="serialized_characters",
            candidate_depth=1,
        ),
    )
    result = select_context(
        candidates[:1],
        ContextSelectionConfig(
            policy="skip_to_fit",
            budget=probe.serialized_characters,
            budget_unit="serialized_characters",
            candidate_depth=1,
        ),
    )
    assert result.serialized_characters == probe.serialized_characters
    assert result.canonical_content_characters <= result.serialized_characters


def test_serialized_budget_rejects_duplicate_when_provenance_header_does_not_fit():
    _, candidates = _expanded()
    duplicate = candidates[0].model_copy(
        update={
            "child": candidates[1].child.model_copy(
                update={"chunk_id": "distinct-child", "ranking_rank": 2}
            ),
            "child_start_offset": candidates[0].child_start_offset,
            "child_end_offset": candidates[0].child_end_offset,
            "original_child_evidence_id": "ev:" + "b" * 64,
        }
    )
    one = select_context(
        (candidates[0],),
        ContextSelectionConfig(
            policy="exact_dedupe",
            budget=10_000,
            budget_unit="serialized_characters",
            candidate_depth=1,
            serialization_version="source_header_v2",
        ),
    )
    two = select_context(
        (candidates[0], duplicate),
        ContextSelectionConfig(
            policy="exact_dedupe",
            budget=one.serialized_characters,
            budget_unit="serialized_characters",
            candidate_depth=2,
            serialization_version="source_header_v2",
        ),
    )
    assert two.serialized_characters == one.serialized_characters
    assert len(two.selected_candidates) == 1
    assert two.decisions[-1].reason == "over_budget"
    assert two.budget_utilization == 1.0


def test_serialized_budget_one_character_short_rejects_complete_item():
    _, candidates = _expanded()
    probe = select_context(
        candidates[:1],
        ContextSelectionConfig(
            policy="skip_to_fit",
            budget=10_000,
            budget_unit="serialized_characters",
            candidate_depth=1,
            serialization_version="source_header_v2",
        ),
    )
    short = select_context(
        candidates[:1],
        ContextSelectionConfig(
            policy="skip_to_fit",
            budget=probe.serialized_characters - 1,
            budget_unit="serialized_characters",
            candidate_depth=1,
            serialization_version="source_header_v2",
        ),
    )
    assert short.empty_context
    assert short.serialized_characters == 0
    assert short.budget_utilization == 0


def test_serialized_header_identifies_assembled_evidence_separately():
    _, candidates = _expanded()
    result = select_context(
        candidates[:1],
        ContextSelectionConfig(
            policy="strict_prefix",
            budget=10_000,
            candidate_depth=1,
            serialization_version="source_header_v2",
        ),
    )
    text = result.serialized_context
    assembled = result.assembled_spans[0]
    assert f"assembled_evidence {assembled.canonical_evidence_id}" in text
    assert "contributing_child_evidence " in text


def test_overlap_counters_do_not_mislabel_exact_duplicates_as_partial_merges():
    _, candidates = _expanded()
    duplicate = candidates[0].model_copy(
        update={
            "child": candidates[1].child.model_copy(
                update={"chunk_id": "duplicate-child", "ranking_rank": 2}
            )
        }
    )
    exact = select_context(
        (candidates[0], duplicate),
        ContextSelectionConfig(policy="exact_dedupe", budget=1000, candidate_depth=2),
    )
    assert exact.overlapping_spans_merged == 0
    assert exact.exact_duplicate_spans_removed == 1


@pytest.mark.parametrize(
    ("left", "right", "fully_covered", "overlap_detected"),
    [
        ((0, 15), (0, 63), 1, 0),  # equal-start containment
        ((0, 15), (5, 15), 1, 0),  # equal-end containment
        ((0, 20), (5, 15), 1, 0),  # strict containment
        ((0, 15), (0, 15), 0, 0),  # exact duplicate is separate accounting
        ((0, 15), (10, 25), 0, 1),  # partial overlap
        ((0, 10), (10, 20), 0, 0),  # adjacent, not overlapping
    ],
)
def test_interval_accounting_distinguishes_containment_and_partial_overlap(
    left, right, fully_covered, overlap_detected
):
    resolver, contexts = _expanded()
    revision = resolver.get_revision(contexts[0].span.revision_id)
    first_span = contexts[0].span.from_revision(revision, "abstract", *left)
    second_span = contexts[1].span.from_revision(revision, "abstract", *right)
    candidates = tuple(
        context.model_copy(
            update={
                "span": span,
                "expanded_text": next(
                    item.text
                    for item in revision.sections
                    if item.section_id == "abstract"
                )[span.start_offset : span.end_offset],
                "expanded_text_sha256": hashlib.sha256(
                    next(
                        item.text
                        for item in revision.sections
                        if item.section_id == "abstract"
                    )[span.start_offset : span.end_offset].encode()
                ).hexdigest(),
                "expanded_span_identity": span.span_id,
            }
        )
        for context, span in zip(contexts[:2], (first_span, second_span), strict=True)
    )
    result = select_context(
        candidates,
        ContextSelectionConfig(policy="overlap_greedy", budget=1000, candidate_depth=2),
    )
    assert result.fully_covered_spans == fully_covered
    assert result.overlap_detected_clusters == overlap_detected
    assert result.overlapping_spans_merged == overlap_detected


def test_skip_to_fit_reports_retained_exact_duplicates_not_merges():
    resolver, candidates = _expanded()
    duplicate = candidates[0].model_copy(
        update={"child": candidates[1].child.model_copy(update={"ranking_rank": 2})}
    )
    result = select_context(
        (candidates[0], duplicate),
        ContextSelectionConfig(policy="skip_to_fit", budget=1000, candidate_depth=2),
    )
    assert result.exact_duplicate_spans_encountered == 1
    assert result.exact_duplicate_spans_retained == 1
    assert result.exact_duplicate_spans_removed == 0
    assert result.overlapping_spans_merged == 0
    assert result.provenance_only_contributions == 0
    assert resolver is not None


def test_canonical_budget_mode_stays_within_budget_after_assembly():
    _, candidates = _expanded()
    result = select_context(
        candidates,
        ContextSelectionConfig(policy="overlap_greedy", budget=20, candidate_depth=4),
    )
    assert result.canonical_content_characters <= 20


def _vector(chunk_id, values):
    array = np.asarray(values, dtype=np.dtype("<f4"))
    array = np.asarray(array / np.linalg.norm(array.astype(np.float64)), dtype="<f4")
    return ChildEmbeddingVector(
        chunk_id=chunk_id,
        embedding_space_id="space:qwen",
        encoding_role="document",
        dimensions=len(array),
        vector_sha256=hashlib.sha256(array.tobytes()).hexdigest(),
        values=tuple(float(value) for value in array),
    )


def test_mmr_is_reproducible_and_lambda_one_is_relevance_order():
    _, candidates = _expanded()
    vectors = {
        candidates[0].child.chunk_id: _vector(candidates[0].child.chunk_id, [1, 0]),
        candidates[1].child.chunk_id: _vector(
            candidates[1].child.chunk_id, [0.99, 0.01]
        ),
        candidates[2].child.chunk_id: _vector(candidates[2].child.chunk_id, [0, 1]),
        candidates[3].child.chunk_id: _vector(candidates[3].child.chunk_id, [-1, 0]),
    }
    cfg = MMRConfig(
        lambda_relevance=1,
        candidate_depth=4,
        selected_child_depth=3,
        embedding_space_id="space:qwen",
        dimensions=2,
    )
    first = select_mmr(candidates, vectors, cfg)
    second = select_mmr(candidates, vectors, cfg)
    assert [item.child.chunk_id for item in first.selected] == [
        item.child.chunk_id for item in second.selected
    ]
    assert [item.child.chunk_id for item in first.selected] == [
        item.child.chunk_id for item in candidates[:3]
    ]


def test_mmr_reports_missing_and_incompatible_vectors():
    _, candidates = _expanded()
    config = MMRConfig(
        lambda_relevance=0.5,
        candidate_depth=2,
        selected_child_depth=1,
        embedding_space_id="space:qwen",
        dimensions=2,
    )
    with pytest.raises(ContextSelectionError, match="no stored child vector"):
        select_mmr(candidates, {}, config)
    vectors = {
        item.child.chunk_id: _vector(item.child.chunk_id, [1, 0])
        for item in candidates[:2]
    }
    with pytest.raises(ContextSelectionError, match="incompatible child vector"):
        select_mmr(
            candidates,
            vectors,
            config.model_copy(update={"embedding_space_id": "space:other"}),
        )


def test_mmr_constant_relevance_uses_deterministic_first_then_diversity():
    _, candidates = _expanded(scores=(0.5, 0.5, 0.5, 0.5))
    vectors = {
        candidates[0].child.chunk_id: _vector(candidates[0].child.chunk_id, [1, 0]),
        candidates[1].child.chunk_id: _vector(
            candidates[1].child.chunk_id, [0.99, 0.01]
        ),
        candidates[2].child.chunk_id: _vector(candidates[2].child.chunk_id, [0, 1]),
        candidates[3].child.chunk_id: _vector(candidates[3].child.chunk_id, [-1, 0]),
    }
    result = select_mmr(
        candidates,
        vectors,
        MMRConfig(
            lambda_relevance=0.0,
            candidate_depth=4,
            selected_child_depth=2,
            embedding_space_id="space:qwen",
            dimensions=2,
        ),
    )
    assert result.selected[0].child.chunk_id == candidates[0].child.chunk_id
    assert result.relevance_values == (1.0, 1.0)
    assert result.selected[1].child.chunk_id == candidates[3].child.chunk_id


def test_empty_selection_is_successful_and_identity_is_stable():
    cfg = ContextSelectionConfig(policy="overlap_greedy", budget=0, candidate_depth=5)
    result = select_context((), cfg)
    assert result.status == "succeeded"
    assert result.empty_context
    assert result.configuration_identity == cfg.configuration_identity
