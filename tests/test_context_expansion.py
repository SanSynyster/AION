from __future__ import annotations

import hashlib

import pytest

from aion.evaluation.context_expansion import (
    measure_expanded_context,
    measure_selected_context,
    strict_ranked_prefix,
)
from aion.evaluation.reference_spans import CanonicalReferenceSpan
from aion.evaluation.scifact_rationales import AlignedSciFactRationaleGroup
from aion.retrieval.context_expansion import (
    ContextChildReference,
    ContextExpansionConfig,
    evidence_for_expanded_span,
    expand_child,
    expand_ranked_children,
)
from aion.retrieval.corpus import (
    CanonicalDocument,
    ChunkingConfig,
    CorpusChunk,
    DocumentRevision,
    StoredSection,
)
from aion.retrieval.documents import SourceReference


class FixtureResolver:
    def __init__(self, revisions, chunks):
        self.revisions = {item.revision_id: item for item in revisions}
        self.chunks = {item.chunk_id: item for item in chunks}

    def get_revision(self, revision_id):
        if revision_id not in self.revisions:
            raise KeyError(f"missing_revision:{revision_id}")
        return self.revisions[revision_id]

    def get_chunk(self, chunk_id):
        if chunk_id not in self.chunks:
            raise KeyError(f"missing_chunk:{chunk_id}")
        return self.chunks[chunk_id]

    def list_chunks(self, revision_id, section_id, chunking_config_id):
        return tuple(
            item
            for item in self.chunks.values()
            if item.revision_id == revision_id
            and item.section_id == section_id
            and item.chunking_config_id == chunking_config_id
        )


def fixture():
    source = SourceReference(
        provider="fixture",
        provider_source_id="doc-a",
        title="Fixture source",
        canonical_url="https://example.test/doc-a",
    )
    document = CanonicalDocument.from_source(source)
    text = "αβγδ left shared middle child right end. Unicode 🧬 stays exact."
    sections = (
        StoredSection(section_id="abstract", section_type="abstract", text=text),
        StoredSection(
            section_id="methods",
            section_type="article_section",
            text="other section body",
        ),
    )
    revision = DocumentRevision.create(document, sections)
    config = ChunkingConfig(max_characters=16, overlap_characters=4)
    config_id = (
        "cfg:"
        + hashlib.sha256(
            __import__("json")
            .dumps(
                config.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
            )
            .encode()
        ).hexdigest()
    )
    section = sections[0]
    chunks = []
    for start, end in ((0, 15), (11, 30), (26, 40), (40, len(text))):
        chunk_text = text[start:end]
        chunk = CorpusChunk(
            chunk_id=CorpusChunk.identity(
                revision.revision_id,
                section.section_id,
                start,
                end,
                config_id,
                hashlib.sha256(chunk_text.encode()).hexdigest(),
            ),
            document_id=document.document_id,
            revision_id=revision.revision_id,
            section_id=section.section_id,
            section_type=section.section_type,
            start_offset=start,
            end_offset=end,
            text=chunk_text,
            text_sha256=hashlib.sha256(chunk_text.encode()).hexdigest(),
            source=source,
            section_sha256=hashlib.sha256(text.encode()).hexdigest(),
            chunking_config_id=config_id,
        )
        chunks.append(chunk)
    # A distinct immutable revision and a second logical document test isolation.
    other_revision = DocumentRevision.create(
        document,
        (
            StoredSection(
                section_id="abstract", section_type="abstract", text=text + " revised"
            ),
        ),
    )
    other_source = source.model_copy(update={"provider_source_id": "doc-b"})
    other_doc = CanonicalDocument.from_source(other_source)
    other_doc_revision = DocumentRevision.create(
        other_doc,
        (StoredSection(section_id="abstract", section_type="abstract", text=text),),
    )
    return (
        FixtureResolver((revision, other_revision, other_doc_revision), chunks),
        revision,
        chunks,
        text,
    )


def child_ref(chunk, rank=1):
    return ContextChildReference.from_chunk(
        chunk, rank, retrieval_configuration_id="didx:test"
    )


def test_child_only_preserves_exact_canonical_child_and_evidence_identity():
    resolver, revision, chunks, _ = fixture()
    child = chunks[1]
    expanded = expand_child(
        child_ref(child), resolver, ContextExpansionConfig(strategy="child_only")
    )
    assert expanded.status == "succeeded"
    assert expanded.expanded_text == child.text
    assert expanded.span.start_offset == child.start_offset
    assert expanded.span.end_offset == child.end_offset
    evidence = evidence_for_expanded_span(expanded, revision)
    assert evidence.evidence_id == expanded.original_child_evidence_id
    assert evidence.verify_text()
    assert evidence.presented_to_model is False


def test_neighbour_expansion_uses_canonical_order_and_does_not_duplicate_overlap():
    resolver, _, chunks, text = fixture()
    child = chunks[1]
    config = ContextExpansionConfig(
        strategy="neighbours", neighbours_before=1, neighbours_after=1
    )
    expanded = expand_child(child_ref(child), resolver, config)
    assert expanded.status == "succeeded"
    assert expanded.neighbouring_chunk_ids == (chunks[0].chunk_id, chunks[2].chunk_id)
    assert expanded.span.start_offset == chunks[0].start_offset
    assert expanded.span.end_offset == chunks[2].end_offset
    assert expanded.expanded_text == text[chunks[0].start_offset : chunks[2].end_offset]
    assert expanded.expanded_text.count("shared") == 1
    assert expanded.boundary.clipped_before is False


def test_neighbour_expansion_uses_max_end_for_nested_variable_size_neighbours():
    resolver, _, chunks, text = fixture()
    child = chunks[0]
    long_after = chunks[1]  # start 11, end 30
    nested_text = text[20:25]
    nested = CorpusChunk(
        chunk_id=CorpusChunk.identity(
            child.revision_id,
            child.section_id,
            20,
            25,
            child.chunking_config_id,
            hashlib.sha256(nested_text.encode()).hexdigest(),
        ),
        document_id=child.document_id,
        revision_id=child.revision_id,
        section_id=child.section_id,
        section_type=child.section_type,
        start_offset=20,
        end_offset=25,
        text=nested_text,
        text_sha256=hashlib.sha256(nested_text.encode()).hexdigest(),
        source=child.source,
        section_sha256=child.section_sha256,
        chunking_config_id=child.chunking_config_id,
    )
    resolver.chunks[nested.chunk_id] = nested
    expanded = expand_child(
        child_ref(child),
        resolver,
        ContextExpansionConfig(strategy="neighbours", neighbours_after=2),
    )
    assert expanded.neighbouring_chunk_ids == (long_after.chunk_id, nested.chunk_id)
    assert expanded.span.end_offset == long_after.end_offset


def test_neighbour_clipping_and_configuration_identity_are_explicit():
    resolver, _, chunks, _ = fixture()
    config = ContextExpansionConfig(
        strategy="neighbours", neighbours_before=2, neighbours_after=1
    )
    expanded = expand_child(child_ref(chunks[0]), resolver, config)
    assert expanded.status == "succeeded"
    assert expanded.boundary.clipped_before is True
    assert expanded.configuration_identity == config.configuration_identity
    assert (
        config.configuration_identity
        != ContextExpansionConfig(
            strategy="neighbours", neighbours_before=1, neighbours_after=1
        ).configuration_identity
    )


def test_bounded_parent_keeps_child_and_obeys_strict_limit_with_optional_boundary():
    resolver, _, chunks, _ = fixture()
    child = chunks[1]
    config = ContextExpansionConfig(strategy="bounded_parent", maximum_characters=24)
    expanded = expand_child(child_ref(child), resolver, config)
    assert expanded.status == "succeeded"
    assert len(expanded.expanded_text) <= 24
    assert (
        expanded.expanded_text[child.start_offset - expanded.span.start_offset :][
            : len(child.text)
        ]
        == child.text
    )
    boundary = expand_child(
        child_ref(child),
        resolver,
        ContextExpansionConfig(
            strategy="bounded_parent",
            maximum_characters=24,
            boundary_policy="whitespace_inward",
        ),
    )
    assert boundary.status == "succeeded"
    assert len(boundary.expanded_text) <= 24
    assert child.text in boundary.expanded_text


def test_whitespace_inward_aligns_both_outer_edges_and_keeps_child():
    resolver, _, chunks, _ = fixture()
    child = chunks[1]
    expanded = expand_child(
        child_ref(child),
        resolver,
        ContextExpansionConfig(
            strategy="bounded_parent",
            maximum_characters=40,
            boundary_policy="whitespace_inward",
        ),
    )
    assert expanded.status == "succeeded"
    assert expanded.expanded_text.startswith("left ")
    assert expanded.expanded_text.endswith(" ")
    assert child.text in expanded.expanded_text
    assert len(expanded.expanded_text) <= 40


def test_whitespace_inward_falls_back_when_added_edges_have_no_whitespace():
    resolver, _, chunks, _ = fixture()
    child = chunks[1]
    expanded = expand_child(
        child_ref(child),
        resolver,
        ContextExpansionConfig(
            strategy="bounded_parent",
            maximum_characters=22,
            boundary_policy="whitespace_inward",
        ),
    )
    assert expanded.status == "succeeded"
    assert child.text in expanded.expanded_text
    assert len(expanded.expanded_text) <= 22


def test_whitespace_inward_respects_section_edge_and_unicode_whitespace():
    resolver, revision, _chunks, text = fixture()
    unicode_text = "left\u2003middle\u2003right 🧬 end"
    unicode_revision = DocumentRevision.create(
        CanonicalDocument.from_source(revision.source),
        (
            StoredSection(
                section_id="abstract", section_type="abstract", text=unicode_text
            ),
        ),
    )
    unicode_config = ChunkingConfig(max_characters=10, overlap_characters=0)
    config_id = (
        "cfg:"
        + hashlib.sha256(
            __import__("json")
            .dumps(
                unicode_config.model_dump(mode="json"),
                sort_keys=True,
                separators=(",", ":"),
            )
            .encode()
        ).hexdigest()
    )
    start = unicode_text.index("middle")
    end = start + len("middle")
    chunk_text = unicode_text[start:end]
    chunk = CorpusChunk(
        chunk_id=CorpusChunk.identity(
            unicode_revision.revision_id,
            "abstract",
            start,
            end,
            config_id,
            hashlib.sha256(chunk_text.encode()).hexdigest(),
        ),
        document_id=revision.document_id,
        revision_id=unicode_revision.revision_id,
        section_id="abstract",
        section_type="abstract",
        start_offset=start,
        end_offset=end,
        text=chunk_text,
        text_sha256=hashlib.sha256(chunk_text.encode()).hexdigest(),
        source=revision.source,
        section_sha256=hashlib.sha256(unicode_text.encode()).hexdigest(),
        chunking_config_id=config_id,
    )
    resolver.revisions[unicode_revision.revision_id] = unicode_revision
    resolver.chunks[chunk.chunk_id] = chunk
    expanded = expand_child(
        child_ref(chunk),
        resolver,
        ContextExpansionConfig(
            strategy="bounded_parent",
            maximum_characters=18,
            boundary_policy="whitespace_inward",
        ),
    )
    assert expanded.status == "succeeded"
    assert expanded.expanded_text == "left\u2003middle\u2003right "
    assert expanded.expanded_text[start - expanded.span.start_offset :].startswith(
        chunk.text
    )
    assert len(expanded.expanded_text) <= 18
    assert text


def test_oversized_child_and_full_section_have_structured_outcomes():
    resolver, _, chunks, _ = fixture()
    oversized = expand_child(
        child_ref(chunks[-1]),
        resolver,
        ContextExpansionConfig(strategy="bounded_parent", maximum_characters=4),
    )
    assert oversized.status == "failed"
    assert oversized.failure_code == "child_exceeds_context_bound"
    full = expand_child(
        child_ref(chunks[0]),
        resolver,
        ContextExpansionConfig(strategy="full_section", maximum_characters=8),
    )
    assert full.status == "failed"
    assert full.failure_code == "section_exceeds_context_limit"
    fallback = expand_child(
        child_ref(chunks[0]),
        resolver,
        ContextExpansionConfig(
            strategy="full_section",
            maximum_characters=20,
            full_section_overflow="bounded_parent",
        ),
    )
    assert fallback.status == "succeeded"
    assert fallback.strategy_applied == "full_section_bounded_parent_fallback"
    assert len(fallback.expanded_text) <= 20


def test_exact_span_identity_is_independent_of_child_and_operation_identity():
    resolver, revision, chunks, _text = fixture()
    config = ContextExpansionConfig(strategy="bounded_parent", maximum_characters=30)
    left = expand_child(child_ref(chunks[1], 1), resolver, config)
    duplicate_config = (
        "cfg:"
        + hashlib.sha256(
            __import__("json")
            .dumps(
                ChunkingConfig(max_characters=17, overlap_characters=3).model_dump(
                    mode="json"
                ),
                sort_keys=True,
                separators=(",", ":"),
            )
            .encode()
        ).hexdigest()
    )
    duplicate = chunks[1].model_copy(
        update={
            "chunking_config_id": duplicate_config,
            "chunk_id": CorpusChunk.identity(
                revision.revision_id,
                chunks[1].section_id,
                chunks[1].start_offset,
                chunks[1].end_offset,
                duplicate_config,
                chunks[1].text_sha256,
            ),
        }
    )
    resolver.chunks[duplicate.chunk_id] = duplicate
    right = expand_child(child_ref(duplicate, 2), resolver, config)
    assert left.status == right.status == "succeeded"
    assert left.expanded_span_identity == right.expanded_span_identity
    assert left.expansion_operation_identity != right.expansion_operation_identity


def test_batch_reports_exact_duplicates_overlap_and_empty_success():
    resolver, _, chunks, _ = fixture()
    config = ContextExpansionConfig(strategy="bounded_parent", maximum_characters=20)
    batch = expand_ranked_children(
        (child_ref(chunks[0]), child_ref(chunks[0], 2)), resolver, config
    )
    assert batch.status == "succeeded"
    assert batch.diagnostics.exact_duplicate_spans == 1
    assert (
        batch.diagnostics.unique_canonical_characters
        < batch.diagnostics.raw_context_characters
    )
    empty = expand_ranked_children((), resolver, config)
    assert empty.status == "succeeded"
    assert empty.diagnostics.input_children == 0


def test_provenance_conflict_and_missing_chunk_are_not_silently_resolved():
    resolver, _, chunks, _ = fixture()
    conflict = child_ref(chunks[0]).model_copy(
        update={"revision_id": "rev:" + "0" * 64}
    )
    outcome = expand_child(
        conflict, resolver, ContextExpansionConfig(strategy="child_only")
    )
    assert outcome.status == "failed"
    assert outcome.failure_code == "child_provenance_mismatch"
    missing = child_ref(chunks[0]).model_copy(update={"chunk_id": "chk:" + "0" * 64})
    outcome = expand_child(
        missing, resolver, ContextExpansionConfig(strategy="child_only")
    )
    assert outcome.status == "failed"
    assert outcome.failure_code == "missing_canonical_chunk"


def test_rationale_span_metrics_and_strict_ranked_budget():
    resolver, revision, chunks, _ = fixture()
    child = chunks[1]
    expanded = expand_child(
        child_ref(child),
        resolver,
        ContextExpansionConfig(
            strategy="neighbours", neighbours_before=1, neighbours_after=1
        ),
    )
    sentence_start = child.start_offset + 1
    sentence_end = child.start_offset + 8
    group = AlignedSciFactRationaleGroup(
        group_id="g1",
        query_id="q1",
        source_document_id="1",
        label="SUPPORT",
        sentence_indices=(0,),
        spans=(
            CanonicalReferenceSpan.from_revision(
                revision, child.section_id, sentence_start, sentence_end
            ),
        ),
    )
    metrics = measure_expanded_context((expanded,), (group,))
    assert metrics.rationale_group_recovery == 1.0
    assert metrics.unique_canonical_characters == len(expanded.expanded_text)
    assert strict_ranked_prefix((expanded,), len(expanded.expanded_text) - 1) == ()


@pytest.mark.parametrize("policy", ["strict_prefix", "skip_to_fit"])
def test_selected_metrics_use_interval_union_for_retained_exact_duplicates(policy):
    from aion.retrieval.context_selection import ContextSelectionConfig, select_context

    resolver, revision, chunks, _ = fixture()
    child = chunks[1]
    first = expand_child(
        child_ref(child, 1), resolver, ContextExpansionConfig(strategy="child_only")
    )
    duplicate_child = child.model_copy(
        update={"chunk_id": child.chunk_id + ":distinct", "ranking_rank": 2}
    )
    duplicate = first.model_copy(
        update={
            "child": child_ref(duplicate_child, 2),
            "expansion_operation_identity": first.expansion_operation_identity + ":2",
        }
    )
    group = AlignedSciFactRationaleGroup(
        group_id="g-duplicate",
        query_id="q-duplicate",
        source_document_id="1",
        label="SUPPORT",
        sentence_indices=(0,),
        spans=(
            CanonicalReferenceSpan.from_revision(
                revision, child.section_id, child.start_offset, child.end_offset
            ),
        ),
    )
    selected = select_context(
        (first, duplicate),
        ContextSelectionConfig(
            policy=policy,
            budget=10_000,
            candidate_depth=2,
            serialization_version="source_header_v2",
        ),
    )
    metrics = measure_selected_context(selected, (group,))
    expansion_metrics = measure_expanded_context((first, duplicate), (group,))
    assert metrics.rationale_group_recovery == 1.0
    assert metrics.raw_context_characters == 2 * len(child.text)
    assert metrics.assembled_canonical_characters == 2 * len(child.text)
    assert metrics.unique_canonical_characters == len(child.text)
    assert metrics.context_precision == 1.0
    assert metrics.assembled_character_precision == 0.5
    assert metrics.repeated_characters_retained_in_assembly == len(child.text)
    assert (
        metrics.unique_canonical_characters
        == expansion_metrics.unique_canonical_characters
    )
    assert (
        metrics.rationale_group_recovery == expansion_metrics.rationale_group_recovery
    )
    assert metrics.context_precision == expansion_metrics.context_precision
    assert metrics.redundancy == expansion_metrics.redundancy


def test_unique_coverage_isolated_by_document_revision_section_and_unicode_offsets():
    resolver, revision, chunks, text = fixture()
    base = expand_child(
        child_ref(chunks[0]), resolver, ContextExpansionConfig(strategy="child_only")
    )
    start, end = chunks[0].start_offset, chunks[0].end_offset
    same_text_other_doc = next(
        item
        for item in resolver.revisions.values()
        if item.document_id != revision.document_id
    )
    same_text_other_revision = next(
        item
        for item in resolver.revisions.values()
        if item.document_id == revision.document_id
        and item.revision_id != revision.revision_id
    )
    repeated_section_revision = DocumentRevision.create(
        CanonicalDocument.from_source(revision.source),
        (
            StoredSection(section_id="abstract", section_type="abstract", text=text),
            StoredSection(
                section_id="methods", section_type="article_section", text=text
            ),
        ),
    )
    variants = [base]
    for other_revision, section_id in (
        (same_text_other_doc, "abstract"),
        (same_text_other_revision, "abstract"),
        (repeated_section_revision, "methods"),
    ):
        source_text = next(
            s.text for s in other_revision.sections if s.section_id == section_id
        )
        child_text = source_text[start:end]
        span = CanonicalReferenceSpan.from_revision(
            other_revision, section_id, start, end
        )
        variants.append(
            base.model_copy(
                update={
                    "span": span,
                    "expanded_text": child_text,
                    "expanded_text_sha256": hashlib.sha256(
                        child_text.encode()
                    ).hexdigest(),
                    "expanded_span_identity": span.span_id,
                }
            )
        )
    unicode_text = "α 🧬 beta"
    unicode_section = StoredSection(
        section_id="unicode", section_type="abstract", text=unicode_text
    )
    unicode_revision = DocumentRevision.create(
        CanonicalDocument.from_source(revision.source), (unicode_section,)
    )
    unicode_span = CanonicalReferenceSpan.from_revision(
        unicode_revision, "unicode", 0, len(unicode_text)
    )
    variants.append(
        base.model_copy(
            update={
                "span": unicode_span,
                "expanded_text": unicode_text,
                "expanded_text_sha256": hashlib.sha256(
                    unicode_text.encode()
                ).hexdigest(),
                "expanded_span_identity": unicode_span.span_id,
            }
        )
    )
    duplicate_retained = measure_expanded_context(tuple(variants), ())
    assert duplicate_retained.unique_canonical_characters == sum(
        len(item.expanded_text) for item in variants
    )
    assert duplicate_retained.rationale_group_recovery is None
    assert duplicate_retained.context_precision is None


def test_partial_overlap_and_disjoint_intervals_have_exact_union_coverage():
    resolver, revision, chunks, text = fixture()
    base = expand_child(
        child_ref(chunks[0]), resolver, ContextExpansionConfig(strategy="child_only")
    )
    spans = []
    for start, end in ((0, 10), (5, 15), (25, 30), (5, 15)):
        span = CanonicalReferenceSpan.from_revision(revision, "abstract", start, end)
        fragment = text[start:end]
        spans.append(
            base.model_copy(
                update={
                    "span": span,
                    "expanded_text": fragment,
                    "expanded_text_sha256": hashlib.sha256(
                        fragment.encode()
                    ).hexdigest(),
                    "expanded_span_identity": span.span_id,
                }
            )
        )
    metrics = measure_expanded_context(tuple(spans), ())
    assert metrics.unique_canonical_characters == 20
    assert metrics.raw_context_characters == 35
    assert metrics.redundancy == pytest.approx(15 / 35)
    from aion.retrieval.context_selection import ContextSelectionConfig, select_context

    selected = select_context(
        tuple(spans),
        ContextSelectionConfig(policy="exact_dedupe", budget=100, candidate_depth=4),
    )
    selected_metrics = measure_selected_context(selected, ())
    assert selected.exact_duplicate_spans_removed == 1
    assert selected_metrics.assembled_canonical_characters == 25
    assert selected_metrics.unique_canonical_characters == 20
    assert selected_metrics.repeated_characters_retained_in_assembly == 5


def test_unavailable_judgments_remain_undefined_for_precision():
    from aion.retrieval.context_selection import ContextSelectionConfig, select_context

    resolver, _, chunks, _ = fixture()
    expanded = expand_child(
        child_ref(chunks[0]), resolver, ContextExpansionConfig(strategy="child_only")
    )
    selected = select_context(
        (expanded,),
        ContextSelectionConfig(policy="strict_prefix", budget=100, candidate_depth=1),
    )
    metrics = measure_selected_context(selected, ())
    assert metrics.rationale_group_recovery is None
    assert metrics.context_precision is None
    empty = select_context(
        (),
        ContextSelectionConfig(policy="strict_prefix", budget=100, candidate_depth=1),
    )
    empty_metrics = measure_selected_context(empty, ())
    assert empty_metrics.unique_canonical_characters == 0
    assert empty_metrics.context_precision is None


def test_configuration_rejects_invalid_strategy_parameters():
    with pytest.raises(ValueError):
        ContextExpansionConfig(strategy="neighbours")
    with pytest.raises(ValueError):
        ContextExpansionConfig(strategy="bounded_parent")
