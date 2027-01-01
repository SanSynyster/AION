from __future__ import annotations

from hashlib import sha256

import pytest
from pydantic import ValidationError

from aion.evidence_ledger import EvidenceLedger
from aion.plan_executor import ResearchPlanExecutor
from aion.research_plans import (
    CorpusRetrievalInputs,
    ExecutableResearchPlan,
    ExecutableStep,
    OutputReference,
    RetrievalEvidenceInputs,
)
from aion.retrieval.actions import CorpusRetrievalActionHandlers
from aion.retrieval.chunking import chunk_revision, chunking_diagnostics
from aion.retrieval.corpus import (
    CanonicalDocument,
    ChunkingConfig,
    DocumentRevision,
    StoredSection,
    _digest,
)
from aion.retrieval.documents import SourceReference
from aion.retrieval.results import RetrievalRequest
from aion.retrieval.storage import SQLiteCorpusStore


def make_revision(texts: tuple[str, ...]) -> DocumentRevision:
    source = SourceReference(
        provider="chunk-fixture",
        provider_source_id="multi-section-v1",
        title="Synthetic deterministic chunk fixture",
        canonical_url="https://example.invalid/chunk-fixture",
    )
    return DocumentRevision.create(
        CanonicalDocument.from_source(source),
        tuple(
            StoredSection(
                section_id=f"section-{index}",
                section_type="document_text",
                text=text,
                heading=f"Heading {index}",
                page_start=index + 1,
                page_end=index + 1,
                source_location_url=source.canonical_url,
            )
            for index, text in enumerate(texts)
        ),
    )


def assert_exact_provenance(revision, config, chunks):
    section_by_id = {section.section_id: section for section in revision.sections}
    expected_config_id = _digest("cfg", config.model_dump(mode="json"))
    for chunk in chunks:
        section = section_by_id[chunk.section_id]
        assert chunk.revision_id == revision.revision_id
        assert chunk.document_id == revision.document_id
        assert chunk.chunking_config_id == expected_config_id
        assert chunk.text == section.text[chunk.start_offset : chunk.end_offset]
        assert 0 <= chunk.start_offset < chunk.end_offset <= len(section.text)
        assert chunk.text_sha256 == sha256(chunk.text.encode()).hexdigest()
        assert chunk.section_sha256 == section.text_sha256
        assert chunk.heading == section.heading
        assert chunk.page_start == section.page_start
        assert chunk.page_end == section.page_end
        assert chunk.source_location_url == section.source_location_url


def test_fixed_strategy_serialization_and_ids_remain_compatible():
    config = ChunkingConfig(max_characters=7, overlap_characters=0)
    assert config.model_dump(mode="json") == {
        "strategy": "fixed_characters_v1",
        "max_characters": 7,
        "overlap_characters": 0,
    }
    expected_config = _digest(
        "cfg",
        {
            "strategy": "fixed_characters_v1",
            "max_characters": 7,
            "overlap_characters": 0,
        },
    )
    revision = make_revision(("Alpha beta gamma delta.",))
    chunks = chunk_revision(revision, config)
    assert chunks[0].chunking_config_id == expected_config
    assert chunks == chunk_revision(revision, config)


def test_configuration_validation_and_behavior_identity():
    recursive = ChunkingConfig(
        strategy="recursive_characters_v1", max_characters=32, overlap_characters=4
    )
    same = ChunkingConfig.model_validate_json(recursive.model_dump_json())
    changed_order = recursive.model_copy(
        update={"separator_hierarchy": ("line", "paragraph", "sentence")}
    )
    structure = ChunkingConfig(strategy="structure_aware_v1", max_characters=32)
    assert recursive == same
    assert _digest("cfg", recursive.model_dump(mode="json")) == _digest(
        "cfg", same.model_dump(mode="json")
    )
    assert _digest("cfg", recursive.model_dump(mode="json")) != _digest(
        "cfg", changed_order.model_dump(mode="json")
    )
    assert _digest("cfg", structure.model_dump(mode="json")) != _digest(
        "cfg", recursive.model_dump(mode="json")
    )
    with pytest.raises(ValidationError):
        ChunkingConfig(max_characters=8, overlap_characters=8)
    with pytest.raises(ValidationError):
        ChunkingConfig(
            strategy="fixed_characters_v1", separator_hierarchy=("paragraph",)
        )
    with pytest.raises(ValidationError):
        ChunkingConfig(
            strategy="recursive_characters_v1",
            separator_hierarchy=("line", "line"),
        )


@pytest.mark.parametrize(
    "strategy",
    [
        "fixed_characters_v1",
        "recursive_characters_v1",
        "structure_aware_v1",
    ],
)
def test_strategies_preserve_coverage_offsets_and_unicode(strategy):
    text = (
        "  First paragraph, with café 🧪.\r\n\r\n"
        "Second line! Third sentence?\n\n"
        + "unbroken" * 17
        + "\n\nTrailing whitespace  \n"
    )
    revision = make_revision((text, "", "short"))
    config = ChunkingConfig(strategy=strategy, max_characters=31, overlap_characters=4)
    chunks = chunk_revision(revision, config)
    assert_exact_provenance(revision, config, chunks)
    assert all(len(chunk.text) <= config.max_characters for chunk in chunks)
    diagnostics = chunking_diagnostics(revision, config, chunks)
    assert diagnostics.coverage_gaps == 0
    assert diagnostics.unique_covered_characters == len(text) + len("short")
    assert diagnostics.maximum_chunk_characters <= config.max_characters
    assert diagnostics.chunk_count == len(chunks)
    assert diagnostics.total_chunk_characters >= diagnostics.unique_covered_characters
    assert (
        diagnostics.duplicate_character_volume == diagnostics.actual_overlap_characters
    )
    assert chunks == chunk_revision(revision, config)


def test_recursive_strategy_prefers_separator_hierarchy_and_reports_fallbacks():
    text = "Alpha. Beta. Gamma. Delta.\n\n" + "X" * 80 + "\r\nend."
    revision = make_revision((text,))
    config = ChunkingConfig(
        strategy="recursive_characters_v1", max_characters=24, overlap_characters=3
    )
    chunks = chunk_revision(revision, config)
    assert_exact_provenance(revision, config, chunks)
    assert all(len(chunk.text) <= 24 for chunk in chunks)
    diagnostics = chunking_diagnostics(revision, config, chunks)
    assert diagnostics.coverage_gaps == 0
    assert diagnostics.hard_boundary_fallbacks > 0
    assert diagnostics.actual_overlap_characters <= 3 * (len(chunks) - 1)


def test_repeated_paragraphs_keep_distinct_offsets_and_chunk_identities():
    text = "Repeated calibration.\n\n" * 3
    revision = make_revision((text,))
    config = ChunkingConfig(
        strategy="structure_aware_v1", max_characters=32, overlap_characters=0
    )
    first = chunk_revision(revision, config)
    second = chunk_revision(revision, config)
    assert first == second
    assert len({(chunk.start_offset, chunk.end_offset) for chunk in first}) == len(
        first
    )
    assert len({chunk.chunk_id for chunk in first}) == len(first)
    assert all(chunk.text == "Repeated calibration.\n\n" for chunk in first)


def test_structure_aware_packs_paragraph_blocks_and_is_distinct_from_recursive():
    text = "Alpha. Beta. Gamma. Delta.\n\nEpsilon. Zeta. Eta. Theta.\n\nIota. Kappa."
    revision = make_revision((text,))
    recursive = ChunkingConfig(
        strategy="recursive_characters_v1",
        max_characters=32,
        overlap_characters=0,
        separator_hierarchy=("sentence", "whitespace"),
    )
    structure = ChunkingConfig(
        strategy="structure_aware_v1", max_characters=32, overlap_characters=0
    )
    recursive_chunks = chunk_revision(revision, recursive)
    structure_chunks = chunk_revision(revision, structure)
    assert_exact_provenance(revision, recursive, recursive_chunks)
    assert_exact_provenance(revision, structure, structure_chunks)
    assert [chunk.text for chunk in recursive_chunks] != [
        chunk.text for chunk in structure_chunks
    ]
    diagnostics = chunking_diagnostics(revision, structure, structure_chunks)
    assert diagnostics.coverage_gaps == 0

    oversized = make_revision(("X" * 80 + "\n\nA final block.",))
    oversized_chunks = chunk_revision(oversized, structure)
    oversized_diagnostics = chunking_diagnostics(oversized, structure, oversized_chunks)
    assert oversized_diagnostics.structural_block_splits > 0


def test_structural_block_packing_can_legitimately_match_recursive_output():
    revision = make_revision(("Alpha.\n\nBeta.",))
    recursive = ChunkingConfig(
        strategy="recursive_characters_v1", max_characters=32, overlap_characters=0
    )
    structure = ChunkingConfig(
        strategy="structure_aware_v1", max_characters=32, overlap_characters=0
    )
    assert [
        (c.start_offset, c.end_offset) for c in chunk_revision(revision, recursive)
    ] == [(c.start_offset, c.end_offset) for c in chunk_revision(revision, structure)]


def test_default_recursive_and_structure_strategies_differ_on_overlap_boundary():
    revision = make_revision(("A" * 5 + "\n\n" + "B" * 13 + "\n\n" + "C" * 5,))
    recursive = ChunkingConfig(
        strategy="recursive_characters_v1", max_characters=20, overlap_characters=8
    )
    structure = ChunkingConfig(
        strategy="structure_aware_v1", max_characters=20, overlap_characters=8
    )
    recursive_ranges = [
        (chunk.start_offset, chunk.end_offset)
        for chunk in chunk_revision(revision, recursive)
    ]
    structure_ranges = [
        (chunk.start_offset, chunk.end_offset)
        for chunk in chunk_revision(revision, structure)
    ]
    assert recursive_ranges != structure_ranges
    structure_stats = chunking_diagnostics(
        revision, structure, chunk_revision(revision, structure)
    )
    assert structure_stats.actual_overlap_characters <= 8 * (
        structure_stats.chunk_count - 1
    )


def test_multiple_configurations_materialize_index_retrieve_and_register_evidence(
    tmp_path,
):
    store = SQLiteCorpusStore(tmp_path / "chunking.sqlite")
    collection = store.create_collection("chunking strategies")
    source = SourceReference(
        provider="chunk-fixture",
        provider_source_id="retrieval-v1",
        title="Synthetic calibration report",
        canonical_url="https://example.invalid/retrieval-v1",
    )
    text = (
        "Calibration overview.\n\n"
        "MTR-7 muon tracer calibration reduced chamber drift.\n\n"
        "A second calibration block repeats the MTR-7 muon tracer observation."
    )
    fixed = ChunkingConfig(max_characters=38, overlap_characters=0)
    revision, _, _ = store.ingest_revision(
        source,
        (
            StoredSection(
                section_id="methods",
                section_type="document_text",
                text=text,
                heading="Calibration",
                page_start=2,
                page_end=2,
            ),
        ),
        config=fixed,
    )
    store.add_revision_to_collection_if_absent(
        collection.collection_id, revision.document_id, revision.revision_id
    )
    recursive = ChunkingConfig(
        strategy="recursive_characters_v1", max_characters=38, overlap_characters=0
    )
    structure = ChunkingConfig(
        strategy="structure_aware_v1", max_characters=38, overlap_characters=0
    )
    fixed_generation = store.chunk_generation(
        store.index_configuration(fixed).chunking_configuration_id
    )
    recursive_id = store.index_configuration(recursive).chunking_configuration_id
    assert store.materialize_chunks(recursive)[0] > 0
    recursive_generation = store.chunk_generation(recursive_id)
    assert (
        store.chunk_generation(
            store.index_configuration(fixed).chunking_configuration_id
        )
        == fixed_generation
    )
    assert store.materialize_chunks(structure)[0] > 0
    assert store.chunk_generation(recursive_id) == recursive_generation
    assert store.materialize_chunks(recursive)[0] == 0

    ledger = EvidenceLedger("chunking-strategy-test")
    handlers = CorpusRetrievalActionHandlers(
        retriever=store, resolver=store, ledger=ledger
    )
    executor = ResearchPlanExecutor(handlers.handlers)
    descriptors = []
    selected_passages = []
    for strategy_index, config in enumerate((fixed, recursive, structure)):
        index_configuration = store.index_configuration(config)
        descriptor = store.build_index(index_configuration)
        descriptors.append(descriptor)
        result = store.retrieve(
            RetrievalRequest(
                query="MTR-7 muon tracer",
                collection_id=collection.collection_id,
                configuration_id=index_configuration.configuration_id,
                expected_index_identity=descriptor.index_identity,
            )
        )
        assert result.hits
        assert all(
            hit.chunk.chunking_config_id
            == index_configuration.chunking_configuration_id
            for hit in result.hits
        )
        selected = result.hits[0].chunk
        selected_passages.append(
            (
                f"canonical-revision:{selected.revision_id}",
                selected.section_id,
                selected.start_offset,
                selected.end_offset,
            )
        )
        plan = ExecutableResearchPlan(
            plan_id=f"strategy-evidence-{strategy_index}",
            objective="Register an exact synthetic passage.",
            steps=(
                ExecutableStep(
                    step_id="search",
                    action="retrieve_corpus",
                    description="Retrieve configured chunk candidates.",
                    inputs=CorpusRetrievalInputs(
                        query="MTR-7 muon tracer",
                        collection_id=collection.collection_id,
                        retrieval_configuration_id=index_configuration.configuration_id,
                        expected_index_identity=descriptor.index_identity,
                    ),
                    expected_output_type="corpus_retrieval_candidates",
                ),
                ExecutableStep(
                    step_id="select",
                    action="register_retrieval_evidence",
                    description="Select the first returned exact passage.",
                    inputs=RetrievalEvidenceInputs(
                        candidate_ids=(
                            OutputReference(
                                step_id="search",
                                output_type="corpus_retrieval_candidates",
                                selection="explicit_id",
                                selected_id=selected.chunk_id,
                            ),
                        )
                    ),
                    dependencies=("search",),
                    expected_output_type="registered_evidence_ids",
                ),
            ),
        )
        execution = executor.invoke(plan, run_id=f"chunking-{strategy_index}")
        assert execution.status == "completed"
        assert execution.step_results[1].status == "completed"

    assert (
        len({descriptor.configuration.configuration_id for descriptor in descriptors})
        == 3
    )
    assert len({descriptor.index_identity for descriptor in descriptors}) == 3
    ledger_passages = {
        (
            record.passage.content_version_id,
            record.passage.section_id,
            record.passage.start_offset,
            record.passage.end_offset,
        )
        for record in ledger.list_evidence()
    }
    assert ledger_passages == set(selected_passages)
    assert len(set(selected_passages)) == 2
    assert len(ledger.list_evidence()) == len(ledger_passages)
    assert all(record.text for record in ledger.list_evidence())
    assert recursive_id != store.index_configuration(fixed).chunking_configuration_id
