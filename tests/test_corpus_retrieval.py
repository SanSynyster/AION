from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from aion.evidence import make_passage_reference
from aion.retrieval.chunking import chunk_revision
from aion.retrieval.corpus import (
    CanonicalDocument,
    ChunkingConfig,
    DocumentRevision,
    StoredSection,
)
from aion.retrieval.documents import ContentSection, InspectedSource, SourceReference
from aion.retrieval.results import RetrievalRequest
from aion.retrieval.storage import (
    CorpusNotFoundError,
    LexicalIndexError,
    SQLiteCorpusStore,
    literal_query_terms,
)


def source(
    identifier: str = "S1", title: str = "Muon tracing study"
) -> SourceReference:
    return SourceReference(
        provider="openalex",
        provider_source_id=identifier,
        title=title,
        canonical_url=f"https://example.invalid/{identifier}",
    )


def section(text: str, section_id: str = "methods") -> ContentSection:
    return ContentSection(
        section_id=section_id,
        section_type="article_section",
        text=text,
        heading="Methods",
        page_start=2,
        page_end=2,
        source_location_url="https://example.invalid/paper",
    )


def test_identities_are_stable_content_sensitive_and_source_scoped():
    doc = CanonicalDocument.from_source(source())
    same = CanonicalDocument.from_source(source(title="Changed title"))
    assert doc.document_id == same.document_id
    rev = DocumentRevision.create(
        doc, (StoredSection.from_content_section(section("Muon tracer signal")),)
    )
    same_content = DocumentRevision.create(
        doc, (StoredSection.from_content_section(section("Muon tracer signal")),)
    )
    changed = DocumentRevision.create(
        doc,
        (StoredSection.from_content_section(section("Muon tracer signal updated")),),
    )
    assert rev.revision_id == same_content.revision_id
    assert rev.revision_id != changed.revision_id
    other = DocumentRevision.create(
        CanonicalDocument.from_source(source("S2")), rev.sections
    )
    assert other.revision_id != rev.revision_id
    chunks = chunk_revision(rev, ChunkingConfig(max_characters=7))
    assert tuple(c.chunk_id for c in chunks) == tuple(
        c.chunk_id for c in chunk_revision(rev, ChunkingConfig(max_characters=7))
    )
    assert (
        chunks[0].chunk_id
        != chunk_revision(rev, ChunkingConfig(max_characters=8))[0].chunk_id
    )


def test_chunking_preserves_exact_substrings_offsets_sections_and_overlap():
    revision = DocumentRevision.create(
        CanonicalDocument.from_source(source()),
        (
            StoredSection.from_content_section(section("abcdefghij", "one")),
            StoredSection.from_content_section(section("klm", "two")),
            StoredSection(section_id="empty", section_type="document_text", text=""),
        ),
    )
    chunks = chunk_revision(
        revision, ChunkingConfig(max_characters=5, overlap_characters=2)
    )
    assert [(c.section_id, c.start_offset, c.end_offset, c.text) for c in chunks] == [
        ("one", 0, 5, "abcde"),
        ("one", 3, 8, "defgh"),
        ("one", 6, 10, "ghij"),
        ("two", 0, 3, "klm"),
    ]
    assert all(
        revision.sections[0].text[c.start_offset : c.end_offset] == c.text
        for c in chunks
        if c.section_id == "one"
    )
    assert chunks[-1].section_id == "two"
    with pytest.raises(ValidationError):
        ChunkingConfig(max_characters=5, overlap_characters=5)


def test_storage_revisions_membership_reopen_and_integrity(tmp_path: Path):
    db = tmp_path / "corpus.sqlite"
    store = SQLiteCorpusStore(db)
    collection = store.create_collection("fictional-muon-study")
    rev1 = store.ingest(
        collection.collection_id,
        source(),
        (section("Muon tracer signal measured at dawn."),),
        ChunkingConfig(max_characters=100),
    )
    assert (
        store.ingest(
            collection.collection_id,
            source(),
            (section("Muon tracer signal measured at dawn."),),
            ChunkingConfig(max_characters=100),
        ).revision_id
        == rev1.revision_id
    )
    with pytest.raises(ValueError, match="different immutable revision"):
        store.ingest(
            collection.collection_id,
            source(),
            (section("Muon tracer signal measured at dusk."),),
            ChunkingConfig(max_characters=100),
        )
    # Ingest into a second collection, then explicitly select the revision in the first.
    second = store.create_collection("revision-staging")
    stored_rev2 = store.ingest(
        second.collection_id,
        source(),
        (section("Muon tracer signal measured at dusk."),),
        ChunkingConfig(max_characters=100),
    )
    store.add_revision_to_collection(
        collection.collection_id, stored_rev2.document_id, stored_rev2.revision_id
    )
    assert {
        c.revision_id for c in store.list_collection_chunks(collection.collection_id)
    } == {stored_rev2.revision_id}
    chunk = store.list_collection_chunks(collection.collection_id)[0]
    assert (
        store.get_chunk(chunk.chunk_id).text == "Muon tracer signal measured at dusk."
    )
    with pytest.raises(CorpusNotFoundError):
        store.get_chunk("chk:" + "0" * 64)
    with pytest.raises(CorpusNotFoundError):
        store.get_revision("rev:" + "0" * 64)
    with pytest.raises(CorpusNotFoundError):
        store.get_collection("col:" + "0" * 64)
    store.close()
    reopened = SQLiteCorpusStore(db)
    assert reopened.get_revision(rev1.revision_id).sections[0].text.endswith("dawn.")
    assert (
        reopened.get_revision(stored_rev2.revision_id).revision_id
        == stored_rev2.revision_id
    )
    reopened.close()


def test_fts_retrieval_order_collection_isolation_literal_queries_and_rebuild(
    tmp_path: Path,
):
    store = SQLiteCorpusStore(tmp_path / "search.sqlite")
    a = store.create_collection("A")
    b = store.create_collection("B")
    store.ingest(
        a.collection_id,
        source("A1"),
        (
            section(
                "Muon tracer muon tracer records the exact MTR-7 detector response."
            ),
        ),
    )
    store.ingest(
        a.collection_id,
        source("A2"),
        (section("Muon calibration records a control chamber response."),),
    )
    store.ingest(
        b.collection_id,
        source("B1"),
        (section("Muon tracer records an unrelated source."),),
    )
    identity = store.build_lexical_index()
    result = store.retrieve(
        RetrievalRequest(query='"MTR-7" OR *', collection_id=a.collection_id, top_k=10)
    )
    assert result.query_terms == ("MTR", "7", "OR")
    assert result.hits == ()  # OR and * are literal terms, never FTS operators.
    result = store.retrieve(
        RetrievalRequest(query='"MTR-7"', collection_id=a.collection_id, top_k=10)
    )
    assert [h.rank for h in result.hits] == [1]
    assert result.hits[0].chunk.source.provider_source_id == "A1"
    assert result.hits[0].score < 0
    assert result.hits[0].score_semantics == "sqlite_fts5_bm25_lower_is_better"
    assert (
        store.retrieve(
            RetrievalRequest(query="nonexistent", collection_id=a.collection_id)
        ).hits
        == ()
    )
    assert (
        store.retrieve(
            RetrievalRequest(query="!!!", collection_id=a.collection_id)
        ).query_terms
        == ()
    )
    with pytest.raises(ValidationError):
        RetrievalRequest(query="  ", collection_id=a.collection_id)
    assert all(
        hit.chunk.source.provider_source_id != "B1"
        for hit in store.retrieve(
            RetrievalRequest(query="muon", collection_id=a.collection_id, top_k=10)
        ).hits
    )
    limited = store.retrieve(
        RetrievalRequest(query="muon", collection_id=a.collection_id, top_k=1)
    )
    assert len(limited.hits) == 1
    assert limited.candidate_count == 2
    store.ingest(
        a.collection_id, source("A3"), (section("A newly ingested muon passage."),)
    )
    with pytest.raises(LexicalIndexError, match="stale"):
        store.retrieve(RetrievalRequest(query="muon", collection_id=a.collection_id))
    rebuilt = store.build_lexical_index()
    assert rebuilt != identity
    assert store.build_lexical_index() == rebuilt
    store.close()
    reopened = SQLiteCorpusStore(tmp_path / "search.sqlite")
    assert reopened.retrieve(
        RetrievalRequest(query="muon", collection_id=a.collection_id)
    ).hits
    reopened.close()


def test_hit_is_compatible_with_existing_evidence_reference():
    store = SQLiteCorpusStore(":memory:")
    collection = store.create_collection("evidence-compat")
    original = section("The muon tracer reduced drift by 12 percent.")
    store.ingest(collection.collection_id, source(), (original,))
    store.build_lexical_index()
    hit = store.retrieve(
        RetrievalRequest(query="muon tracer", collection_id=collection.collection_id)
    ).hits[0]
    assert hit.chunk.text == original.text
    inspected = InspectedSource(
        source=hit.chunk.source,
        retrieval_method="manual_entry",
        content_availability="partial_document_content",
        document_content_complete=False,
        sections=(
            ContentSection(
                section_id=hit.chunk.section_id,
                section_type=hit.chunk.section_type,
                text=original.text,
                heading=hit.chunk.heading,
                page_start=hit.chunk.page_start,
                page_end=hit.chunk.page_end,
                source_location_url=hit.chunk.source_location_url,
            ),
        ),
    )
    passage = make_passage_reference(
        inspected, inspected.sections[0], hit.chunk.start_offset, hit.chunk.end_offset
    )
    assert passage.source_id == "openalex:S1"
    assert passage.content_version_id == f"section-sha256:{hit.chunk.section_sha256}"
    assert passage.passage_sha256 == hit.chunk.text_sha256
    store.close()


def test_literal_query_tokenization_policy():
    assert literal_query_terms('"MTR-7" OR (drift_rate)') == (
        "MTR",
        "7",
        "OR",
        "drift",
        "rate",
    )


def test_revision_identity_ignores_ingestion_time_but_tracks_source_metadata():
    doc = CanonicalDocument.from_source(source())
    sections = (StoredSection.from_content_section(section("Muon signal.")),)
    first = DocumentRevision.create(doc, sections)
    second = DocumentRevision.create(doc, sections)
    renamed = DocumentRevision.create(
        CanonicalDocument.from_source(source(title="Renamed study")), sections
    )
    assert first.revision_id == second.revision_id
    assert first.revision_id != renamed.revision_id
