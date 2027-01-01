import sqlite3
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from aion.retrieval.chunking import chunk_revision
from aion.retrieval.corpus import (
    CanonicalDocument,
    CanonicalizationProfile,
    ChunkingConfig,
    DocumentRevision,
    StoredSection,
)
from aion.retrieval.documents import ContentSection, SourceReference
from aion.retrieval.ingestion import CanonicalIngestionService
from aion.retrieval.storage import SQLiteCorpusStore


def source(title="Original title", *, retracted=False, oa=True):
    return SourceReference(
        provider="fixture",
        provider_source_id="doc-1",
        title=title,
        canonical_url="https://example.invalid/doc-1",
        is_retracted=retracted,
        open_access={"is_oa": oa},
    )


def test_v2_content_identity_and_metadata_snapshots(tmp_path):
    store = SQLiteCorpusStore(tmp_path / "corpus.sqlite")
    text = (
        ContentSection(
            section_id="body",
            section_type="document_text",
            text="Exact canonical text.",
        ),
    )
    first, meta1, _ = store.ingest_revision(
        source(),
        text,
        observed_at=datetime(2025, 1, 1, tzinfo=UTC),
        provider_revision_id="r1",
    )
    same, meta1_again, _ = store.ingest_revision(
        source(),
        text,
        observed_at=datetime(2025, 2, 1, tzinfo=UTC),
        provider_revision_id="r2",
    )
    title_update, meta2, _ = store.ingest_revision(
        source("Changed title", retracted=True, oa=False), text
    )
    changed, _, _ = store.ingest_revision(
        source("Changed title", retracted=True, oa=False),
        (text[0].model_copy(update={"text": "Changed canonical text."}),),
    )
    assert first.identity_version == 2
    assert same.revision_id == first.revision_id == title_update.revision_id
    assert meta1.metadata_snapshot_id == meta1_again.metadata_snapshot_id
    assert meta2.metadata_snapshot_id != meta1.metadata_snapshot_id
    assert changed.revision_id != first.revision_id
    assert (
        store.get_metadata_snapshot(meta1.metadata_snapshot_id).source.title
        == "Original title"
    )


def test_collection_independent_ingestion_and_compare_swap(tmp_path):
    store = SQLiteCorpusStore(tmp_path / "corpus.sqlite")
    source_ref = source()
    first, _, _ = store.ingest_revision(
        source_ref,
        (
            ContentSection(
                section_id="body", section_type="document_text", text="first revision"
            ),
        ),
    )
    second, _, _ = store.ingest_revision(
        source_ref,
        (
            ContentSection(
                section_id="body", section_type="document_text", text="second revision"
            ),
        ),
    )
    a = store.create_collection("a")
    b = store.create_collection("b")
    store.add_revision_to_collection_if_absent(
        a.collection_id, first.document_id, first.revision_id
    )
    store.add_revision_to_collection_if_absent(
        b.collection_id, first.document_id, first.revision_id
    )
    store.replace_collection_revision(
        a.collection_id, first.document_id, first.revision_id, second.revision_id
    )
    assert store.get_revision(first.revision_id).revision_id == first.revision_id
    with pytest.raises(ValueError, match="compare-and-swap"):
        store.replace_collection_revision(
            a.collection_id, first.document_id, first.revision_id, second.revision_id
        )
    assert store.get_revision(second.revision_id).revision_id == second.revision_id


def test_local_file_ingestion_identity_and_utf8_policy(tmp_path):
    root = tmp_path / "import"
    root.mkdir()
    file = root / "sample.txt"
    file.write_bytes(b"Muons and chamber drift.\n")
    store = SQLiteCorpusStore(tmp_path / "corpus.sqlite")
    service = CanonicalIngestionService(store)
    first = service.ingest_local_file(
        root=root,
        namespace="fixture",
        relative_path="sample.txt",
        source_metadata={"title": "Sample"},
    )
    file.write_bytes(b"Muons and chamber drift changed.\n")
    second = service.ingest_local_file(
        root=root,
        namespace="fixture",
        relative_path="sample.txt",
        source_metadata={"title": "Sample"},
    )
    assert first.status == second.status == "complete"
    assert first.revision_id != second.revision_id
    assert (
        store.get_revision(first.revision_id).document_id
        == store.get_revision(second.revision_id).document_id
    )
    (root / "broken.txt").write_bytes(b"bad\xff")
    malformed = service.ingest_local_file(
        root=root,
        namespace="fixture",
        relative_path="broken.txt",
        source_metadata={"title": "Bad"},
    )
    assert malformed.status == "decode_failure"


def test_local_file_read_error_does_not_expose_absolute_path(tmp_path, monkeypatch):
    from pathlib import Path

    root = tmp_path / "private-import-root"
    root.mkdir()
    file = root / "read-me.txt"
    file.write_text("synthetic text", encoding="utf-8")
    original_open = Path.open

    def fail_selected_file(path, *args, **kwargs):
        if path == file:
            raise OSError(f"permission denied for {root / 'private-user-file'}")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_selected_file)
    service = CanonicalIngestionService(SQLiteCorpusStore(":memory:"))
    outcome = service.ingest_local_file(
        root=root,
        namespace="fixture",
        relative_path="read-me.txt",
        source_metadata={"title": "Synthetic"},
    )
    assert outcome.status == "extraction_failure"
    assert outcome.message == "could not read selected root-relative file"
    assert str(root) not in outcome.model_dump_json()
    assert "private-user-file" not in outcome.model_dump_json()


def test_markdown_sections_preserve_canonical_ranges(tmp_path):
    store = SQLiteCorpusStore(tmp_path / "corpus.sqlite")
    service = CanonicalIngestionService(store)
    outcome = service.ingest_bytes(
        source(), b"# Heading\nBody **verbatim**.\n\n## Next\nText.\n", "markdown"
    )
    revision = store.get_revision(outcome.revision_id)
    assert outcome.status == "complete"
    assert [section.heading for section in revision.sections] == ["Heading", "Next"]
    assert revision.sections[0].text == "# Heading\nBody **verbatim**.\n\n"


def test_profile_change_changes_revision_identity(tmp_path):
    store = SQLiteCorpusStore(tmp_path / "corpus.sqlite")
    section = (
        ContentSection(
            section_id="body", section_type="document_text", text="Same text."
        ),
    )
    one, _, _ = store.ingest_revision(
        source(), section, profile=CanonicalizationProfile.for_format("plain_text")
    )
    two, _, _ = store.ingest_revision(
        source(),
        section,
        profile=CanonicalizationProfile.for_format("plain_text", maximum_characters=99),
    )
    assert one.revision_id != two.revision_id


def test_identical_text_from_distinct_sources_and_section_structure_remain_distinct(
    tmp_path,
):
    store = SQLiteCorpusStore(tmp_path / "corpus.sqlite")
    section = ContentSection(
        section_id="body", section_type="document_text", text="Same text."
    )
    one, _, _ = store.ingest_revision(source(), (section,))
    other_source = source().model_copy(update={"provider_source_id": "doc-2"})
    other, _, _ = store.ingest_revision(other_source, (section,))
    structure, _, _ = store.ingest_revision(
        source(),
        (
            section,
            ContentSection(
                section_id="appendix", section_type="description", text="Same text."
            ),
        ),
    )
    assert one.document_id != other.document_id
    assert one.revision_id != other.revision_id
    assert structure.revision_id != one.revision_id


def test_html_extraction_and_unsupported_or_malformed_inputs_are_structured(tmp_path):
    store = SQLiteCorpusStore(tmp_path / "corpus.sqlite")
    service = CanonicalIngestionService(store, max_input_bytes=1024)
    html = service.ingest_bytes(
        source(), b"<article><h2>Methods</h2><p>Muon tracer.</p></article>", "html"
    )
    assert html.status == "partial" and html.section_count == 1
    assert store.get_revision(html.revision_id).sections[0].heading == "Methods"
    assert service.ingest_bytes(source(), b"x", "rtf").status == "unsupported_format"
    assert (
        service.ingest_bytes(source(), b"not a pdf", "pdf").status
        == "extraction_failure"
    )
    assert (
        service.ingest_bytes(source(), b"x" * 1025, "plain_text").status
        == "extraction_failure"
    )


def _make_v1(path, *, corrupt_source=False, schema_version="1"):
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE corpus_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE collections(collection_id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, description TEXT);
        CREATE TABLE documents(document_id TEXT PRIMARY KEY, source_json TEXT NOT NULL);
        CREATE TABLE revisions(revision_id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(document_id), source_json TEXT NOT NULL, content_sha256 TEXT NOT NULL, UNIQUE(revision_id, document_id));
        CREATE TABLE sections(revision_id TEXT NOT NULL REFERENCES revisions(revision_id), section_id TEXT NOT NULL, section_json TEXT NOT NULL, PRIMARY KEY(revision_id, section_id));
        CREATE TABLE chunks(chunk_id TEXT PRIMARY KEY, revision_id TEXT NOT NULL REFERENCES revisions(revision_id), document_id TEXT NOT NULL REFERENCES documents(document_id), section_id TEXT NOT NULL, chunk_json TEXT NOT NULL);
        CREATE TABLE collection_membership(collection_id TEXT NOT NULL REFERENCES collections(collection_id), document_id TEXT NOT NULL REFERENCES documents(document_id), revision_id TEXT NOT NULL REFERENCES revisions(revision_id), PRIMARY KEY(collection_id, document_id), FOREIGN KEY(revision_id, document_id) REFERENCES revisions(revision_id, document_id));
    """)
    db.execute(
        "INSERT INTO corpus_meta VALUES ('schema_version', ?)", (schema_version,)
    )
    if not corrupt_source and schema_version == "1":
        src = source()
        doc = CanonicalDocument.from_source(src)
        revision = DocumentRevision.create(
            doc,
            (
                StoredSection(
                    section_id="body",
                    section_type="document_text",
                    text="Legacy exact content.",
                ),
            ),
        )
        chunk = chunk_revision(revision, ChunkingConfig())[0]
        db.execute("INSERT INTO collections VALUES ('collection-id', 'legacy', NULL)")
        db.execute(
            "INSERT INTO documents VALUES (?, ?)",
            (doc.document_id, src.model_dump_json()),
        )
        db.execute(
            "INSERT INTO revisions VALUES (?, ?, ?, ?)",
            (
                revision.revision_id,
                doc.document_id,
                src.model_dump_json(),
                revision.content_sha256,
            ),
        )
        db.execute(
            "INSERT INTO sections VALUES (?, ?, ?)",
            (revision.revision_id, "body", revision.sections[0].model_dump_json()),
        )
        db.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
            (
                chunk.chunk_id,
                chunk.revision_id,
                chunk.document_id,
                chunk.section_id,
                chunk.model_dump_json(),
            ),
        )
        db.execute(
            "INSERT INTO collection_membership VALUES ('collection-id', ?, ?)",
            (doc.document_id, revision.revision_id),
        )
        db.execute(
            "INSERT INTO corpus_meta VALUES ('fts_index_identity', 'legacy-index-id')"
        )
    elif corrupt_source:
        db.execute("INSERT INTO documents VALUES ('doc:bad', '{}')")
        db.execute("INSERT INTO revisions VALUES ('rev:bad', 'doc:bad', '{}', 'bad')")
    db.commit()
    db.close()


def test_v1_migration_preserves_ids_membership_text_metadata_and_fts(tmp_path):
    path = tmp_path / "legacy.sqlite"
    _make_v1(path)
    store = SQLiteCorpusStore(path)
    row = store.connection.execute("SELECT revision_id FROM revisions").fetchone()
    revision = store.get_revision(row[0])
    assert revision.identity_version == 1 and revision.verify_identity()
    assert revision.sections[0].text == "Legacy exact content."
    assert (
        store.connection.execute(
            "SELECT revision_id FROM collection_membership"
        ).fetchone()[0]
        == revision.revision_id
    )
    assert store.lexical_index_identity() == "legacy-index-id"
    assert (
        store.connection.execute(
            "SELECT value FROM corpus_meta WHERE key='schema_version'"
        ).fetchone()[0]
        == "4"
    )
    snapshot_id = store.current_metadata_snapshot_id(revision.document_id)
    assert store.get_metadata_snapshot(snapshot_id).source.title == "Original title"
    chunk_id = store.connection.execute("SELECT chunk_id FROM chunks").fetchone()[0]
    assert store.get_chunk(chunk_id).chunk_id == chunk_id
    store.close()
    reopened = SQLiteCorpusStore(path)
    assert (
        reopened.get_revision(revision.revision_id).revision_id == revision.revision_id
    )
    reopened.close()


def test_v1_migration_rolls_back_and_future_version_is_rejected(tmp_path):
    path = tmp_path / "bad.sqlite"
    _make_v1(path, corrupt_source=True)
    with pytest.raises(ValidationError):
        SQLiteCorpusStore(path)
    db = sqlite3.connect(path)
    assert "identity_version" not in {
        row[1] for row in db.execute("PRAGMA table_info(revisions)")
    }
    db.close()
    future = tmp_path / "future.sqlite"
    _make_v1(future, schema_version="99")
    with pytest.raises(ValueError, match="future"):
        SQLiteCorpusStore(future)
