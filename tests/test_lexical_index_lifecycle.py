from __future__ import annotations

import sqlite3

import pytest

from aion.retrieval.corpus import (
    ChunkingConfig,
)
from aion.retrieval.documents import ContentSection, SourceReference
from aion.retrieval.results import RetrievalRequest
from aion.retrieval.storage import LexicalIndexError, SQLiteCorpusStore


def seed(
    store,
    *,
    key="doc-1",
    title="Synthetic",
    text="Muon tracer chamber drift.",
    config=None,
):
    source = SourceReference(
        provider="fixture",
        provider_source_id=key,
        title=title,
        canonical_url=f"https://example.invalid/{key}",
    )
    revision, _, _ = store.ingest_revision(
        source,
        (ContentSection(section_id="body", section_type="document_text", text=text),),
        config=config,
    )
    collection = store.create_collection(f"collection-{key}")
    store.add_revision_to_collection_if_absent(
        collection.collection_id, revision.document_id, revision.revision_id
    )
    return source, revision, collection


def test_configuration_specific_indexes_isolate_chunks_and_have_stable_identity(
    tmp_path,
):
    store = SQLiteCorpusStore(tmp_path / "indexes.sqlite")
    _, _, collection = seed(
        store, config=ChunkingConfig(max_characters=9, overlap_characters=0)
    )
    small = ChunkingConfig(max_characters=9, overlap_characters=0)
    large = ChunkingConfig(max_characters=40, overlap_characters=0)
    added, generation = store.materialize_chunks(large)
    assert added > 0 and generation > 0
    small_cfg = store.index_configuration(small)
    large_cfg = store.index_configuration(large)
    assert small_cfg.configuration_id != large_cfg.configuration_id
    algorithm_version_cfg = small_cfg.model_copy(
        update={"implementation_version": "sqlite-fts5-bm25-literal-v2"}
    )
    assert algorithm_version_cfg.configuration_id != small_cfg.configuration_id
    first = store.build_index(small_cfg)
    second = store.build_index(large_cfg)
    algorithm_version_descriptor = store.build_index(algorithm_version_cfg)
    rebuilt = store.build_index(small_cfg)
    assert first.index_identity == rebuilt.index_identity
    assert first.index_identity != second.index_identity
    assert algorithm_version_descriptor.index_identity != first.index_identity
    result = store.retrieve(
        RetrievalRequest(
            query="muon",
            collection_id=collection.collection_id,
            configuration_id=small_cfg.configuration_id,
        )
    )
    assert result.hits and all(
        hit.chunk.chunking_config_id == small_cfg.chunking_configuration_id
        for hit in result.hits
    )
    assert result.freshness_validation == "generation_match"
    assert store.get_index_descriptor(small_cfg.configuration_id) == rebuilt
    store.close()
    reopened = SQLiteCorpusStore(tmp_path / "indexes.sqlite")
    assert (
        reopened.get_index_descriptor(small_cfg.configuration_id).index_identity
        == first.index_identity
    )


def test_generation_changes_only_for_new_chunks_not_metadata_or_membership(tmp_path):
    store = SQLiteCorpusStore(tmp_path / "generation.sqlite")
    config = ChunkingConfig(max_characters=10)
    source, revision, collection = seed(store, config=config)
    cfg = store.index_configuration(config)
    descriptor = store.build_index(cfg)
    generation = store.chunk_generation(cfg.chunking_configuration_id)
    same, _, _ = store.ingest_revision(
        source,
        (
            ContentSection(
                section_id="body",
                section_type="document_text",
                text="Muon tracer chamber drift.",
            ),
        ),
        config=config,
        provider_revision_id="provider-v2",
    )
    assert same.revision_id == revision.revision_id
    assert store.chunk_generation(cfg.chunking_configuration_id) == generation
    another = store.create_collection("another-collection")
    store.add_revision_to_collection_if_absent(
        another.collection_id, revision.document_id, revision.revision_id
    )
    assert store.chunk_generation(cfg.chunking_configuration_id) == generation
    assert (
        store.retrieve(
            RetrievalRequest(
                query="muon tracer",
                collection_id=collection.collection_id,
                configuration_id=cfg.configuration_id,
            )
        ).index_identity
        == descriptor.index_identity
    )
    changed_source = source.model_copy(
        update={"title": "Updated title", "is_retracted": True}
    )
    store.ingest_revision(
        changed_source,
        (
            ContentSection(
                section_id="body",
                section_type="document_text",
                text="Muon tracer chamber drift.",
            ),
        ),
        config=config,
    )
    assert store.chunk_generation(cfg.chunking_configuration_id) == generation
    store.ingest_revision(
        source,
        (
            ContentSection(
                section_id="body",
                section_type="document_text",
                text="Muon tracer chamber drift with a changed final passage.",
            ),
        ),
        config=config,
    )
    assert store.chunk_generation(cfg.chunking_configuration_id) > generation
    with pytest.raises(LexicalIndexError, match="stale"):
        store.retrieve(
            RetrievalRequest(
                query="muon",
                collection_id=collection.collection_id,
                configuration_id=cfg.configuration_id,
            )
        )


def test_failed_collection_transaction_rolls_back_chunk_generation(tmp_path):
    store = SQLiteCorpusStore(tmp_path / "rollback.sqlite")
    source = SourceReference(
        provider="fixture",
        provider_source_id="rollback",
        title="Fixture",
        canonical_url="https://example.invalid/rollback",
    )
    collection = store.create_collection("rollback")
    config = ChunkingConfig(max_characters=10)
    revision, _, _ = store.ingest_revision(
        source,
        (
            ContentSection(
                section_id="body", section_type="document_text", text="Original text."
            ),
        ),
        config=config,
    )
    store.add_revision_to_collection_if_absent(
        collection.collection_id, revision.document_id, revision.revision_id
    )
    generation = store.chunk_generation(
        store.index_configuration(config).chunking_configuration_id
    )
    changed = (
        ContentSection(
            section_id="body",
            section_type="document_text",
            text="Different content that needs chunks.",
        ),
    )
    with pytest.raises(ValueError, match="already selects"):
        store.ingest(collection.collection_id, source, changed, config)
    assert (
        store.chunk_generation(
            store.index_configuration(config).chunking_configuration_id
        )
        == generation
    )


def test_generation_retrieval_checks_config_identity_missing_physical_and_expected_index(
    tmp_path,
):
    store = SQLiteCorpusStore(tmp_path / "failures.sqlite")
    _, _, collection = seed(store)
    cfg = store.index_configuration(ChunkingConfig())
    descriptor = store.build_index(cfg)
    request = RetrievalRequest(
        query="muon tracer",
        collection_id=collection.collection_id,
        configuration_id=cfg.configuration_id,
        chunking_configuration_id=cfg.chunking_configuration_id,
    )
    with pytest.raises(LexicalIndexError, match="expected index"):
        store.retrieve(
            request.model_copy(update={"expected_index_identity": "idx:" + "0" * 64})
        )
    with pytest.raises(LexicalIndexError, match="chunking configuration"):
        store.retrieve(
            request.model_copy(update={"chunking_configuration_id": "cfg:" + "0" * 64})
        )
    table = store._physical_table(cfg.configuration_id)
    store.connection.execute(f'DROP TABLE "{table}"')
    with pytest.raises(LexicalIndexError, match="physical lexical index is missing"):
        store.retrieve(request)
    with pytest.raises(LexicalIndexError, match="descriptor is missing"):
        store.retrieve(
            request.model_copy(update={"configuration_id": "icfg:" + "0" * 64})
        )
    assert descriptor.index_identity


def test_build_failure_rolls_back_replacement_and_explicit_audit_detects_corruption(
    tmp_path,
):
    store = SQLiteCorpusStore(tmp_path / "audit.sqlite")
    _, _, collection = seed(store)
    cfg = store.index_configuration(ChunkingConfig())
    previous = store.build_index(cfg)
    store.connection.execute(
        "CREATE TRIGGER reject_descriptor_update BEFORE UPDATE ON lexical_index_descriptors BEGIN SELECT RAISE(ABORT, 'fixture failure'); END"
    )
    store.connection.commit()
    with pytest.raises(sqlite3.IntegrityError):
        store.build_index(cfg)
    store.connection.execute("DROP TRIGGER reject_descriptor_update")
    assert (
        store.get_index_descriptor(cfg.configuration_id).index_identity
        == previous.index_identity
    )
    assert store.audit_index(cfg.configuration_id).passed
    physical_table = store._physical_table(cfg.configuration_id)
    chunk_id = store.connection.execute(
        "SELECT chunk_id FROM chunks LIMIT 1"
    ).fetchone()[0]
    store.connection.execute(
        f'DELETE FROM "{physical_table}" WHERE chunk_id=?', (chunk_id,)
    )
    store.connection.commit()
    physical_audit = store.audit_index(cfg.configuration_id)
    assert not physical_audit.passed
    assert (
        "physical FTS content differs from authoritative chunks"
        in physical_audit.issues
    )
    store.build_index(cfg)
    row = store.connection.execute(
        "SELECT chunk_id, chunk_json FROM chunks LIMIT 1"
    ).fetchone()
    chunk = store.get_chunk(row["chunk_id"]).model_copy(
        update={"text": "tampered canonical text"}
    )
    store.connection.execute(
        "UPDATE chunks SET chunk_json=? WHERE chunk_id=?",
        (chunk.model_dump_json(), chunk.chunk_id),
    )
    store.connection.commit()
    # Supported mutation generations are unchanged by a direct unsupported SQL write.
    result = store.retrieve(
        RetrievalRequest(
            query="muon",
            collection_id=collection.collection_id,
            configuration_id=cfg.configuration_id,
        )
    )
    assert result.freshness_validation == "generation_match"
    audit = store.audit_index(cfg.configuration_id)
    assert not audit.passed and audit.issues


def test_ordinary_configured_retrieval_does_not_run_integrity_scan(
    tmp_path, monkeypatch
):
    store = SQLiteCorpusStore(tmp_path / "fast-check.sqlite")
    _, _, collection = seed(store)
    cfg = store.index_configuration(ChunkingConfig())
    store.build_index(cfg)

    def fail_if_scanned(*_args, **_kwargs):
        raise AssertionError("full integrity validation ran on query path")

    monkeypatch.setattr(store, "_verify_canonical_chunk", fail_if_scanned)
    monkeypatch.setattr(store, "audit_index", fail_if_scanned)
    result = store.retrieve(
        RetrievalRequest(
            query="muon tracer",
            collection_id=collection.collection_id,
            configuration_id=cfg.configuration_id,
        )
    )
    assert result.hits


def test_configured_build_and_audit_hash_each_section_once_per_operation(
    tmp_path, monkeypatch
):
    config = ChunkingConfig(max_characters=30, overlap_characters=0)
    text = " ".join(
        f"Muon tracer chamber observation {index:04d}." for index in range(120)
    )
    store = SQLiteCorpusStore(tmp_path / "section-cache.sqlite")
    _, revision, collection = seed(store, text=text, config=config)
    configuration = store.index_configuration(config)
    original = store._section_fingerprints
    calls = []

    def counted(current_revision):
        calls.append(current_revision.revision_id)
        return original(current_revision)

    monkeypatch.setattr(store, "_section_fingerprints", counted)
    descriptor = store.build_index(configuration)
    assert calls == [revision.revision_id]
    calls.clear()
    audit = store.audit_index(configuration.configuration_id)
    assert audit.passed
    assert calls == [revision.revision_id]

    store.build_lexical_index()
    configured = store.retrieve(
        RetrievalRequest(
            query="muon tracer",
            collection_id=collection.collection_id,
            configuration_id=configuration.configuration_id,
        )
    )
    legacy = store.retrieve(
        RetrievalRequest(query="muon tracer", collection_id=collection.collection_id)
    )
    assert configured.candidate_count == legacy.candidate_count
    assert [(hit.chunk.chunk_id, hit.score) for hit in configured.hits] == [
        (hit.chunk.chunk_id, hit.score) for hit in legacy.hits
    ]
    assert (
        descriptor.index_identity
        == store.get_index_descriptor(configuration.configuration_id).index_identity
    )


def test_configured_query_plan_starts_with_fts_match_scan(tmp_path):
    store = SQLiteCorpusStore(tmp_path / "query-plan.sqlite")
    _, _, collection = seed(store)
    configuration = store.index_configuration(ChunkingConfig())
    store.build_index(configuration)
    table = store._physical_table(configuration.configuration_id)
    plan = store.connection.execute(
        f'EXPLAIN QUERY PLAN SELECT count(*) FROM "{table}" CROSS JOIN chunks c '
        f'ON c.chunk_id="{table}".chunk_id JOIN collection_membership m '
        "ON m.document_id=c.document_id AND m.revision_id=c.revision_id "
        f'WHERE "{table}" MATCH ? AND m.collection_id=? '
        "AND c.chunking_configuration_id=?",
        (
            '"muon" AND "tracer"',
            collection.collection_id,
            configuration.chunking_configuration_id,
        ),
    ).fetchall()
    descriptions = [row[3] for row in plan]
    assert descriptions[0].startswith("SCAN ")
    assert "VIRTUAL TABLE INDEX" in descriptions[0]
    assert not descriptions[0].startswith("SEARCH c USING")
