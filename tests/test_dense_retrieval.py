from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest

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
from aion.retrieval.corpus import ChunkingConfig
from aion.retrieval.dense import (
    UNIT_NORM_TOLERANCE,
    DenseIndexConfiguration,
    DenseIndexError,
    DenseIndexManager,
    EmbeddingInputIdentity,
)
from aion.retrieval.documents import ContentSection, SourceReference
from aion.retrieval.embeddings import (
    EmbeddingBatchResult,
    EmbeddingObservation,
    EmbeddingSpaceConfig,
)
from aion.retrieval.results import RetrievalRequest
from aion.retrieval.storage import SQLiteCorpusStore


def embedding_space(**changes):
    values = {
        "model_name": "fake-dense:test",
        "model_digest": "a" * 64,
        "runtime_identity": "fake-runtime/1",
        "dimensions": 4,
        "document_policy_id": "document-prefix-v1",
        "document_prefix": "doc: ",
        "query_policy_id": "query-prefix-v1",
        "query_prefix": "query: ",
        "maximum_input_tokens": 1024,
    }
    return EmbeddingSpaceConfig(**(values | changes))


class DeterministicProvider:
    def __init__(self, space, fail_on_call=None):
        self.space = space
        self.calls = []
        self.fail_on_call = fail_on_call

    @staticmethod
    def _vector(text):
        folded = text.casefold()
        values = [0.0, 0.0, 0.0, 0.0]
        for token, position in (("alpha", 0), ("beta", 1), ("gamma", 2)):
            if token in folded:
                values[position] = 1.0
        if not any(values):
            values[3] = 1.0
        return tuple(values)

    def embed_document_batch(self, texts):
        values = tuple(texts)
        self.calls.append(("documents", values))
        if self.fail_on_call == len(self.calls):
            raise RuntimeError("injected failure after earlier batch")
        encoded = tuple(f"{self.space.document_prefix}{text}" for text in values)
        vectors = tuple(self._vector(item) for item in encoded)
        return EmbeddingBatchResult(
            embedding_space_id=self.space.identity,
            mode="documents",
            vectors=vectors,
            encoded_input_sha256=tuple(
                hashlib.sha256(item.encode()).hexdigest() for item in encoded
            ),
            raw_vector_norms=tuple(1.0 for _ in vectors),
            final_vector_norms=tuple(1.0 for _ in vectors),
            observation=EmbeddingObservation(
                mode="documents",
                requested_input_count=len(values),
                returned_vector_count=len(vectors),
                batch_count=int(bool(values)),
                input_character_count=sum(map(len, values)),
                output_dimensions=self.space.dimensions,
                approximate_raw_vector_bytes=len(vectors) * self.space.dimensions * 4,
                wall_duration_seconds=0.01,
            ),
        )

    def embed_query_result(self, text):
        encoded = f"{self.space.query_prefix}{text}"
        vector = self._vector(encoded)
        return EmbeddingBatchResult(
            embedding_space_id=self.space.identity,
            mode="query",
            vectors=(vector,),
            encoded_input_sha256=(hashlib.sha256(encoded.encode()).hexdigest(),),
            raw_vector_norms=(1.0,),
            final_vector_norms=(1.0,),
            observation=EmbeddingObservation(
                mode="query",
                requested_input_count=1,
                returned_vector_count=1,
                batch_count=1,
                input_character_count=len(text),
                output_dimensions=self.space.dimensions,
                approximate_raw_vector_bytes=self.space.dimensions * 4,
                wall_duration_seconds=0.001,
                provider_duration_seconds=0.0005,
                model_load_duration_seconds=0.0,
                provider_resource_status="reported",
            ),
        )


def source(key, title=None):
    return SourceReference(
        provider="dense-test",
        provider_source_id=key,
        title=title or key,
        canonical_url=f"https://example.invalid/{key}",
    )


def chunking_id(store, config):
    return store.index_configuration(config).chunking_configuration_id


def add_revision(store, key, text, config, collection=None, title=None):
    revision, _, _ = store.ingest_revision(
        source(key, title),
        (ContentSection(section_id="body", section_type="document_text", text=text),),
        config=config,
    )
    if collection is not None:
        store.add_revision_to_collection_if_absent(
            collection.collection_id, revision.document_id, revision.revision_id
        )
    return revision


def test_version_four_migration_is_additive_and_preserves_v3_data(tmp_path: Path):
    path = tmp_path / "version-three.sqlite"
    raw = sqlite3.connect(path)
    raw.execute("CREATE TABLE corpus_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    raw.execute("INSERT INTO corpus_meta VALUES ('schema_version', '3')")
    raw.commit()
    raw.close()
    store = SQLiteCorpusStore(path)
    assert (
        store.connection.execute(
            "SELECT value FROM corpus_meta WHERE key='schema_version'"
        ).fetchone()[0]
        == "4"
    )
    store.close()
    reopened = SQLiteCorpusStore(path)
    assert (
        reopened.connection.execute(
            "SELECT value FROM corpus_meta WHERE key='schema_version'"
        ).fetchone()[0]
        == "4"
    )
    reopened.close()


def test_v4_migration_failure_rolls_back_and_future_schema_is_rejected(tmp_path: Path):
    path = tmp_path / "broken-v3.sqlite"
    raw = sqlite3.connect(path)
    raw.execute("CREATE TABLE corpus_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    raw.execute("INSERT INTO corpus_meta VALUES ('schema_version', '3')")
    raw.execute("CREATE TABLE embedding_spaces (unexpected TEXT)")
    raw.commit()
    raw.close()
    with pytest.raises(sqlite3.OperationalError):
        SQLiteCorpusStore(path)
    raw = sqlite3.connect(path)
    assert (
        raw.execute(
            "SELECT value FROM corpus_meta WHERE key='schema_version'"
        ).fetchone()[0]
        == "3"
    )
    raw.execute("DROP TABLE embedding_spaces")
    raw.commit()
    raw.close()
    store = SQLiteCorpusStore(path)
    store.close()

    future = tmp_path / "future.sqlite"
    raw = sqlite3.connect(future)
    raw.execute("CREATE TABLE corpus_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    raw.execute("INSERT INTO corpus_meta VALUES ('schema_version', '5')")
    raw.commit()
    raw.close()
    with pytest.raises(ValueError, match="unsupported future"):
        SQLiteCorpusStore(future)


def test_cache_deduplicates_exact_text_but_keeps_each_canonical_mapping():
    store = SQLiteCorpusStore(":memory:")
    collection = store.create_collection("dense-shared-text")
    chunking = ChunkingConfig(max_characters=256)
    add_revision(store, "one", "alpha evidence phrase", chunking, collection)
    add_revision(store, "two", "alpha evidence phrase", chunking, collection)
    space = embedding_space()
    provider = DeterministicProvider(space)
    manager = DenseIndexManager(store, provider)
    outcome = manager.materialize_embeddings(
        space, provider, chunking_id(store, chunking)
    )
    assert outcome.complete
    assert outcome.observation.requested_chunks == 2
    assert outcome.observation.unique_inputs == 1
    assert outcome.observation.newly_embedded_vectors == 1
    assert outcome.observation.new_chunk_vector_mappings == 2
    assert outcome.observation.inference_calls == 1
    assert len(provider.calls) == 1
    assert (
        store.connection.execute("SELECT COUNT(*) FROM embedding_vectors").fetchone()[0]
        == 1
    )
    assert (
        store.connection.execute(
            "SELECT COUNT(*) FROM chunk_vector_mappings"
        ).fetchone()[0]
        == 2
    )
    store.close()


def test_materialization_is_idempotent_and_reuses_vectors_across_spaces_and_revisions():
    store = SQLiteCorpusStore(":memory:")
    collection = store.create_collection("dense-revisions")
    chunking = ChunkingConfig(max_characters=256)
    first = add_revision(store, "doc", "alpha stable evidence", chunking, collection)
    space = embedding_space()
    provider = DeterministicProvider(space)
    manager = DenseIndexManager(store, provider)
    initial = manager.materialize_embeddings(
        space, provider, chunking_id(store, chunking)
    )
    repeat = manager.materialize_embeddings(
        space, provider, chunking_id(store, chunking)
    )
    assert initial.observation.newly_embedded_vectors == 1
    assert repeat.observation.cache_misses == 0
    assert repeat.observation.existing_cache_hits == 1
    assert repeat.observation.inference_calls == 0

    add_revision(store, "another-doc", "alpha stable evidence", chunking, collection)
    second = manager.materialize_embeddings(
        space, provider, chunking_id(store, chunking)
    )
    assert second.observation.cache_misses == 0
    assert second.observation.new_chunk_vector_mappings == 1
    assert second.observation.inference_calls == 0

    newer = add_revision(
        store,
        "doc",
        "alpha stable evidence",
        chunking,
        title="metadata only update",
    )
    assert newer.revision_id == first.revision_id
    metadata_update = manager.materialize_embeddings(
        space, provider, chunking_id(store, chunking)
    )
    assert metadata_update.observation.inference_calls == 0

    revised, _, _ = store.ingest_revision(
        source("doc", "content update"),
        (
            ContentSection(
                section_id="body",
                section_type="document_text",
                text="alpha stable evidence",
            ),
            ContentSection(
                section_id="notes",
                section_type="document_text",
                text="gamma new note",
            ),
        ),
        config=chunking,
    )
    assert revised.revision_id != first.revision_id
    store.replace_collection_revision(
        collection.collection_id,
        revised.document_id,
        first.revision_id,
        revised.revision_id,
    )
    revised_materialization = manager.materialize_embeddings(
        space, provider, chunking_id(store, chunking)
    )
    assert revised_materialization.observation.existing_cache_hits == 1
    assert revised_materialization.observation.newly_embedded_vectors == 1
    assert revised_materialization.observation.inference_calls == 1
    alternate = embedding_space(model_digest="b" * 64)
    alternate_provider = DeterministicProvider(alternate)
    separate = DenseIndexManager(store, alternate_provider).materialize_embeddings(
        alternate, alternate_provider, chunking_id(store, chunking)
    )
    assert separate.observation.newly_embedded_vectors == 2
    assert separate.observation.unique_inputs == 2
    store.close()


def test_exact_dense_search_filters_collection_ranks_and_roundtrips(tmp_path: Path):
    path = tmp_path / "dense.sqlite"
    store = SQLiteCorpusStore(path)
    collection = store.create_collection("dense-ranking")
    other = store.create_collection("dense-isolated")
    chunking = ChunkingConfig(max_characters=256)
    add_revision(store, "alpha-doc", "alpha direct evidence", chunking, collection)
    add_revision(store, "beta-doc", "beta unrelated content", chunking, collection)
    add_revision(store, "other-doc", "alpha must not leak", chunking, other)
    space = embedding_space()
    provider = DeterministicProvider(space)
    manager = DenseIndexManager(store, provider)
    manager.materialize_embeddings(space, provider, chunking_id(store, chunking))
    config = DenseIndexConfiguration(
        chunking_configuration_id=chunking_id(store, chunking),
        embedding_space_id=space.identity,
    )
    descriptor = manager.build_index(config)
    assert manager.build_index(config).index_identity == descriptor.index_identity
    request = RetrievalRequest(
        query="alpha",
        collection_id=collection.collection_id,
        top_k=2,
        configuration_id=config.configuration_id,
        chunking_configuration_id=chunking_id(store, chunking),
        expected_index_identity=descriptor.index_identity,
    )
    result = manager.retrieve(request, document_top_k=2)
    assert result.candidate_count == 2
    assert len(result.hits) == 2
    assert result.hits[0].chunk.text == "alpha direct evidence"
    assert result.hits[0].retrieval_method == "numpy_exact_dense_v1"
    assert result.hits[0].score_semantics.endswith("higher_is_better_v1")
    assert result.embedding_space_identity == space.identity
    assert [row.document_id for row in result.document_hits] == [
        "alpha-doc",
        "beta-doc",
    ]
    assert len({row.document_id for row in result.document_hits}) == 2
    assert result.stage_timings is not None
    assert result.stage_timings.provider_query_inference_seconds == 0.0005
    assert result.stage_timings.provider_model_load_seconds == 0.0
    assert result.freshness_validation == "dense_generation_match"
    assert result.model_validate_json(result.model_dump_json()) == result
    assert manager.audit_index(config.configuration_id).passed

    reopened = SQLiteCorpusStore(path)
    reopened_manager = DenseIndexManager(reopened, provider)
    restored = reopened_manager.retrieve(request)
    assert restored.index_identity == descriptor.index_identity
    assert [hit.chunk.chunk_id for hit in restored.hits] == [
        hit.chunk.chunk_id for hit in result.hits
    ]
    reopened.close()
    store.close()


def test_dense_index_generation_staleness_and_expected_identity():
    store = SQLiteCorpusStore(":memory:")
    collection = store.create_collection("dense-stale")
    chunking = ChunkingConfig(max_characters=256)
    first = add_revision(store, "doc-one", "alpha evidence", chunking, collection)
    space = embedding_space()
    provider = DeterministicProvider(space)
    manager = DenseIndexManager(store, provider)
    manager.materialize_embeddings(space, provider, chunking_id(store, chunking))
    config = DenseIndexConfiguration(
        chunking_configuration_id=chunking_id(store, chunking),
        embedding_space_id=space.identity,
    )
    descriptor = manager.build_index(config)
    request = RetrievalRequest(
        query="alpha",
        collection_id=collection.collection_id,
        configuration_id=config.configuration_id,
        expected_index_identity=descriptor.index_identity,
    )
    assert manager.retrieve(request).hits[0].chunk.revision_id == first.revision_id
    with pytest.raises(DenseIndexError, match="expected dense index identity"):
        manager.retrieve(
            request.model_copy(update={"expected_index_identity": "didx:" + "0" * 64})
        )

    add_revision(store, "doc-two", "gamma new evidence", chunking, collection)
    with pytest.raises(DenseIndexError, match="stale"):
        manager.retrieve(request)
    refreshed = manager.materialize_embeddings(
        space, provider, chunking_id(store, chunking)
    )
    assert refreshed.complete
    with pytest.raises(DenseIndexError, match="stale"):
        manager.retrieve(request)
    descriptor = manager.build_index(config)
    assert (
        manager.retrieve(
            request.model_copy(
                update={"expected_index_identity": descriptor.index_identity}
            )
        ).candidate_count
        == 2
    )
    store.close()


def test_dense_snapshot_reuse_and_live_collection_eligibility():
    store = SQLiteCorpusStore(":memory:")
    first_collection = store.create_collection("snapshot-one")
    second_collection = store.create_collection("snapshot-two")
    chunking = ChunkingConfig(max_characters=256)
    first = add_revision(
        store, "snapshot-alpha", "alpha first", chunking, first_collection
    )
    second = add_revision(
        store, "snapshot-beta", "alpha second", chunking, first_collection
    )
    space = embedding_space()
    provider = DeterministicProvider(space)
    manager = DenseIndexManager(store, provider)
    manager.materialize_embeddings(space, provider, chunking_id(store, chunking))
    config = DenseIndexConfiguration(
        chunking_configuration_id=chunking_id(store, chunking),
        embedding_space_id=space.identity,
    )
    descriptor = manager.build_index(config)
    request = RetrievalRequest(
        query="alpha",
        collection_id=first_collection.collection_id,
        top_k=2,
        configuration_id=config.configuration_id,
        expected_index_identity=descriptor.index_identity,
    )
    initial = manager.retrieve(request)
    reused = manager.retrieve(request)
    assert initial.stage_timings is not None
    assert reused.stage_timings is not None
    assert initial.stage_timings.snapshot_reused is False
    assert reused.stage_timings.snapshot_reused is True
    assert [hit.chunk.chunk_id for hit in initial.hits] == [
        hit.chunk.chunk_id for hit in reused.hits
    ]
    assert [hit.score for hit in initial.hits] == [hit.score for hit in reused.hits]
    assert reused.candidate_count == 2

    # Collection membership is checked on every query and does not rely on a
    # chunk-generation bump. The validated vector snapshot remains reusable.
    store.connection.execute(
        "DELETE FROM collection_membership WHERE collection_id=? AND document_id=?",
        (first_collection.collection_id, first.document_id),
    )
    store.connection.execute(
        "INSERT INTO collection_membership VALUES (?, ?, ?)",
        (second_collection.collection_id, first.document_id, first.revision_id),
    )
    store.connection.commit()
    filtered = manager.retrieve(request)
    assert filtered.candidate_count == 1
    assert [hit.chunk.document_id for hit in filtered.hits] == [second.document_id]
    assert filtered.stage_timings is not None
    assert filtered.stage_timings.snapshot_reused is True
    assert manager.audit_index(config.configuration_id).passed
    store.close()


def test_dense_document_projection_scores_all_chunks_before_top_k():
    store = SQLiteCorpusStore(":memory:")
    collection = store.create_collection("dense-document-aggregation")
    chunking = ChunkingConfig(max_characters=6)
    add_revision(store, "a-many", "alpha alpha alpha", chunking, collection)
    add_revision(store, "z-single", "gamma", chunking, collection)
    space = embedding_space()
    provider = DeterministicProvider(space)
    manager = DenseIndexManager(store, provider)
    manager.materialize_embeddings(space, provider, chunking_id(store, chunking))
    config = DenseIndexConfiguration(
        chunking_configuration_id=chunking_id(store, chunking),
        embedding_space_id=space.identity,
    )
    descriptor = manager.build_index(config)
    result = manager.retrieve(
        RetrievalRequest(
            query="alpha",
            collection_id=collection.collection_id,
            top_k=3,
            configuration_id=config.configuration_id,
            expected_index_identity=descriptor.index_identity,
        ),
        document_top_k=2,
    )
    assert len(result.hits) == 3
    assert {hit.chunk.source.provider_source_id for hit in result.hits} == {"a-many"}
    assert [hit.document_id for hit in result.document_hits] == ["a-many", "z-single"]
    store.close()


def test_canonical_tie_break_is_independent_of_configuration_chunk_ids():
    store = SQLiteCorpusStore(":memory:")
    collection = store.create_collection("dense-tie")
    config_a = ChunkingConfig(max_characters=256)
    config_b = ChunkingConfig(max_characters=128)
    add_revision(store, "doc-one", "alpha same passage", config_a, collection)
    add_revision(store, "doc-two", "alpha same passage", config_a, collection)
    store.materialize_chunks(config_b)
    space = embedding_space()
    provider = DeterministicProvider(space)
    manager = DenseIndexManager(store, provider)
    for chunk_config in (config_a, config_b):
        manager.materialize_embeddings(
            space, provider, chunking_id(store, chunk_config)
        )
    orders = []
    chunk_ranges = []
    for chunk_config in (config_a, config_b):
        config = DenseIndexConfiguration(
            chunking_configuration_id=chunking_id(store, chunk_config),
            embedding_space_id=space.identity,
        )
        descriptor = manager.build_index(config)
        result = manager.retrieve(
            RetrievalRequest(
                query="alpha",
                collection_id=collection.collection_id,
                configuration_id=config.configuration_id,
                expected_index_identity=descriptor.index_identity,
            )
        )
        orders.append([hit.chunk.document_id for hit in result.hits])
        chunk_ranges.append(
            [(hit.chunk.start_offset, hit.chunk.end_offset) for hit in result.hits]
        )
    assert chunk_ranges[0] == chunk_ranges[1]
    assert orders[0] == orders[1] == sorted(orders[0])
    store.close()


def test_vector_corruption_is_detected_without_repair():
    store = SQLiteCorpusStore(":memory:")
    collection = store.create_collection("dense-corrupt")
    chunking = ChunkingConfig(max_characters=256)
    add_revision(store, "doc", "alpha evidence", chunking, collection)
    space = embedding_space()
    provider = DeterministicProvider(space)
    manager = DenseIndexManager(store, provider)
    manager.materialize_embeddings(space, provider, chunking_id(store, chunking))
    config = DenseIndexConfiguration(
        chunking_configuration_id=chunking_id(store, chunking),
        embedding_space_id=space.identity,
    )
    descriptor = manager.build_index(config)
    vector_id = store.connection.execute(
        "SELECT vector_identity FROM embedding_vectors"
    ).fetchone()[0]
    store.connection.execute(
        "UPDATE embedding_vectors SET vector_blob=? WHERE vector_identity=?",
        (b"broken", vector_id),
    )
    store.connection.commit()
    audit = manager.audit_index(config.configuration_id)
    assert not audit.passed
    assert audit.issues
    with pytest.raises(DenseIndexError, match="integrity"):
        manager.retrieve(
            RetrievalRequest(
                query="alpha",
                collection_id=collection.collection_id,
                configuration_id=config.configuration_id,
                expected_index_identity=descriptor.index_identity,
            )
        )
    store.close()


def test_canonical_corruption_during_cold_snapshot_build_is_structured():
    import json

    store = SQLiteCorpusStore(":memory:")
    collection = store.create_collection("dense-canonical-corrupt")
    chunking = ChunkingConfig(max_characters=256)
    revision = add_revision(
        store, "doc", "alpha canonical evidence", chunking, collection
    )
    space = embedding_space()
    provider = DeterministicProvider(space)
    manager = DenseIndexManager(store, provider)
    manager.materialize_embeddings(space, provider, chunking_id(store, chunking))
    config = DenseIndexConfiguration(
        chunking_configuration_id=chunking_id(store, chunking),
        embedding_space_id=space.identity,
    )
    descriptor = manager.build_index(config)
    section_row = store.connection.execute(
        "SELECT section_json FROM sections WHERE revision_id=?", (revision.revision_id,)
    ).fetchone()
    section = json.loads(section_row[0])
    section["text"] = "corrupted canonical evidence"
    store.connection.execute(
        "UPDATE sections SET section_json=? WHERE revision_id=?",
        (json.dumps(section), revision.revision_id),
    )
    store.connection.commit()
    manager.clear_snapshot_cache()
    with pytest.raises(DenseIndexError, match="canonical chunk provenance") as error:
        manager.retrieve(
            RetrievalRequest(
                query="alpha",
                collection_id=collection.collection_id,
                configuration_id=config.configuration_id,
                expected_index_identity=descriptor.index_identity,
            )
        )
    assert isinstance(error.value.__cause__, ValueError)
    store.close()


@pytest.mark.parametrize("corruption", ["malformed_json", "invalid_field"])
def test_malformed_stored_chunk_fails_with_dense_index_error(tmp_path, corruption):
    import json

    store = SQLiteCorpusStore(tmp_path / f"dense-{corruption}.sqlite")
    collection = store.create_collection(f"dense-{corruption}")
    chunking = ChunkingConfig(max_characters=256)
    add_revision(store, "doc", "alpha canonical evidence", chunking, collection)
    space = embedding_space()
    provider = DeterministicProvider(space)
    manager = DenseIndexManager(store, provider)
    manager.materialize_embeddings(space, provider, chunking_id(store, chunking))
    config = DenseIndexConfiguration(
        chunking_configuration_id=chunking_id(store, chunking),
        embedding_space_id=space.identity,
    )
    descriptor = manager.build_index(config)
    chunk_id, chunk_json = store.connection.execute(
        "SELECT chunk_id, chunk_json FROM chunks LIMIT 1"
    ).fetchone()
    if corruption == "malformed_json":
        corrupted = "{"
    else:
        payload = json.loads(chunk_json)
        payload["start_offset"] = -1
        corrupted = json.dumps(payload)
    store.connection.execute(
        "UPDATE chunks SET chunk_json=? WHERE chunk_id=?", (corrupted, chunk_id)
    )
    store.connection.commit()
    manager.clear_snapshot_cache()
    with pytest.raises(
        DenseIndexError, match="stored canonical chunk is malformed"
    ) as error:
        manager.retrieve(
            RetrievalRequest(
                query="alpha",
                collection_id=collection.collection_id,
                configuration_id=config.configuration_id,
                expected_index_identity=descriptor.index_identity,
            )
        )
    assert error.value.__cause__ is not None
    store.close()


def test_failed_batch_is_not_published_and_successful_prior_batch_can_resume():
    store = SQLiteCorpusStore(":memory:")
    collection = store.create_collection("dense-resume")
    chunking = ChunkingConfig(max_characters=256)
    add_revision(store, "one", "alpha unique", chunking, collection)
    add_revision(store, "two", "beta unique", chunking, collection)
    space = embedding_space()
    failing = DeterministicProvider(space, fail_on_call=2)
    manager = DenseIndexManager(store, failing)
    with pytest.raises(RuntimeError, match="injected"):
        manager.materialize_embeddings(
            space, failing, chunking_id(store, chunking), batch_size=1
        )
    assert (
        store.connection.execute("SELECT COUNT(*) FROM embedding_vectors").fetchone()[0]
        == 1
    )
    assert (
        store.connection.execute(
            "SELECT COUNT(*) FROM chunk_vector_mappings"
        ).fetchone()[0]
        == 1
    )
    config = DenseIndexConfiguration(
        chunking_configuration_id=chunking_id(store, chunking),
        embedding_space_id=space.identity,
    )
    with pytest.raises(DenseIndexError, match="incomplete"):
        manager.build_index(config)
    resumed = DeterministicProvider(space)
    outcome = DenseIndexManager(store, resumed).materialize_embeddings(
        space, resumed, chunking_id(store, chunking), batch_size=1
    )
    assert outcome.complete
    assert outcome.observation.newly_embedded_vectors == 1
    assert outcome.observation.existing_cache_hits == 1
    store.close()


def test_lexical_result_serialization_keeps_historical_shape():
    store = SQLiteCorpusStore(":memory:")
    collection = store.create_collection("dense-legacy-wire")
    store.ingest(
        collection.collection_id,
        source("lexical"),
        (ContentSection(section_id="body", section_type="abstract", text="alpha"),),
    )
    store.build_lexical_index()
    result = store.retrieve(
        RetrievalRequest(query="alpha", collection_id=collection.collection_id)
    )
    payload = result.model_dump(mode="json")
    assert "embedding_space_identity" not in payload
    assert "stage_timings" not in payload
    assert type(result).model_validate(payload) == result
    store.close()


def test_dense_and_lexical_candidates_register_same_canonical_evidence():
    store = SQLiteCorpusStore(":memory:")
    collection = store.create_collection("dense-evidence")
    chunking = ChunkingConfig(max_characters=256)
    add_revision(
        store, "evidence-doc", "alpha exact evidence passage", chunking, collection
    )
    space = embedding_space()
    provider = DeterministicProvider(space)
    manager = DenseIndexManager(store, provider)
    manager.materialize_embeddings(space, provider, chunking_id(store, chunking))
    dense_configuration = DenseIndexConfiguration(
        chunking_configuration_id=chunking_id(store, chunking),
        embedding_space_id=space.identity,
    )
    dense_descriptor = manager.build_index(dense_configuration)
    lexical_configuration = store.index_configuration(chunking)
    store.build_index(lexical_configuration)
    dense_candidate = (
        manager.retrieve(
            RetrievalRequest(
                query="alpha",
                collection_id=collection.collection_id,
                configuration_id=dense_configuration.configuration_id,
                expected_index_identity=dense_descriptor.index_identity,
            )
        )
        .hits[0]
        .chunk
    )
    lexical_candidate = (
        store.retrieve(
            RetrievalRequest(
                query="alpha",
                collection_id=collection.collection_id,
                configuration_id=lexical_configuration.configuration_id,
            )
        )
        .hits[0]
        .chunk
    )
    assert dense_candidate.chunk_id == lexical_candidate.chunk_id

    ledger = EvidenceLedger("dense-evidence-run")

    def execute(retriever, configuration_id, expected_index, candidate_id):
        retrieve = ExecutableStep(
            step_id="retrieve",
            action="retrieve_corpus",
            description="Retrieve a canonical passage.",
            inputs=CorpusRetrievalInputs(
                query="alpha",
                collection_id=collection.collection_id,
                limit=1,
                retrieval_configuration_id=configuration_id,
                expected_index_identity=expected_index,
            ),
            expected_output_type="corpus_retrieval_candidates",
        )
        register = ExecutableStep(
            step_id="register",
            action="register_retrieval_evidence",
            description="Register the selected canonical passage.",
            inputs=RetrievalEvidenceInputs(
                candidate_ids=(
                    OutputReference(
                        step_id="retrieve",
                        output_type="corpus_retrieval_candidates",
                        selection="explicit_id",
                        selected_id=candidate_id,
                    ),
                )
            ),
            dependencies=("retrieve",),
            expected_output_type="registered_evidence_ids",
        )
        plan = ExecutableResearchPlan(
            plan_id=f"plan-{configuration_id[:8]}",
            objective="Validate canonical dense and lexical passage integration.",
            steps=(retrieve, register),
        )
        handlers = CorpusRetrievalActionHandlers(
            retriever=retriever, resolver=store, ledger=ledger
        )
        return ResearchPlanExecutor(handlers.handlers).invoke(plan)

    dense_execution = execute(
        manager,
        dense_configuration.configuration_id,
        dense_descriptor.index_identity,
        dense_candidate.chunk_id,
    )
    lexical_descriptor = store.get_index_descriptor(
        lexical_configuration.configuration_id
    )
    lexical_execution = execute(
        store,
        lexical_configuration.configuration_id,
        lexical_descriptor.index_identity,
        lexical_candidate.chunk_id,
    )
    assert dense_execution.status == lexical_execution.status == "completed"
    assert dense_execution.output_summaries[-1].registered_evidence_ids
    assert lexical_execution.output_summaries[-1].registered_evidence_ids
    assert (
        dense_execution.output_summaries[-1].registered_evidence_ids
        == lexical_execution.output_summaries[-1].registered_evidence_ids
    )
    assert len(ledger.list_evidence()) == 1
    store.close()


def test_vector_identity_binds_role_and_exact_encoded_text():
    space = embedding_space()
    document = EmbeddingInputIdentity.create(space.identity, "document", "doc: alpha")
    same = EmbeddingInputIdentity.create(space.identity, "document", "doc: alpha")
    query = EmbeddingInputIdentity.create(space.identity, "query", "query: alpha")
    changed = EmbeddingInputIdentity.create(space.identity, "document", "doc: alpha ")
    assert document.input_identity == same.input_identity
    assert document.input_identity != query.input_identity
    assert document.input_identity != changed.input_identity
    assert UNIT_NORM_TOLERANCE == pytest.approx(1e-4)
