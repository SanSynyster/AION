"""SQLite canonical corpus store and rebuildable FTS5 derived index."""

from __future__ import annotations

import re
import sqlite3
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from pydantic import BaseModel, ConfigDict, ValidationError

from aion.retrieval.chunking import chunk_revision
from aion.retrieval.corpus import (
    CanonicalDocument,
    CanonicalizationProfile,
    ChunkingConfig,
    CollectionMembership,
    CorpusChunk,
    DocumentCollection,
    DocumentRevision,
    IngestionManifest,
    LexicalIndexConfiguration,
    LexicalIndexDescriptor,
    SourceMetadataObservation,
    SourceMetadataSnapshot,
    StoredSection,
    _digest,
)
from aion.retrieval.documents import ContentSection, SourceReference
from aion.retrieval.results import (
    COMPETITIVE_LITERAL_OR_POLICY,
    HISTORICAL_LITERAL_AND_POLICY,
    LexicalRetrievalTimings,
    RankedDocumentHit,
    RankedRetrievalHit,
    RetrievalRequest,
    RetrievalResult,
)

INDEX_ID = "sqlite-fts5-bm25-literal-v1"


class CorpusNotFoundError(LookupError):
    pass


class LexicalIndexError(RuntimeError):
    pass


def _legacy_chunk_json(chunk: CorpusChunk) -> str:
    """Serialize chunks using the historical shape when snapshot metadata is absent.

    ``metadata_snapshot_id`` was added after the AION-010 legacy index digest
    had shipped. Omitting only its null value keeps old digest bytes stable;
    captured non-null snapshot identities remain serialized.
    """
    exclude = {"metadata_snapshot_id"} if chunk.metadata_snapshot_id is None else set()
    return chunk.model_dump_json(exclude=exclude)


def _legacy_index_digest(rows) -> str:
    parts = []
    for row in rows:
        chunk = CorpusChunk.model_validate_json(row["chunk_json"])
        parts.append(f"{row['chunk_id']}\0{_legacy_chunk_json(chunk)}\n")
    return sha256("".join(parts).encode()).hexdigest()


class IndexIntegrityResult(BaseModel):
    """Result of an explicit full canonical/index consistency audit."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    configuration_id: str
    passed: bool
    checked_chunks: int
    elapsed_seconds: float
    issues: tuple[str, ...] = ()


def literal_query_terms(query: str) -> tuple[str, ...]:
    """Extract Unicode alphanumeric tokens; punctuation is never FTS syntax."""
    return tuple(re.findall(r"[^\W_]+", query, flags=re.UNICODE))


class SQLiteCorpusStore:
    """Canonical records and derived FTS5 index in a dedicated SQLite database."""

    def __init__(self, path: str | Path, *, read_only: bool = False):
        self.path = str(path)
        self.read_only = read_only
        if read_only:
            resolved = Path(path).resolve()
            self.connection = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True)
            self.connection.row_factory = sqlite3.Row
            self.connection.execute("PRAGMA foreign_keys=ON")
            version = self.connection.execute(
                "SELECT value FROM corpus_meta WHERE key='schema_version'"
            ).fetchone()
            if version is None or int(version[0]) != 4:
                self.connection.close()
                raise ValueError("read-only corpus must already use schema version 4")
            return
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS corpus_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS collections (
                collection_id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, description TEXT
            );
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY, source_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS revisions (
                revision_id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(document_id),
                source_json TEXT NOT NULL, content_sha256 TEXT NOT NULL,
                UNIQUE(revision_id, document_id)
            );
            CREATE TABLE IF NOT EXISTS sections (
                revision_id TEXT NOT NULL REFERENCES revisions(revision_id), section_id TEXT NOT NULL,
                section_json TEXT NOT NULL, PRIMARY KEY(revision_id, section_id)
            );
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY, revision_id TEXT NOT NULL REFERENCES revisions(revision_id),
                document_id TEXT NOT NULL REFERENCES documents(document_id), section_id TEXT NOT NULL,
                chunk_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS collection_membership (
                collection_id TEXT NOT NULL REFERENCES collections(collection_id),
                document_id TEXT NOT NULL REFERENCES documents(document_id),
                revision_id TEXT NOT NULL REFERENCES revisions(revision_id),
                PRIMARY KEY(collection_id, document_id),
                FOREIGN KEY(revision_id, document_id) REFERENCES revisions(revision_id, document_id)
            );
        """)
        # Migrate the original AION-010 schema in one transaction. Existing IDs,
        # JSON and FTS identity are deliberately retained as v1 historical data.
        row = self.connection.execute(
            "SELECT value FROM corpus_meta WHERE key='schema_version'"
        ).fetchone()
        if row is None:
            self.connection.execute(
                "INSERT INTO corpus_meta VALUES ('schema_version', '1')"
            )
            self.connection.commit()
            row = ("1",)
        if int(row[0]) > 4:
            raise ValueError(f"unsupported future corpus schema version: {row[0]}")
        if int(row[0]) == 1:
            self._migrate_v1_to_v2()
            row = ("2",)
        if int(row[0]) == 2:
            self._migrate_v2_to_v3()
            row = self.connection.execute(
                "SELECT value FROM corpus_meta WHERE key='schema_version'"
            ).fetchone()
        if int(row[0]) == 3:
            self._migrate_v3_to_v4()
        self.connection.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(chunk_id UNINDEXED, body, tokenize='unicode61')"
        )

    def _migrate_v1_to_v2(self) -> None:
        connection = self.connection
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute(
                "ALTER TABLE revisions ADD COLUMN identity_version INTEGER NOT NULL DEFAULT 1"
            )
            connection.execute(
                "ALTER TABLE revisions ADD COLUMN canonicalization_profile_id TEXT"
            )
            connection.execute(
                "ALTER TABLE documents ADD COLUMN current_metadata_snapshot_id TEXT"
            )
            connection.execute(
                "ALTER TABLE sections ADD COLUMN ordinal INTEGER NOT NULL DEFAULT 0"
            )
            connection.execute("""CREATE TABLE metadata_snapshots (
                metadata_snapshot_id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(document_id),
                source_json TEXT NOT NULL, metadata_sha256 TEXT NOT NULL,
                UNIQUE(document_id, metadata_sha256))""")
            connection.execute("""CREATE TABLE metadata_observations (
                observation_id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(document_id),
                metadata_snapshot_id TEXT NOT NULL REFERENCES metadata_snapshots(metadata_snapshot_id),
                canonical_revision_id TEXT REFERENCES revisions(revision_id), observed_at TEXT,
                provider_revision_id TEXT, provider_revision_timestamp TEXT,
                acquisition_method TEXT NOT NULL, manifest_json TEXT)""")
            revisions = connection.execute(
                "SELECT revision_id, document_id, source_json FROM revisions ORDER BY rowid"
            ).fetchall()
            for revision_id, document_id, source_json in revisions:
                source = SourceReference.model_validate_json(source_json)
                doc = CanonicalDocument(document_id=document_id, source=source)
                if CanonicalDocument.from_source(source).document_id != document_id:
                    raise ValueError(
                        "legacy document identity does not match its source"
                    )
                snapshot = SourceMetadataSnapshot.create(doc, source)
                connection.execute(
                    "INSERT OR IGNORE INTO metadata_snapshots VALUES (?, ?, ?, ?)",
                    (
                        snapshot.metadata_snapshot_id,
                        document_id,
                        source_json,
                        snapshot.metadata_sha256,
                    ),
                )
                connection.execute(
                    "UPDATE documents SET current_metadata_snapshot_id=? WHERE document_id=?",
                    (snapshot.metadata_snapshot_id, document_id),
                )
                connection.execute(
                    "INSERT INTO metadata_observations VALUES (?, ?, ?, ?, NULL, NULL, NULL, 'legacy_backfill', NULL)",
                    (
                        f"legacy:{revision_id}",
                        document_id,
                        snapshot.metadata_snapshot_id,
                        revision_id,
                    ),
                )
            for revision_id, section_id, ordinal in connection.execute(
                "SELECT revision_id, section_id, row_number() OVER (PARTITION BY revision_id ORDER BY rowid)-1 FROM sections"
            ).fetchall():
                connection.execute(
                    "UPDATE sections SET ordinal=? WHERE revision_id=? AND section_id=?",
                    (ordinal, revision_id, section_id),
                )
            connection.execute(
                "UPDATE corpus_meta SET value='2' WHERE key='schema_version'"
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise

    def _migrate_v2_to_v3(self) -> None:
        connection = self.connection
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute(
                "ALTER TABLE chunks ADD COLUMN chunking_configuration_id TEXT"
            )
            connection.execute("""CREATE TABLE chunk_generations (
                chunking_configuration_id TEXT PRIMARY KEY, generation INTEGER NOT NULL CHECK(generation >= 0))""")
            connection.execute("""CREATE TABLE lexical_index_descriptors (
                configuration_id TEXT PRIMARY KEY, configuration_json TEXT NOT NULL,
                descriptor_json TEXT NOT NULL, physical_table_name TEXT NOT NULL UNIQUE)""")
            rows = connection.execute(
                "SELECT chunk_id, chunk_json FROM chunks"
            ).fetchall()
            configs: set[str] = set()
            for row in rows:
                chunk = CorpusChunk.model_validate_json(row["chunk_json"])
                if chunk.chunk_id != row["chunk_id"]:
                    raise ValueError("legacy chunk row identity is inconsistent")
                connection.execute(
                    "UPDATE chunks SET chunking_configuration_id=? WHERE chunk_id=?",
                    (chunk.chunking_config_id, chunk.chunk_id),
                )
                configs.add(chunk.chunking_config_id)
            connection.execute(
                "CREATE INDEX chunks_chunking_configuration_idx ON chunks(chunking_configuration_id, chunk_id)"
            )
            for config_id in sorted(configs):
                connection.execute(
                    "INSERT INTO chunk_generations VALUES (?, 1)", (config_id,)
                )
            connection.execute(
                "UPDATE corpus_meta SET value='3' WHERE key='schema_version'"
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise

    def _migrate_v3_to_v4(self) -> None:
        """Add persistent vectors and dense descriptors without touching v3 IDs."""
        connection = self.connection
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute("""CREATE TABLE embedding_spaces (
                embedding_space_id TEXT PRIMARY KEY,
                space_json TEXT NOT NULL
            )""")
            connection.execute("""CREATE TABLE embedding_vectors (
                vector_identity TEXT PRIMARY KEY,
                embedding_space_id TEXT NOT NULL REFERENCES embedding_spaces(embedding_space_id),
                input_identity TEXT NOT NULL,
                encoded_input_sha256 TEXT NOT NULL,
                encoding_role TEXT NOT NULL CHECK(encoding_role IN ('document', 'query')),
                dimensions INTEGER NOT NULL CHECK(dimensions > 0),
                numeric_representation TEXT NOT NULL,
                normalization_policy TEXT NOT NULL,
                vector_format TEXT NOT NULL,
                vector_sha256 TEXT NOT NULL,
                vector_blob BLOB NOT NULL,
                UNIQUE(embedding_space_id, input_identity)
            )""")
            connection.execute("""CREATE TABLE chunk_vector_mappings (
                chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id),
                chunking_configuration_id TEXT NOT NULL,
                embedding_space_id TEXT NOT NULL REFERENCES embedding_spaces(embedding_space_id),
                input_identity TEXT NOT NULL,
                vector_identity TEXT NOT NULL REFERENCES embedding_vectors(vector_identity),
                PRIMARY KEY(chunk_id, embedding_space_id)
            )""")
            connection.execute(
                "CREATE INDEX chunk_vector_mappings_config_idx ON chunk_vector_mappings(chunking_configuration_id, embedding_space_id, chunk_id)"
            )
            connection.execute("""CREATE TABLE dense_mapping_generations (
                configuration_id TEXT PRIMARY KEY,
                generation INTEGER NOT NULL CHECK(generation >= 0)
            )""")
            connection.execute("""CREATE TABLE dense_index_descriptors (
                configuration_id TEXT PRIMARY KEY,
                configuration_json TEXT NOT NULL,
                descriptor_json TEXT NOT NULL
            )""")
            connection.execute(
                "UPDATE corpus_meta SET value='4' WHERE key='schema_version'"
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise

    def _insert_chunk(self, chunk: CorpusChunk) -> bool:
        """Insert a canonical chunk and bump only its config generation if new."""
        cursor = self.connection.execute(
            "INSERT OR IGNORE INTO chunks(chunk_id, revision_id, document_id, section_id, chunk_json, chunking_configuration_id) VALUES (?, ?, ?, ?, ?, ?)",
            (
                chunk.chunk_id,
                chunk.revision_id,
                chunk.document_id,
                chunk.section_id,
                _legacy_chunk_json(chunk),
                chunk.chunking_config_id,
            ),
        )
        if cursor.rowcount:
            self.connection.execute(
                "INSERT INTO chunk_generations VALUES (?, 1) ON CONFLICT(chunking_configuration_id) DO UPDATE SET generation=generation+1",
                (chunk.chunking_config_id,),
            )
            return True
        return False

    def close(self) -> None:
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def create_collection(
        self, name: str, description: str | None = None
    ) -> DocumentCollection:
        name = name.strip()
        if not name:
            raise ValueError("collection name must not be empty")
        item = DocumentCollection(
            collection_id=_digest("col", name), name=name, description=description
        )
        with self.connection:
            existing = self.connection.execute(
                "SELECT * FROM collections WHERE name=?", (name,)
            ).fetchone()
            if existing and existing["collection_id"] != item.collection_id:
                raise ValueError("collection identity conflict")
            self.connection.execute(
                "INSERT OR IGNORE INTO collections VALUES (?, ?, ?)",
                (item.collection_id, item.name, item.description),
            )
        return item

    def get_collection(self, collection_id: str) -> DocumentCollection:
        row = self.connection.execute(
            "SELECT * FROM collections WHERE collection_id=?", (collection_id,)
        ).fetchone()
        if row is None:
            raise CorpusNotFoundError(f"unknown collection: {collection_id}")
        return DocumentCollection.model_validate(dict(row))

    def ingest(
        self,
        collection_id: str,
        source: SourceReference,
        sections: tuple[ContentSection | StoredSection, ...],
        config: ChunkingConfig | None = None,
    ) -> DocumentRevision:
        self.get_collection(collection_id)
        document = CanonicalDocument.from_source(source)
        stored = tuple(
            s if isinstance(s, StoredSection) else StoredSection.from_content_section(s)
            for s in sections
        )
        revision = DocumentRevision.create(document, stored)
        chunks = chunk_revision(revision, config or ChunkingConfig())
        source_json = source.model_dump_json()
        snapshot = SourceMetadataSnapshot.create(document, source)
        observation = SourceMetadataObservation.create(
            snapshot,
            canonical_revision_id=revision.revision_id,
            observed_at=datetime.now(UTC),
            provider_revision_id=None,
            provider_revision_timestamp=None,
            acquisition_method="legacy_collection_ingest",
            manifest=None,
        )
        with self.connection:
            self.connection.execute(
                "INSERT OR IGNORE INTO documents(document_id, source_json) VALUES (?, ?)",
                (document.document_id, source_json),
            )
            existing = self.connection.execute(
                "SELECT content_sha256, source_json FROM revisions WHERE revision_id=?",
                (revision.revision_id,),
            ).fetchone()
            if existing and (
                existing["content_sha256"] != revision.content_sha256
                or SourceReference.model_validate_json(existing["source_json"])
                != source
            ):
                raise ValueError("immutable revision identity conflict")
            self.connection.execute(
                "INSERT OR IGNORE INTO revisions(revision_id, document_id, source_json, content_sha256) VALUES (?, ?, ?, ?)",
                (
                    revision.revision_id,
                    document.document_id,
                    source_json,
                    revision.content_sha256,
                ),
            )
            self.connection.execute(
                "INSERT OR IGNORE INTO metadata_snapshots VALUES (?, ?, ?, ?)",
                (
                    snapshot.metadata_snapshot_id,
                    document.document_id,
                    source_json,
                    snapshot.metadata_sha256,
                ),
            )
            self.connection.execute(
                "UPDATE documents SET current_metadata_snapshot_id=? WHERE document_id=?",
                (snapshot.metadata_snapshot_id, document.document_id),
            )
            self.connection.execute(
                "INSERT INTO metadata_observations VALUES (?, ?, ?, ?, ?, NULL, NULL, ?, NULL)",
                (
                    observation.observation_id,
                    document.document_id,
                    snapshot.metadata_snapshot_id,
                    revision.revision_id,
                    observation.observed_at.isoformat(),
                    observation.acquisition_method,
                ),
            )
            for ordinal, section in enumerate(stored):
                self.connection.execute(
                    "INSERT OR IGNORE INTO sections(revision_id, section_id, section_json, ordinal) VALUES (?, ?, ?, ?)",
                    (
                        revision.revision_id,
                        section.section_id,
                        section.model_dump_json(),
                        ordinal,
                    ),
                )
            for chunk in chunks:
                self._insert_chunk(chunk)
            self.connection.execute(
                "INSERT INTO collection_membership VALUES (?, ?, ?) ON CONFLICT(collection_id, document_id) DO NOTHING",
                (collection_id, document.document_id, revision.revision_id),
            )
            member = self.connection.execute(
                "SELECT revision_id FROM collection_membership WHERE collection_id=? AND document_id=?",
                (collection_id, document.document_id),
            ).fetchone()
            if member[0] != revision.revision_id:
                raise ValueError(
                    "collection already selects a different immutable revision"
                )
        return revision

    def ingest_revision(
        self,
        source: SourceReference,
        sections: tuple[ContentSection | StoredSection, ...],
        *,
        profile: CanonicalizationProfile | None = None,
        config: ChunkingConfig | None = None,
        observed_at=None,
        provider_revision_id: str | None = None,
        provider_revision_timestamp=None,
        acquisition_method: str = "direct_ingestion",
        manifest: IngestionManifest | None = None,
    ) -> tuple[DocumentRevision, SourceMetadataSnapshot, SourceMetadataObservation]:
        """Store/reuse canonical v2 content without requiring collection membership."""
        document = CanonicalDocument.from_source(source)
        stored = tuple(
            s if isinstance(s, StoredSection) else StoredSection.from_content_section(s)
            for s in sections
        )
        selected_profile = profile or CanonicalizationProfile.for_format(
            "provided_sections"
        )
        revision = DocumentRevision.create_v2(document, stored, selected_profile)
        if not revision.verify_identity():
            raise ValueError(
                "constructed canonical revision failed identity verification"
            )
        snapshot = SourceMetadataSnapshot.create(document, source)
        observation = SourceMetadataObservation.create(
            snapshot,
            canonical_revision_id=revision.revision_id,
            observed_at=observed_at,
            provider_revision_id=provider_revision_id,
            provider_revision_timestamp=provider_revision_timestamp,
            acquisition_method=acquisition_method,
            manifest=manifest,
        )
        chunks = chunk_revision(revision, config or ChunkingConfig())
        with self.connection:
            existing_doc = self.connection.execute(
                "SELECT source_json FROM documents WHERE document_id=?",
                (document.document_id,),
            ).fetchone()
            if (
                existing_doc is not None
                and CanonicalDocument.from_source(
                    SourceReference.model_validate_json(existing_doc[0])
                ).document_id
                != document.document_id
            ):
                raise ValueError("logical document identity conflict")
            self.connection.execute(
                "INSERT OR IGNORE INTO documents(document_id, source_json) VALUES (?, ?)",
                (document.document_id, source.model_dump_json()),
            )
            self.connection.execute(
                "INSERT OR IGNORE INTO metadata_snapshots VALUES (?, ?, ?, ?)",
                (
                    snapshot.metadata_snapshot_id,
                    document.document_id,
                    source.model_dump_json(),
                    snapshot.metadata_sha256,
                ),
            )
            self.connection.execute(
                "INSERT OR IGNORE INTO revisions(revision_id, document_id, source_json, content_sha256, identity_version, canonicalization_profile_id) VALUES (?, ?, ?, ?, 2, ?)",
                (
                    revision.revision_id,
                    document.document_id,
                    source.model_dump_json(),
                    revision.content_sha256,
                    selected_profile.profile_id,
                ),
            )
            persisted = self.connection.execute(
                "SELECT * FROM revisions WHERE revision_id=?", (revision.revision_id,)
            ).fetchone()
            if (
                persisted is None
                or persisted["identity_version"] != 2
                or persisted["content_sha256"] != revision.content_sha256
                or persisted["canonicalization_profile_id"]
                != selected_profile.profile_id
            ):
                raise ValueError("immutable canonical revision identity conflict")
            for ordinal, section in enumerate(stored):
                self.connection.execute(
                    "INSERT OR IGNORE INTO sections(revision_id, section_id, section_json, ordinal) VALUES (?, ?, ?, ?)",
                    (
                        revision.revision_id,
                        section.section_id,
                        section.model_dump_json(),
                        ordinal,
                    ),
                )
            for chunk in chunks:
                self._insert_chunk(chunk)
            persisted_revision = self.get_revision(revision.revision_id)
            if persisted_revision.sections != revision.sections:
                raise ValueError(
                    "immutable canonical sections conflict with stored revision"
                )
            for expected_chunk in chunks:
                persisted_chunk = self.get_chunk(expected_chunk.chunk_id)
                if (
                    persisted_chunk.revision_id != expected_chunk.revision_id
                    or persisted_chunk.document_id != expected_chunk.document_id
                    or persisted_chunk.section_id != expected_chunk.section_id
                    or persisted_chunk.start_offset != expected_chunk.start_offset
                    or persisted_chunk.end_offset != expected_chunk.end_offset
                    or persisted_chunk.text != expected_chunk.text
                    or persisted_chunk.text_sha256 != expected_chunk.text_sha256
                    or persisted_chunk.chunking_config_id
                    != expected_chunk.chunking_config_id
                ):
                    raise ValueError("immutable chunk content conflict")
            self.connection.execute(
                "UPDATE documents SET current_metadata_snapshot_id=? WHERE document_id=?",
                (snapshot.metadata_snapshot_id, document.document_id),
            )
            self.connection.execute(
                "INSERT INTO metadata_observations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    observation.observation_id,
                    observation.document_id,
                    observation.metadata_snapshot_id,
                    observation.canonical_revision_id,
                    observation.observed_at.isoformat()
                    if observation.observed_at
                    else None,
                    observation.provider_revision_id,
                    observation.provider_revision_timestamp.isoformat()
                    if observation.provider_revision_timestamp
                    else None,
                    observation.acquisition_method,
                    observation.manifest.model_dump_json()
                    if observation.manifest
                    else None,
                ),
            )
        return revision, snapshot, observation

    def add_revision_to_collection_if_absent(
        self, collection_id: str, document_id: str, revision_id: str
    ) -> CollectionMembership:
        self.get_collection(collection_id)
        revision = self.get_revision(revision_id)
        if revision.document_id != document_id:
            raise ValueError("revision does not belong to document")
        with self.connection:
            row = self.connection.execute(
                "SELECT revision_id FROM collection_membership WHERE collection_id=? AND document_id=?",
                (collection_id, document_id),
            ).fetchone()
            if row is not None and row[0] != revision_id:
                raise ValueError("collection already selects a different revision")
            self.connection.execute(
                "INSERT OR IGNORE INTO collection_membership VALUES (?, ?, ?)",
                (collection_id, document_id, revision_id),
            )
        return CollectionMembership(
            collection_id=collection_id,
            document_id=document_id,
            revision_id=revision_id,
        )

    def replace_collection_revision(
        self,
        collection_id: str,
        document_id: str,
        expected_revision_id: str,
        new_revision_id: str,
    ) -> CollectionMembership:
        self.get_collection(collection_id)
        current = self.get_revision(expected_revision_id)
        replacement = self.get_revision(new_revision_id)
        if current.document_id != document_id or replacement.document_id != document_id:
            raise ValueError("both revisions must belong to the intended document")
        with self.connection:
            cursor = self.connection.execute(
                "UPDATE collection_membership SET revision_id=? WHERE collection_id=? AND document_id=? AND revision_id=?",
                (new_revision_id, collection_id, document_id, expected_revision_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("collection membership compare-and-swap failed")
        return CollectionMembership(
            collection_id=collection_id,
            document_id=document_id,
            revision_id=new_revision_id,
        )

    def get_metadata_snapshot(
        self, metadata_snapshot_id: str
    ) -> SourceMetadataSnapshot:
        row = self.connection.execute(
            "SELECT * FROM metadata_snapshots WHERE metadata_snapshot_id=?",
            (metadata_snapshot_id,),
        ).fetchone()
        if row is None:
            raise CorpusNotFoundError(
                f"unknown metadata snapshot: {metadata_snapshot_id}"
            )
        snapshot = SourceMetadataSnapshot(
            metadata_snapshot_id=row["metadata_snapshot_id"],
            document_id=row["document_id"],
            source=SourceReference.model_validate_json(row["source_json"]),
            metadata_sha256=row["metadata_sha256"],
        )
        if (
            CanonicalDocument.from_source(snapshot.source).document_id
            != snapshot.document_id
        ):
            raise ValueError(
                "stored metadata snapshot has an inconsistent document identity"
            )
        checked = SourceMetadataSnapshot.create(
            CanonicalDocument(document_id=snapshot.document_id, source=snapshot.source),
            snapshot.source,
        )
        if (checked.metadata_snapshot_id, checked.metadata_sha256) != (
            snapshot.metadata_snapshot_id,
            snapshot.metadata_sha256,
        ):
            raise ValueError("stored metadata snapshot identity is inconsistent")
        return snapshot

    def current_metadata_snapshot_id(self, document_id: str) -> str | None:
        row = self.connection.execute(
            "SELECT current_metadata_snapshot_id FROM documents WHERE document_id=?",
            (document_id,),
        ).fetchone()
        if row is None:
            raise CorpusNotFoundError(f"unknown document: {document_id}")
        return row[0]

    def add_revision_to_collection(
        self, collection_id: str, document_id: str, revision_id: str
    ) -> CollectionMembership:
        self.get_collection(collection_id)
        revision = self.get_revision(revision_id)
        if revision.document_id != document_id:
            raise ValueError("revision does not belong to document")
        with self.connection:
            self.connection.execute(
                "INSERT INTO collection_membership VALUES (?, ?, ?) ON CONFLICT(collection_id, document_id) DO UPDATE SET revision_id=excluded.revision_id",
                (collection_id, document_id, revision_id),
            )
        return CollectionMembership(
            collection_id=collection_id,
            document_id=document_id,
            revision_id=revision_id,
        )

    def get_revision(self, revision_id: str) -> DocumentRevision:
        row = self.connection.execute(
            "SELECT * FROM revisions WHERE revision_id=?", (revision_id,)
        ).fetchone()
        if row is None:
            raise CorpusNotFoundError(f"unknown revision: {revision_id}")
        sections = self.connection.execute(
            "SELECT section_id, section_json FROM sections WHERE revision_id=? ORDER BY ordinal, rowid",
            (revision_id,),
        ).fetchall()
        parsed_sections = tuple(
            StoredSection.model_validate_json(s["section_json"]) for s in sections
        )
        if any(
            item.section_id != row["section_id"]
            for item, row in zip(parsed_sections, sections, strict=True)
        ):
            raise ValueError(
                "stored section identity columns disagree with serialized values"
            )
        revision = DocumentRevision(
            revision_id=row["revision_id"],
            document_id=row["document_id"],
            source=SourceReference.model_validate_json(row["source_json"]),
            content_sha256=row["content_sha256"],
            sections=parsed_sections,
            identity_version=row["identity_version"],
            canonicalization_profile_id=row["canonicalization_profile_id"],
        )
        if not revision.verify_identity():
            raise ValueError("stored canonical revision failed identity verification")
        document_row = self.connection.execute(
            "SELECT source_json FROM documents WHERE document_id=?",
            (revision.document_id,),
        ).fetchone()
        if (
            document_row is None
            or CanonicalDocument.from_source(
                SourceReference.model_validate_json(document_row[0])
            ).document_id
            != revision.document_id
        ):
            raise ValueError("revision logical document identity is inconsistent")
        return revision

    def get_chunk(
        self, chunk_id: str, metadata_snapshot_id: str | None = None
    ) -> CorpusChunk:
        row = self.connection.execute(
            "SELECT chunk_id, revision_id, document_id, section_id, chunk_json FROM chunks WHERE chunk_id=?",
            (chunk_id,),
        ).fetchone()
        if row is None:
            raise CorpusNotFoundError(f"unknown chunk: {chunk_id}")
        chunk = CorpusChunk.model_validate_json(row["chunk_json"])
        if (chunk.chunk_id, chunk.revision_id, chunk.document_id, chunk.section_id) != (
            row["chunk_id"],
            row["revision_id"],
            row["document_id"],
            row["section_id"],
        ):
            raise ValueError(
                "stored chunk identity columns disagree with its serialized value"
            )
        if metadata_snapshot_id is not None:
            snapshot = self.get_metadata_snapshot(metadata_snapshot_id)
            if snapshot.document_id != chunk.document_id:
                raise ValueError("metadata snapshot belongs to a different document")
            chunk = chunk.model_copy(
                update={
                    "source": snapshot.source,
                    "metadata_snapshot_id": metadata_snapshot_id,
                }
            )
        return chunk

    def list_collection_chunks(self, collection_id: str) -> tuple[CorpusChunk, ...]:
        self.get_collection(collection_id)
        rows = self.connection.execute(
            "SELECT c.chunk_id, d.current_metadata_snapshot_id FROM chunks c JOIN collection_membership m ON m.document_id=c.document_id AND m.revision_id=c.revision_id JOIN documents d ON d.document_id=c.document_id WHERE m.collection_id=? ORDER BY c.chunk_id",
            (collection_id,),
        ).fetchall()
        return tuple(
            self.get_chunk(row["chunk_id"], row["current_metadata_snapshot_id"])
            for row in rows
        )

    def build_lexical_index(self) -> str:
        chunks = self.connection.execute(
            "SELECT chunk_id, chunk_json FROM chunks ORDER BY chunk_id"
        ).fetchall()
        expected = _legacy_index_digest(chunks)
        with self.connection:
            self.connection.execute("DELETE FROM chunk_fts")
            self.connection.executemany(
                "INSERT INTO chunk_fts(chunk_id, body) VALUES (?, ?)",
                (
                    (
                        r["chunk_id"],
                        CorpusChunk.model_validate_json(r["chunk_json"]).text,
                    )
                    for r in chunks
                ),
            )
            self.connection.execute(
                "INSERT INTO corpus_meta VALUES ('fts_index_identity', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (expected,),
            )
        return expected

    @staticmethod
    def index_configuration(config: ChunkingConfig) -> LexicalIndexConfiguration:
        chunking_id = _digest("cfg", config.model_dump(mode="json"))
        return LexicalIndexConfiguration(chunking_configuration_id=chunking_id)

    @staticmethod
    def _physical_table(configuration_id: str) -> str:
        # SQL identifiers are built only from an internal digest, never caller text.
        return "lexical_" + sha256(configuration_id.encode("utf-8")).hexdigest()

    def chunk_generation(self, chunking_configuration_id: str) -> int:
        row = self.connection.execute(
            "SELECT generation FROM chunk_generations WHERE chunking_configuration_id=?",
            (chunking_configuration_id,),
        ).fetchone()
        return int(row[0]) if row else 0

    def materialize_chunks(self, config: ChunkingConfig) -> tuple[int, int]:
        """Add missing representations for all retained revisions; preserve existing rows."""
        if config.strategy == "semantic_embedding_v1":
            raise ValueError(
                "semantic chunking requires embedding inference; use the semantic materializer"
            )
        chunking_id = _digest("cfg", config.model_dump(mode="json"))
        added = 0
        with self.connection:
            revision_ids = [
                row[0]
                for row in self.connection.execute(
                    "SELECT revision_id FROM revisions ORDER BY revision_id"
                ).fetchall()
            ]
            for revision_id in revision_ids:
                revision = self.get_revision(revision_id)
                for chunk in chunk_revision(revision, config):
                    if chunk.chunking_config_id != chunking_id:
                        raise ValueError(
                            "chunker returned an unexpected configuration identity"
                        )
                    added += int(self._insert_chunk(chunk))
        return added, self.chunk_generation(chunking_id)

    def persist_chunk_representation(
        self,
        revision_id: str,
        configuration: ChunkingConfig,
        chunks: tuple[CorpusChunk, ...],
    ) -> int:
        """Atomically add one complete semantic representation for a revision.

        Inference occurs before this method. Existing configuration rows are
        immutable: identical regeneration is idempotent, while changed ranges
        fail without publishing a partial replacement.
        """
        if configuration.strategy != "semantic_embedding_v1":
            raise ValueError("this persistence helper is reserved for semantic chunks")
        revision = self.get_revision(revision_id)
        expected_config_id = _digest("cfg", configuration.model_dump(mode="json"))
        fingerprints = self._section_fingerprints(revision)
        expected_ids: list[str] = []
        for chunk in chunks:
            if (
                chunk.revision_id != revision_id
                or chunk.chunking_config_id != expected_config_id
            ):
                raise ValueError(
                    "semantic chunk belongs to another revision or configuration"
                )
            self._verify_canonical_chunk(
                chunk,
                row={
                    "chunk_id": chunk.chunk_id,
                    "revision_id": chunk.revision_id,
                    "document_id": chunk.document_id,
                    "section_id": chunk.section_id,
                    "chunk_json": chunk.model_dump_json(),
                    "chunking_configuration_id": chunk.chunking_config_id,
                },
                revision=revision,
                section_sha256=fingerprints[chunk.section_id],
            )
        expected_ids = [
            chunk.chunk_id
            for chunk in sorted(
                chunks,
                key=lambda item: (item.section_id, item.end_offset, item.chunk_id),
            )
        ]
        existing = self.connection.execute(
            "SELECT chunk_id, chunk_json FROM chunks WHERE revision_id=? AND chunking_configuration_id=?",
            (revision_id, expected_config_id),
        ).fetchall()
        if existing:
            existing_ids = tuple(
                chunk.chunk_id
                for chunk in sorted(
                    (
                        CorpusChunk.model_validate_json(row["chunk_json"])
                        for row in existing
                    ),
                    key=lambda item: (item.section_id, item.end_offset, item.chunk_id),
                )
            )
            if existing_ids != tuple(expected_ids):
                raise ValueError(
                    "semantic representation conflicts with immutable materialized ranges"
                )
            return 0
        inserted = 0
        with self.connection:
            for chunk in chunks:
                inserted += int(self._insert_chunk(chunk))
        return inserted

    def get_index_descriptor(self, configuration_id: str) -> LexicalIndexDescriptor:
        row = self.connection.execute(
            "SELECT configuration_json, descriptor_json, physical_table_name FROM lexical_index_descriptors WHERE configuration_id=?",
            (configuration_id,),
        ).fetchone()
        if row is None:
            raise LexicalIndexError(
                f"lexical index descriptor is missing: {configuration_id}"
            )
        configuration = LexicalIndexConfiguration.model_validate_json(
            row["configuration_json"]
        )
        descriptor = LexicalIndexDescriptor.model_validate_json(row["descriptor_json"])
        if (
            configuration.configuration_id != configuration_id
            or descriptor.configuration != configuration
            or row["physical_table_name"] != self._physical_table(configuration_id)
        ):
            raise LexicalIndexError("stored lexical index descriptor is inconsistent")
        return descriptor

    def build_index(
        self, configuration: LexicalIndexConfiguration
    ) -> LexicalIndexDescriptor:
        """Transactionally rebuild one isolated FTS representation and descriptor."""
        started = perf_counter()
        configuration_id = configuration.configuration_id
        table = self._physical_table(configuration_id)
        connection = self.connection
        connection.execute("BEGIN IMMEDIATE")
        try:
            generation = self.chunk_generation(configuration.chunking_configuration_id)
            rows = connection.execute(
                "SELECT chunk_id, revision_id, document_id, section_id, chunk_json, chunking_configuration_id FROM chunks WHERE chunking_configuration_id=? ORDER BY chunk_id",
                (configuration.chunking_configuration_id,),
            ).fetchall()
            digest_parts: list[str] = []
            revision_cache: dict[str, DocumentRevision] = {}
            section_fingerprint_cache: dict[str, dict[str, str]] = {}
            canonical_chunks: list[CorpusChunk] = []
            for row in rows:
                chunk = CorpusChunk.model_validate_json(row["chunk_json"])
                if chunk.revision_id not in revision_cache:
                    revision_cache[chunk.revision_id] = self.get_revision(
                        chunk.revision_id
                    )
                    section_fingerprint_cache[chunk.revision_id] = (
                        self._section_fingerprints(revision_cache[chunk.revision_id])
                    )
                self._verify_canonical_chunk(
                    chunk,
                    row,
                    revision_cache[chunk.revision_id],
                    section_fingerprint_cache[chunk.revision_id][chunk.section_id],
                )
                digest_parts.append(f"{chunk.chunk_id}\0{chunk.text_sha256}\n")
                canonical_chunks.append(chunk)
            chunk_digest = sha256("".join(digest_parts).encode("utf-8")).hexdigest()
            connection.execute(f'DROP TABLE IF EXISTS "{table}"')
            connection.execute(
                f"CREATE VIRTUAL TABLE \"{table}\" USING fts5(chunk_id UNINDEXED, body, tokenize='unicode61')"
            )
            connection.executemany(
                f'INSERT INTO "{table}"(chunk_id, body) VALUES (?, ?)',
                ((chunk.chunk_id, chunk.text) for chunk in canonical_chunks),
            )
            descriptor = LexicalIndexDescriptor.create(
                configuration,
                generation=generation,
                chunk_set_sha256=chunk_digest,
                build_duration_seconds=perf_counter() - started,
            )
            connection.execute(
                "INSERT INTO lexical_index_descriptors VALUES (?, ?, ?, ?) ON CONFLICT(configuration_id) DO UPDATE SET configuration_json=excluded.configuration_json, descriptor_json=excluded.descriptor_json, physical_table_name=excluded.physical_table_name",
                (
                    configuration_id,
                    configuration.model_dump_json(),
                    descriptor.model_dump_json(),
                    table,
                ),
            )
            connection.commit()
            return descriptor
        except Exception:
            connection.rollback()
            raise

    def _verify_canonical_chunk(
        self,
        chunk: CorpusChunk,
        row=None,
        revision: DocumentRevision | None = None,
        section_sha256: str | None = None,
    ) -> None:
        stored = (
            row
            or self.connection.execute(
                "SELECT chunk_id, revision_id, document_id, section_id, chunk_json, chunking_configuration_id FROM chunks WHERE chunk_id=?",
                (chunk.chunk_id,),
            ).fetchone()
        )
        if stored is None:
            raise ValueError(f"canonical chunk row is missing: {chunk.chunk_id}")
        if (
            chunk.chunk_id != stored["chunk_id"]
            or chunk.revision_id != stored["revision_id"]
            or chunk.document_id != stored["document_id"]
            or chunk.section_id != stored["section_id"]
            or chunk.chunking_config_id != stored["chunking_configuration_id"]
        ):
            raise ValueError("chunk database columns disagree with canonical JSON")
        revision = revision or self.get_revision(chunk.revision_id)
        section = next(
            (item for item in revision.sections if item.section_id == chunk.section_id),
            None,
        )
        if section is None or revision.document_id != chunk.document_id:
            raise ValueError(
                "chunk references a missing or inconsistent canonical section"
            )
        expected_section_fingerprint = section_sha256 or section.text_sha256
        if (
            chunk.start_offset < 0
            or chunk.end_offset <= chunk.start_offset
            or chunk.end_offset > len(section.text)
            or section.text[chunk.start_offset : chunk.end_offset] != chunk.text
            or expected_section_fingerprint != chunk.section_sha256
            or sha256(chunk.text.encode("utf-8")).hexdigest() != chunk.text_sha256
            or chunk.source.provider_scoped_identity
            != revision.source.provider_scoped_identity
            or CorpusChunk.identity(
                chunk.revision_id,
                chunk.section_id,
                chunk.start_offset,
                chunk.end_offset,
                chunk.chunking_config_id,
                chunk.text_sha256,
            )
            != chunk.chunk_id
        ):
            raise ValueError(
                "chunk identity, offsets, provenance, or fingerprints are inconsistent"
            )

    @staticmethod
    def _section_fingerprints(revision: DocumentRevision) -> dict[str, str]:
        """Compute section fingerprints once for an operation-local revision cache."""
        return {
            section.section_id: section.text_sha256 for section in revision.sections
        }

    def audit_index(self, configuration_id: str) -> IndexIntegrityResult:
        """Expensive explicit audit of canonical records and their physical FTS view."""
        if self.read_only:
            # FTS5's integrity-check command is an INSERT. Audit an in-memory
            # SQLite backup so integrity verification cannot write to the
            # authoritative corpus file.
            memory = sqlite3.connect(":memory:")
            memory.row_factory = sqlite3.Row
            self.connection.backup(memory)
            shadow = object.__new__(SQLiteCorpusStore)
            shadow.path = ":memory:"
            shadow.read_only = False
            shadow.connection = memory
            try:
                return shadow.audit_index(configuration_id)
            finally:
                memory.close()
        started = perf_counter()
        issues: list[str] = []
        checked = 0
        try:
            descriptor = self.get_index_descriptor(configuration_id)
        except LexicalIndexError as error:
            return IndexIntegrityResult(
                configuration_id=configuration_id,
                passed=False,
                checked_chunks=0,
                elapsed_seconds=perf_counter() - started,
                issues=(str(error),),
            )
        if descriptor.configuration.configuration_id != configuration_id:
            issues.append("descriptor configuration identity is inconsistent")
        current_generation = self.chunk_generation(
            descriptor.configuration.chunking_configuration_id
        )
        if current_generation != descriptor.built_generation:
            issues.append("descriptor generation is stale")
        rows = self.connection.execute(
            "SELECT chunk_id, revision_id, document_id, section_id, chunk_json, chunking_configuration_id FROM chunks WHERE chunking_configuration_id=? ORDER BY chunk_id",
            (descriptor.configuration.chunking_configuration_id,),
        ).fetchall()
        digest_parts: list[str] = []
        canonical_rows: list[tuple[str, str]] = []
        revision_cache: dict[str, DocumentRevision] = {}
        section_fingerprint_cache: dict[str, dict[str, str]] = {}
        for row in rows:
            try:
                chunk = CorpusChunk.model_validate_json(row["chunk_json"])
                if chunk.revision_id not in revision_cache:
                    revision_cache[chunk.revision_id] = self.get_revision(
                        chunk.revision_id
                    )
                    section_fingerprint_cache[chunk.revision_id] = (
                        self._section_fingerprints(revision_cache[chunk.revision_id])
                    )
                self._verify_canonical_chunk(
                    chunk,
                    row,
                    revision_cache[chunk.revision_id],
                    section_fingerprint_cache[chunk.revision_id][chunk.section_id],
                )
                digest_parts.append(f"{chunk.chunk_id}\0{chunk.text_sha256}\n")
                canonical_rows.append((chunk.chunk_id, chunk.text))
                checked += 1
            except (ValueError, LookupError, sqlite3.Error, ValidationError) as error:
                issues.append(
                    f"canonical chunk {row['chunk_id']} failed: {type(error).__name__}"
                )
        digest = sha256("".join(digest_parts).encode("utf-8")).hexdigest()
        if digest != descriptor.canonical_chunk_set_sha256:
            issues.append("canonical chunk-set digest differs from descriptor")
        table = self._physical_table(configuration_id)
        try:
            physical_rows = self.connection.execute(
                f'SELECT chunk_id, body FROM "{table}" ORDER BY chunk_id'
            ).fetchall()
            if [(row[0], row[1]) for row in physical_rows] != canonical_rows:
                issues.append("physical FTS content differs from authoritative chunks")
            self.connection.execute(
                f'INSERT INTO "{table}"("{table}") VALUES (\'integrity-check\')'
            )
        except sqlite3.Error as error:
            issues.append(
                f"physical FTS integrity check failed: {type(error).__name__}"
            )
            if self.connection.in_transaction:
                self.connection.rollback()
        else:
            if self.connection.in_transaction:
                self.connection.commit()
        expected_identity = _digest("idx", (configuration_id, digest))
        if descriptor.index_identity != expected_identity:
            issues.append("descriptor semantic index identity is inconsistent")
        return IndexIntegrityResult(
            configuration_id=configuration_id,
            passed=not issues,
            checked_chunks=checked,
            elapsed_seconds=perf_counter() - started,
            issues=tuple(issues),
        )

    def lexical_index_identity(self) -> str | None:
        row = self.connection.execute(
            "SELECT value FROM corpus_meta WHERE key='fts_index_identity'"
        ).fetchone()
        return row[0] if row else None

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        if request.query_policy_id == "unicode_alnum_or_exact_dedup_v1":
            return self._retrieve_competitive(request)
        if request.query_policy_id != "literal_and_v1":
            raise LexicalIndexError("unsupported lexical query policy")
        if request.document_top_k is not None:
            return self._retrieve_competitive(request)
        if request.configuration_id != INDEX_ID:
            return self._retrieve_configured(request)
        if request.chunking_configuration_id is not None:
            raise LexicalIndexError(
                "legacy index does not support chunking-configuration isolation"
            )
        started = perf_counter()
        self.get_collection(request.collection_id)
        if request.configuration_id != INDEX_ID:
            raise LexicalIndexError(
                f"unsupported retrieval configuration: {request.configuration_id}"
            )
        rows = self.connection.execute(
            "SELECT chunk_id, chunk_json FROM chunks ORDER BY chunk_id"
        ).fetchall()
        current = _legacy_index_digest(rows)
        identity = self.lexical_index_identity()
        if identity is None or identity != current:
            raise LexicalIndexError(
                "lexical index is missing or stale; rebuild it before retrieval"
            )
        if (
            request.expected_index_identity is not None
            and request.expected_index_identity != identity
        ):
            raise LexicalIndexError(
                "expected legacy index identity differs from stored index"
            )
        terms = literal_query_terms(request.query)
        if not terms:
            return RetrievalResult(
                request=request,
                hits=(),
                candidate_count=0,
                elapsed_seconds=perf_counter() - started,
                index_identity=identity,
                query_terms=(),
            )
        match = " AND ".join('"' + term.replace('"', '""') + '"' for term in terms)
        matching_count = self.connection.execute(
            "SELECT count(*) FROM chunk_fts f JOIN chunks c ON c.chunk_id=f.chunk_id JOIN collection_membership m ON m.document_id=c.document_id AND m.revision_id=c.revision_id WHERE chunk_fts MATCH ? AND m.collection_id=?",
            (match, request.collection_id),
        ).fetchone()[0]
        records = self.connection.execute(
            "SELECT f.chunk_id, bm25(chunk_fts) AS score, d.current_metadata_snapshot_id FROM chunk_fts f JOIN chunks c ON c.chunk_id=f.chunk_id JOIN collection_membership m ON m.document_id=c.document_id AND m.revision_id=c.revision_id JOIN documents d ON d.document_id=c.document_id WHERE chunk_fts MATCH ? AND m.collection_id=? ORDER BY score ASC, f.chunk_id ASC LIMIT ?",
            (match, request.collection_id, request.top_k),
        ).fetchall()
        hits = tuple(
            RankedRetrievalHit(
                rank=i,
                chunk=self.get_chunk(
                    row["chunk_id"], row["current_metadata_snapshot_id"]
                ),
                score=row["score"],
            )
            for i, row in enumerate(records, 1)
        )
        return RetrievalResult(
            request=request,
            hits=hits,
            candidate_count=matching_count,
            elapsed_seconds=perf_counter() - started,
            index_identity=identity,
            query_terms=terms,
            freshness_validation="legacy_digest",
        )

    def retrieve_in_transaction(self, request: RetrievalRequest) -> RetrievalResult:
        """Run competitive sparse retrieval inside a caller-owned SQLite snapshot."""
        if not self.connection.in_transaction:
            raise LexicalIndexError("caller-owned retrieval transaction is not active")
        if request.query_policy_id != "unicode_alnum_or_exact_dedup_v1":
            raise LexicalIndexError(
                "shared hybrid snapshots require competitive sparse policy"
            )
        if request.configuration_id == INDEX_ID:
            raise LexicalIndexError(
                "shared hybrid snapshots require a configured lexical index"
            )
        return self._retrieve_competitive(request, join_transaction=True)

    @staticmethod
    def _competitive_terms(query: str) -> tuple[str, ...]:
        """Unicode alphanumeric tokens, exact-codepoint de-duplicated in first-seen order.

        No case folding or Unicode normalization is applied: SQLite unicode61
        owns token case behavior. Repeated codepoint-identical terms collapse;
        distinct spellings that SQLite may normalize alike can still remain.
        """
        retained = []
        seen = set()
        for term in literal_query_terms(query):
            if term not in seen:
                seen.add(term)
                retained.append(term)
        return tuple(retained)

    @staticmethod
    def _match_expression(terms: tuple[str, ...], policy_id: str) -> str:
        operator = "OR" if policy_id == "unicode_alnum_or_exact_dedup_v1" else "AND"
        return f" {operator} ".join(
            '"' + term.replace('"', '""') + '"' for term in terms
        )

    @staticmethod
    def _retrieval_configuration_id(policy_id: str, physical_identity: str) -> str:
        return _digest(
            "lrc", (policy_id, physical_identity, "sqlite_bm25_ascending_v1")
        )

    def _retrieve_competitive(
        self, request: RetrievalRequest, *, join_transaction: bool = False
    ) -> RetrievalResult:
        """Execute an explicitly versioned policy over a compatible existing FTS table."""
        started = perf_counter()
        prep_started = perf_counter()
        policy = (
            COMPETITIVE_LITERAL_OR_POLICY
            if request.query_policy_id == "unicode_alnum_or_exact_dedup_v1"
            else HISTORICAL_LITERAL_AND_POLICY
        )
        terms = (
            self._competitive_terms(request.query)
            if request.query_policy_id == "unicode_alnum_or_exact_dedup_v1"
            else literal_query_terms(request.query)
        )
        match = (
            self._match_expression(terms, request.query_policy_id) if terms else None
        )
        prep_duration = perf_counter() - prep_started
        connection = self.connection
        if join_transaction and not connection.in_transaction:
            raise LexicalIndexError("caller-owned retrieval transaction is not active")
        owns_transaction = not join_transaction
        if owns_transaction:
            connection.execute("BEGIN")
        try:
            self.get_collection(request.collection_id)
            descriptor_started = perf_counter()
            if request.configuration_id == INDEX_ID:
                rows = connection.execute(
                    "SELECT chunk_id, chunk_json FROM chunks ORDER BY chunk_id"
                ).fetchall()
                physical_identity = self.lexical_index_identity()
                if (
                    physical_identity is None
                    or physical_identity != _legacy_index_digest(rows)
                ):
                    raise LexicalIndexError(
                        "lexical index is missing or stale; rebuild it before retrieval"
                    )
                if (
                    request.expected_index_identity
                    and request.expected_index_identity != physical_identity
                ):
                    raise LexicalIndexError(
                        "expected legacy index identity differs from stored index"
                    )
                table = "chunk_fts"
                config_id = None
                chunking_id = request.chunking_configuration_id
                if chunking_id is not None:
                    raise LexicalIndexError(
                        "legacy index does not support chunking-configuration isolation"
                    )
                freshness = "legacy_digest"
            else:
                descriptor_start = perf_counter()
                descriptor = self.get_index_descriptor(request.configuration_id)
                if (
                    request.chunking_configuration_id
                    and request.chunking_configuration_id
                    != descriptor.configuration.chunking_configuration_id
                ):
                    raise LexicalIndexError("requested chunking configuration mismatch")
                if descriptor.built_generation != self.chunk_generation(
                    descriptor.configuration.chunking_configuration_id
                ):
                    raise LexicalIndexError(
                        "lexical index is stale; rebuild it before retrieval"
                    )
                if (
                    request.expected_index_identity
                    and request.expected_index_identity != descriptor.index_identity
                ):
                    raise LexicalIndexError(
                        "expected index identity differs from descriptor"
                    )
                table = self._physical_table(request.configuration_id)
                config_id = descriptor.configuration.configuration_id
                chunking_id = descriptor.configuration.chunking_configuration_id
                physical_identity = descriptor.index_identity
                freshness = "generation_match"
                descriptor_duration = perf_counter() - descriptor_start
                exists = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                    (table,),
                ).fetchone()
                if exists is None:
                    raise LexicalIndexError("physical lexical index is missing")
            if request.configuration_id == INDEX_ID:
                descriptor_duration = perf_counter() - descriptor_started

            config_filter = (
                "" if chunking_id is None else " AND c.chunking_configuration_id=?"
            )
            common_params = [request.collection_id]
            if chunking_id is not None:
                common_params.append(chunking_id)
            if not terms:
                candidate_count = document_candidate_count = 0
                passage_rows = document_rows = []
                match_duration = aggregate_duration = 0.0
                candidate_count_duration = passage_ranking_duration = 0.0
            else:
                base = (
                    f'FROM "{table}" CROSS JOIN chunks c ON c.chunk_id="{table}".chunk_id '
                    "JOIN collection_membership m ON m.document_id=c.document_id AND m.revision_id=c.revision_id "
                    f'WHERE "{table}" MATCH ? AND m.collection_id=?{config_filter}'
                )
                params = [match, *common_params]
                match_started = perf_counter()
                count_started = perf_counter()
                candidate_count = connection.execute(
                    f"SELECT count(*) {base}", params
                ).fetchone()[0]
                document_candidate_count = connection.execute(
                    f"SELECT count(DISTINCT c.document_id) {base}", params
                ).fetchone()[0]
                candidate_count_duration = perf_counter() - count_started
                canonical = (
                    "c.document_id, c.revision_id, json_extract(c.chunk_json,'$.section_id'), "
                    "json_extract(c.chunk_json,'$.start_offset'), json_extract(c.chunk_json,'$.end_offset'), c.chunk_id"
                )
                rank_started = perf_counter()
                passage_rows = connection.execute(
                    f'SELECT "{table}".chunk_id, bm25("{table}") AS score, d.current_metadata_snapshot_id {base.replace("WHERE", "JOIN documents d ON d.document_id=c.document_id WHERE")} '
                    + (
                        f"ORDER BY score ASC, {canonical}"
                        if request.query_policy_id == "unicode_alnum_or_exact_dedup_v1"
                        else f'ORDER BY score ASC, "{table}".chunk_id ASC'
                    )
                    + " LIMIT ?",
                    (*params, request.top_k),
                ).fetchall()
                passage_ranking_duration = perf_counter() - rank_started
                match_duration = perf_counter() - match_started
                if request.document_top_k is not None:
                    aggregate_started = perf_counter()
                    document_rows = connection.execute(
                        f'WITH matched AS (SELECT c.chunk_id, c.document_id, c.revision_id, json_extract(c.chunk_json,\'$.section_id\') AS section_id, json_extract(c.chunk_json,\'$.start_offset\') AS start_offset, json_extract(c.chunk_json,\'$.end_offset\') AS end_offset, bm25("{table}") AS score FROM "{table}" CROSS JOIN chunks c ON c.chunk_id="{table}".chunk_id JOIN collection_membership m ON m.document_id=c.document_id AND m.revision_id=c.revision_id WHERE "{table}" MATCH ? AND m.collection_id=?{config_filter}), ranked AS (SELECT matched.*, ROW_NUMBER() OVER (PARTITION BY document_id ORDER BY score ASC, document_id, revision_id, section_id, start_offset, end_offset, chunk_id) AS within_document_rank FROM matched) SELECT ranked.chunk_id, ranked.score, d.current_metadata_snapshot_id FROM ranked JOIN documents d ON d.document_id=ranked.document_id WHERE within_document_rank=1 ORDER BY ranked.score ASC, ranked.document_id, ranked.revision_id, ranked.section_id, ranked.start_offset, ranked.end_offset, ranked.chunk_id LIMIT ?',
                        (*params, request.document_top_k),
                    ).fetchall()
                    aggregate_duration = perf_counter() - aggregate_started
                else:
                    document_rows = []
                    aggregate_duration = 0.0

            result_started = perf_counter()

            def passage_hit(row, rank):
                return RankedRetrievalHit(
                    rank=rank,
                    chunk=self.get_chunk(
                        row["chunk_id"], row["current_metadata_snapshot_id"]
                    ),
                    score=row["score"],
                    retrieval_method="sqlite_fts5_bm25_literal_v1",
                )

            hits = tuple(
                passage_hit(row, rank) for rank, row in enumerate(passage_rows, 1)
            )
            doc_hits = tuple(
                RankedDocumentHit(
                    rank=rank,
                    document_id=hit.chunk.source.provider_source_id,
                    canonical_document_id=hit.chunk.document_id,
                    score=hit.score,
                    best_chunk=hit,
                )
                for rank, row in enumerate(document_rows, 1)
                for hit in (passage_hit(row, rank),)
            )
            result_construction_duration = perf_counter() - result_started
            result = RetrievalResult(
                request=request,
                hits=hits,
                candidate_count=candidate_count,
                document_candidate_count=(
                    document_candidate_count
                    if request.document_top_k is not None
                    else None
                ),
                elapsed_seconds=perf_counter() - started,
                index_identity=physical_identity,
                query_terms=terms,
                chunking_configuration_id=chunking_id,
                freshness_validation=freshness,
                document_hits=doc_hits,
                retrieval_configuration_id=self._retrieval_configuration_id(
                    policy.configuration_id, physical_identity
                ),
                lexical_index_configuration_id=config_id,
                query_policy_id=policy.policy_id,
                query_policy_identity=policy.configuration_id,
                lexical_timings=LexicalRetrievalTimings(
                    query_preparation_seconds=prep_duration,
                    descriptor_and_freshness_seconds=descriptor_duration,
                    matching_and_ranking_seconds=match_duration,
                    candidate_count_seconds=candidate_count_duration if terms else None,
                    passage_ranking_seconds=passage_ranking_duration if terms else None,
                    document_aggregation_seconds=aggregate_duration
                    if request.document_top_k is not None
                    else None,
                    result_construction_seconds=result_construction_duration,
                    total_seconds=perf_counter() - started,
                ),
            )
            if owns_transaction:
                connection.commit()
            return result
        except Exception:
            if owns_transaction:
                connection.rollback()
            raise

    def _retrieve_configured(self, request: RetrievalRequest) -> RetrievalResult:
        started = perf_counter()
        connection = self.connection
        connection.execute("BEGIN")
        try:
            self.get_collection(request.collection_id)
            descriptor_row = connection.execute(
                "SELECT configuration_json, descriptor_json, physical_table_name FROM lexical_index_descriptors WHERE configuration_id=?",
                (request.configuration_id,),
            ).fetchone()
            if descriptor_row is None:
                raise LexicalIndexError(
                    f"lexical index descriptor is missing: {request.configuration_id}"
                )
            configuration = LexicalIndexConfiguration.model_validate_json(
                descriptor_row["configuration_json"]
            )
            descriptor = LexicalIndexDescriptor.model_validate_json(
                descriptor_row["descriptor_json"]
            )
            if configuration.configuration_id != request.configuration_id:
                raise LexicalIndexError("index configuration identity mismatch")
            if descriptor.configuration != configuration:
                raise LexicalIndexError("index descriptor configuration mismatch")
            if descriptor.index_identity != _digest(
                "idx",
                (configuration.configuration_id, descriptor.canonical_chunk_set_sha256),
            ):
                raise LexicalIndexError(
                    "descriptor semantic index identity is inconsistent"
                )
            if (
                request.chunking_configuration_id is not None
                and request.chunking_configuration_id
                != configuration.chunking_configuration_id
            ):
                raise LexicalIndexError("requested chunking configuration mismatch")
            current_generation = self.chunk_generation(
                configuration.chunking_configuration_id
            )
            if descriptor.built_generation != current_generation:
                raise LexicalIndexError(
                    "lexical index is stale; rebuild it before retrieval"
                )
            if (
                request.expected_index_identity is not None
                and request.expected_index_identity != descriptor.index_identity
            ):
                raise LexicalIndexError(
                    "expected index identity differs from descriptor"
                )
            table = descriptor_row["physical_table_name"]
            if table != self._physical_table(request.configuration_id):
                raise LexicalIndexError("physical index descriptor is inconsistent")
            physical = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
            ).fetchone()
            if physical is None:
                raise LexicalIndexError("physical lexical index is missing")
            terms = literal_query_terms(request.query)
            if not terms:
                result = RetrievalResult(
                    request=request,
                    hits=(),
                    candidate_count=0,
                    elapsed_seconds=perf_counter() - started,
                    index_identity=descriptor.index_identity,
                    query_terms=(),
                    chunking_configuration_id=configuration.chunking_configuration_id,
                    freshness_validation="generation_match",
                )
                connection.commit()
                return result
            match = " AND ".join('"' + term.replace('"', '""') + '"' for term in terms)
            base = (
                f'FROM "{table}" CROSS JOIN chunks c ON c.chunk_id="{table}".chunk_id '
                "JOIN collection_membership m ON m.document_id=c.document_id AND m.revision_id=c.revision_id "
                f'WHERE "{table}" MATCH ? AND m.collection_id=? AND c.chunking_configuration_id=?'
            )
            candidate_count = connection.execute(
                f"SELECT count(*) {base}",
                (match, request.collection_id, configuration.chunking_configuration_id),
            ).fetchone()[0]
            records = connection.execute(
                f'SELECT "{table}".chunk_id, bm25("{table}") AS score, d.current_metadata_snapshot_id {base.replace("WHERE", "JOIN documents d ON d.document_id=c.document_id WHERE")} ORDER BY score ASC, "{table}".chunk_id ASC LIMIT ?',
                (
                    match,
                    request.collection_id,
                    configuration.chunking_configuration_id,
                    request.top_k,
                ),
            ).fetchall()
            hits = tuple(
                RankedRetrievalHit(
                    rank=rank,
                    chunk=self.get_chunk(
                        row["chunk_id"], row["current_metadata_snapshot_id"]
                    ),
                    score=row["score"],
                )
                for rank, row in enumerate(records, 1)
            )
            result = RetrievalResult(
                request=request,
                hits=hits,
                candidate_count=candidate_count,
                elapsed_seconds=perf_counter() - started,
                index_identity=descriptor.index_identity,
                query_terms=terms,
                chunking_configuration_id=configuration.chunking_configuration_id,
                freshness_validation="generation_match",
            )
            connection.commit()
            return result
        except Exception:
            connection.rollback()
            raise
