"""Persistent document-vector materialization and exact dense retrieval."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import OrderedDict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    ValidationError,
    model_validator,
)

from aion.retrieval.corpus import CorpusChunk, Identity, _digest
from aion.retrieval.embeddings import (
    EmbeddingProvider,
    EmbeddingSpaceConfig,
)
from aion.retrieval.results import (
    RankedDocumentHit,
    RankedRetrievalHit,
    RetrievalRequest,
    RetrievalResult,
    RetrievalStageTimings,
)

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
VECTOR_FORMAT = "little_endian_float32_v1"
UNIT_NORM_TOLERANCE = 1e-4


class DenseIndexError(RuntimeError):
    """Structured dense cache, descriptor, or retrieval lifecycle failure."""


def _identity(prefix: str, payload: object) -> str:
    value = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return f"{prefix}:{hashlib.sha256(value.encode()).hexdigest()}"


class EmbeddingInputIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    input_identity: Identity
    embedding_space_id: NonEmpty
    encoding_role: Literal["document", "query"]
    encoded_input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    identity_policy: Literal["exact_encoded_text_and_role_v1"] = (
        "exact_encoded_text_and_role_v1"
    )

    @classmethod
    def create(
        cls, space_id: str, role: Literal["document", "query"], encoded_text: str
    ) -> EmbeddingInputIdentity:
        text_fingerprint = hashlib.sha256(encoded_text.encode("utf-8")).hexdigest()
        return cls(
            input_identity=_identity("ein", (space_id, role, text_fingerprint)),
            embedding_space_id=space_id,
            encoding_role=role,
            encoded_input_sha256=text_fingerprint,
        )


class PreparedDenseQuery(BaseModel):
    """Validated transient vector supplied to the canonical dense retriever.

    ``encoding_role`` records how the text was encoded. Query and document
    inputs may score the same index only when their complete embedding-space
    identities match; role compatibility is an experiment choice, not a claim
    that the two encodings have equivalent retrieval behavior.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    space_identity: NonEmpty
    embedding_input: EmbeddingInputIdentity
    encoding_role: Literal["query", "document"]
    vectors: tuple[tuple[FiniteFloat, ...], ...] = Field(min_length=1, max_length=1)
    dimensions: int = Field(gt=0)
    elapsed_seconds: FiniteFloat = Field(ge=0)
    provider_duration_seconds: FiniteFloat | None = Field(default=None, ge=0)
    model_load_duration_seconds: FiniteFloat | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def vector_matches_identity_and_space(self):
        vector = self.vectors[0]
        if len(vector) != self.dimensions:
            raise ValueError(
                "prepared vector dimension differs from declared dimension"
            )
        if self.embedding_input.embedding_space_id != self.space_identity:
            raise ValueError("prepared input belongs to a different embedding space")
        if self.embedding_input.encoding_role != self.encoding_role:
            raise ValueError("prepared input role differs from declared encoding role")
        norm = math.sqrt(math.fsum(value * value for value in vector))
        if not math.isfinite(norm) or abs(norm - 1.0) > UNIT_NORM_TOLERANCE:
            raise ValueError("prepared dense vector must be finite and unit normalized")
        return self


class CachedVectorMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    vector_identity: Identity
    embedding_space_id: NonEmpty
    input_identity: Identity
    encoded_input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    encoding_role: Literal["document", "query"]
    dimensions: int = Field(gt=0)
    numeric_representation: Literal["float32"]
    normalization_policy: NonEmpty
    vector_format: Literal["little_endian_float32_v1"]
    vector_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    byte_length: int = Field(gt=0)


class ChunkVectorMapping(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: Identity
    chunking_configuration_id: Identity
    embedding_space_id: NonEmpty
    input_identity: Identity
    vector_identity: Identity


class MaterializationObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requested_chunks: int = Field(ge=0)
    unique_inputs: int = Field(ge=0)
    existing_cache_hits: int = Field(ge=0)
    cache_misses: int = Field(ge=0)
    newly_embedded_vectors: int = Field(ge=0)
    reused_vectors: int = Field(ge=0)
    new_chunk_vector_mappings: int = Field(ge=0)
    inference_calls: int = Field(ge=0)
    inference_duration_seconds: FiniteFloat = Field(ge=0)
    materialization_duration_seconds: FiniteFloat = Field(ge=0)
    raw_vector_bytes_written: int = Field(ge=0)
    storage_observation_status: Literal["measured", "unavailable"]
    database_bytes_after: int | None = Field(default=None, ge=0)


class EmbeddingMaterializationOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    embedding_space_id: NonEmpty
    chunking_configuration_id: Identity
    captured_chunk_generation: int = Field(ge=0)
    complete: bool
    observation: MaterializationObservation


class DenseIndexConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chunking_configuration_id: Identity
    embedding_space_id: NonEmpty
    similarity_algorithm: Literal["normalized_float32_dot_product_v1"] = (
        "normalized_float32_dot_product_v1"
    )
    numeric_scoring: Literal["float32_matrix_vector_v1"] = "float32_matrix_vector_v1"
    normalization_policy: Literal["l2_after_float32_v1"] = "l2_after_float32_v1"
    collection_eligibility: Literal["selected_revision_per_document_v1"] = (
        "selected_revision_per_document_v1"
    )
    canonical_chunk_set_scope: Literal[
        "all_retained_revisions_for_chunking_configuration_v1"
    ] = "all_retained_revisions_for_chunking_configuration_v1"
    ranking_tie_break_policy: Literal["canonical_provenance_order_v1"] = (
        "canonical_provenance_order_v1"
    )
    algorithm_version: Literal["numpy_exact_dense_v1"] = "numpy_exact_dense_v1"

    @property
    def configuration_id(self) -> str:
        return _digest("dcfg", self.model_dump(mode="json"))


class DenseIndexDescriptor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    configuration: DenseIndexConfiguration
    built_chunk_generation: int = Field(ge=0)
    built_mapping_generation: int = Field(ge=0)
    canonical_mapping_vector_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    index_identity: Identity
    built_at: datetime
    build_duration_seconds: FiniteFloat = Field(ge=0)
    lifecycle_state: Literal["ready"] = "ready"

    @classmethod
    def create(
        cls,
        configuration: DenseIndexConfiguration,
        chunk_generation: int,
        mapping_generation: int,
        mapping_vector_sha256: str,
        build_duration_seconds: float,
    ) -> DenseIndexDescriptor:
        return cls(
            configuration=configuration,
            built_chunk_generation=chunk_generation,
            built_mapping_generation=mapping_generation,
            canonical_mapping_vector_sha256=mapping_vector_sha256,
            index_identity=_digest(
                "didx", (configuration.configuration_id, mapping_vector_sha256)
            ),
            built_at=datetime.now(UTC),
            build_duration_seconds=build_duration_seconds,
        )


class DenseIndexAuditResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    configuration_id: str
    passed: bool
    checked_mappings: int
    elapsed_seconds: FiniteFloat = Field(ge=0)
    issues: tuple[str, ...] = ()


class _DenseCandidateSnapshot:
    """Validated immutable vector/canonical candidate data for one index."""

    def __init__(self, descriptor, chunks, matrix, index_by_chunk_id, byte_size):
        self.descriptor = descriptor
        self.chunks = chunks
        self.matrix = matrix
        self.index_by_chunk_id = index_by_chunk_id
        self.byte_size = byte_size


class DenseIndexManager:
    """SQLite-backed exact vectors and descriptor lifecycle over a corpus store.

    The process-local two-entry snapshot LRU admits snapshots by an estimated
    payload limit (matrix, encoded text, and a fixed per-chunk allowance). This
    estimate is not a hard retained-process or peak-memory bound. A snapshot
    above the estimate limit can still be built and used for one retrieval.
    """

    def __init__(self, corpus_store, provider: EmbeddingProvider | None = None):
        self.store = corpus_store
        self.connection = corpus_store.connection
        self.embedding_provider = provider
        # At most two exact, already validated matrices and their immutable
        # canonical chunk metadata are retained per manager. SQLite remains
        # authoritative; each call checks descriptor/generations and reads
        # current collection membership and current metadata IDs.
        self._snapshot_cache: OrderedDict[str, _DenseCandidateSnapshot] = OrderedDict()
        self._snapshot_cache_bytes = 0
        self._snapshot_cache_entry_limit = 2
        # Admission estimate, not a process-memory cap; see class docstring.
        self._snapshot_cache_byte_limit = 256 * 1024 * 1024

    def clear_snapshot_cache(self) -> None:
        self._snapshot_cache.clear()
        self._snapshot_cache_bytes = 0

    def _cache_snapshot(self, configuration_id, snapshot):
        prior = self._snapshot_cache.pop(configuration_id, None)
        if prior is not None:
            self._snapshot_cache_bytes -= prior.byte_size
        if snapshot.byte_size > self._snapshot_cache_byte_limit:
            return
        self._snapshot_cache[configuration_id] = snapshot
        self._snapshot_cache_bytes += snapshot.byte_size
        while (
            len(self._snapshot_cache) > self._snapshot_cache_entry_limit
            or self._snapshot_cache_bytes > self._snapshot_cache_byte_limit
        ):
            _, evicted = self._snapshot_cache.popitem(last=False)
            self._snapshot_cache_bytes -= evicted.byte_size

    def _build_candidate_snapshot(self, descriptor, space):
        configuration = descriptor.configuration
        rows = self.connection.execute(
            "SELECT c.chunk_id, c.document_id, c.revision_id, c.section_id, c.chunk_json, c.chunking_configuration_id, m.chunking_configuration_id AS mapping_chunking_configuration_id, m.input_identity, m.vector_identity, v.embedding_space_id, v.input_identity AS vector_input_identity, v.encoded_input_sha256, v.encoding_role, v.dimensions, v.numeric_representation, v.normalization_policy, v.vector_format, v.vector_blob, v.vector_sha256, length(v.vector_blob) AS byte_length FROM chunks c JOIN chunk_vector_mappings m ON m.chunk_id=c.chunk_id AND m.embedding_space_id=? JOIN embedding_vectors v ON v.vector_identity=m.vector_identity WHERE c.chunking_configuration_id=? ORDER BY c.chunk_id",
            (
                configuration.embedding_space_id,
                configuration.chunking_configuration_id,
            ),
        ).fetchall()
        chunks = []
        arrays = []
        digest_rows = []
        revision_cache = {}
        section_hashes = {}
        for row in rows:
            try:
                chunk = self.store.get_chunk(row["chunk_id"])
            except (ValidationError, ValueError) as error:
                raise DenseIndexError(
                    "stored canonical chunk is malformed during snapshot construction"
                ) from error
            try:
                if chunk.revision_id not in revision_cache:
                    revision_cache[chunk.revision_id] = self.store.get_revision(
                        chunk.revision_id
                    )
                    section_hashes[chunk.revision_id] = (
                        self.store._section_fingerprints(
                            revision_cache[chunk.revision_id]
                        )
                    )
                revision = revision_cache[chunk.revision_id]
                self.store._verify_canonical_chunk(
                    chunk.model_copy(
                        update={"metadata_snapshot_id": None, "source": revision.source}
                    ),
                    row,
                    revision,
                    section_hashes[chunk.revision_id][chunk.section_id],
                )
            except ValueError as error:
                raise DenseIndexError(
                    "canonical chunk provenance validation failed during snapshot construction"
                ) from error
            expected_input = EmbeddingInputIdentity.create(
                space.identity, "document", self._encoded_document(space, chunk.text)
            )
            if (
                row["input_identity"] != expected_input.input_identity
                or row["vector_input_identity"] != row["input_identity"]
                or row["mapping_chunking_configuration_id"]
                != configuration.chunking_configuration_id
            ):
                raise DenseIndexError(
                    "chunk vector mapping does not match its exact encoded text"
                )
            blob = bytes(row["vector_blob"])
            metadata = CachedVectorMetadata(
                vector_identity=row["vector_identity"],
                embedding_space_id=row["embedding_space_id"],
                input_identity=row["input_identity"],
                encoded_input_sha256=row["encoded_input_sha256"],
                encoding_role=row["encoding_role"],
                dimensions=row["dimensions"],
                numeric_representation=row["numeric_representation"],
                normalization_policy=row["normalization_policy"],
                vector_format=row["vector_format"],
                vector_sha256=row["vector_sha256"],
                byte_length=row["byte_length"],
            )
            self._validate_cached_metadata(metadata, blob, space, expected_input)
            digest_rows.append(
                (chunk.chunk_id, row["vector_identity"], row["vector_sha256"])
            )
            chunks.append(chunk.model_copy(update={"metadata_snapshot_id": None}))
            arrays.append(self._decode_vector(blob, row["dimensions"]))
        digest_rows.sort(key=lambda item: item[0])
        digest = hashlib.sha256(
            json.dumps(digest_rows, separators=(",", ":")).encode()
        ).hexdigest()
        if digest != descriptor.canonical_mapping_vector_sha256:
            raise DenseIndexError(
                "persistent dense mappings do not match the descriptor identity"
            )
        matrix = (
            np.stack(arrays).astype(np.float32, copy=False)
            if arrays
            else np.empty((0, space.dimensions), dtype=np.float32)
        )
        index = {chunk.chunk_id: position for position, chunk in enumerate(chunks)}
        size = matrix.nbytes + sum(
            len(chunk.text.encode("utf-8")) + 256 for chunk in chunks
        )
        return _DenseCandidateSnapshot(descriptor, tuple(chunks), matrix, index, size)

    @staticmethod
    def _encoded_document(space: EmbeddingSpaceConfig, text: str) -> str:
        return f"{space.document_prefix}{text}"

    @staticmethod
    def _vector_identity(space_id: str, input_id: str) -> str:
        return _identity("vec", (space_id, input_id))

    @staticmethod
    def _encode_vector(vector: Sequence[float], space: EmbeddingSpaceConfig) -> bytes:
        array = np.asarray(vector, dtype=np.dtype("<f4"))
        if array.ndim != 1 or array.size != space.dimensions:
            raise DenseIndexError("dimension_mismatch: vector has invalid shape")
        if not np.isfinite(array).all():
            raise DenseIndexError("invalid_vector: non-finite coordinate")
        norm = float(np.linalg.norm(array.astype(np.float64)))
        if not math.isfinite(norm) or norm == 0:
            raise DenseIndexError("zero_norm: vector norm must be positive")
        if abs(norm - 1.0) > UNIT_NORM_TOLERANCE:
            raise DenseIndexError(
                "normalization_violation: vector is not unit normalized"
            )
        return array.tobytes(order="C")

    @staticmethod
    def _decode_vector(blob: bytes, dimensions: int) -> np.ndarray:
        expected_bytes = dimensions * 4
        if len(blob) != expected_bytes:
            raise DenseIndexError("malformed_vector_blob: byte length mismatch")
        array = np.frombuffer(blob, dtype=np.dtype("<f4"))
        if array.size != dimensions or not np.isfinite(array).all():
            raise DenseIndexError("malformed_vector_blob: invalid float32 data")
        norm = float(np.linalg.norm(array.astype(np.float64)))
        if norm == 0 or not math.isfinite(norm):
            raise DenseIndexError("zero_norm: stored vector norm must be positive")
        if abs(norm - 1.0) > UNIT_NORM_TOLERANCE:
            raise DenseIndexError("normalization_violation: stored vector is not unit")
        return array

    def _ensure_space(self, space: EmbeddingSpaceConfig) -> None:
        space_id = space.identity
        encoded = space.model_dump_json()
        row = self.connection.execute(
            "SELECT space_json FROM embedding_spaces WHERE embedding_space_id=?",
            (space_id,),
        ).fetchone()
        if (
            row is not None
            and EmbeddingSpaceConfig.model_validate_json(row[0]) != space
        ):
            raise DenseIndexError("embedding-space identity collision or corruption")
        with self.connection:
            self.connection.execute(
                "INSERT OR IGNORE INTO embedding_spaces VALUES (?, ?)",
                (space_id, encoded),
            )

    def _mapping_generation(self, config_id: str) -> int:
        row = self.connection.execute(
            "SELECT generation FROM dense_mapping_generations WHERE configuration_id=?",
            (config_id,),
        ).fetchone()
        return int(row[0]) if row else 0

    def current_mapping_generation(self, configuration_id: str) -> int:
        """Expose the persisted generation used by descriptor freshness checks."""
        return self._mapping_generation(configuration_id)

    def _bump_mapping_generation(self, config_id: str) -> None:
        self.connection.execute(
            "INSERT INTO dense_mapping_generations VALUES (?, 1) ON CONFLICT(configuration_id) DO UPDATE SET generation=generation+1",
            (config_id,),
        )

    def _get_cached_vector(
        self,
        vector_id: str,
        space: EmbeddingSpaceConfig,
        input_identity: EmbeddingInputIdentity,
    ) -> tuple[CachedVectorMetadata, bytes] | None:
        row = self.connection.execute(
            "SELECT *, length(vector_blob) AS byte_length FROM embedding_vectors WHERE vector_identity=?",
            (vector_id,),
        ).fetchone()
        if row is None:
            return None
        metadata = CachedVectorMetadata(
            vector_identity=row["vector_identity"],
            embedding_space_id=row["embedding_space_id"],
            input_identity=row["input_identity"],
            encoded_input_sha256=row["encoded_input_sha256"],
            encoding_role=row["encoding_role"],
            dimensions=row["dimensions"],
            numeric_representation=row["numeric_representation"],
            normalization_policy=row["normalization_policy"],
            vector_format=row["vector_format"],
            vector_sha256=row["vector_sha256"],
            byte_length=row["byte_length"],
        )
        blob = bytes(row["vector_blob"])
        self._validate_cached_metadata(metadata, blob, space, input_identity)
        return metadata, blob

    @staticmethod
    def _validate_cached_metadata(
        metadata: CachedVectorMetadata,
        blob: bytes,
        space: EmbeddingSpaceConfig,
        input_identity: EmbeddingInputIdentity,
    ) -> None:
        expected_vector_id = DenseIndexManager._vector_identity(
            space.identity, input_identity.input_identity
        )
        if (
            metadata.vector_identity != expected_vector_id
            or metadata.embedding_space_id != space.identity
            or metadata.input_identity != input_identity.input_identity
            or metadata.encoded_input_sha256 != input_identity.encoded_input_sha256
            or metadata.encoding_role != input_identity.encoding_role
            or metadata.dimensions != space.dimensions
            or metadata.numeric_representation != space.numeric_representation
            or metadata.normalization_policy != space.normalization_policy
            or metadata.byte_length != len(blob)
            or metadata.byte_length != space.dimensions * 4
            or hashlib.sha256(blob).hexdigest() != metadata.vector_sha256
        ):
            raise DenseIndexError("cached_vector_integrity_failure: metadata mismatch")
        DenseIndexManager._decode_vector(blob, space.dimensions)

    def materialize_embeddings(
        self,
        space: EmbeddingSpaceConfig,
        provider: EmbeddingProvider,
        chunking_configuration_id: str,
        *,
        batch_size: int = 32,
    ) -> EmbeddingMaterializationOutcome:
        if batch_size < 1 or batch_size > 256:
            raise ValueError("batch_size must be between 1 and 256")
        if provider.space.identity != space.identity:
            raise DenseIndexError("provider embedding space does not match request")
        started = perf_counter()
        self._ensure_space(space)
        chunk_generation = self.store.chunk_generation(chunking_configuration_id)
        rows = self.connection.execute(
            "SELECT chunk_id FROM chunks WHERE chunking_configuration_id=? ORDER BY chunk_id",
            (chunking_configuration_id,),
        ).fetchall()
        chunks = tuple(self.store.get_chunk(row[0]) for row in rows)
        revision_cache = {}
        section_fingerprints = {}
        for chunk in chunks:
            if chunk.revision_id not in revision_cache:
                revision_cache[chunk.revision_id] = self.store.get_revision(
                    chunk.revision_id
                )
                section_fingerprints[chunk.revision_id] = (
                    self.store._section_fingerprints(revision_cache[chunk.revision_id])
                )
            self.store._verify_canonical_chunk(
                chunk,
                revision=revision_cache[chunk.revision_id],
                section_sha256=section_fingerprints[chunk.revision_id][
                    chunk.section_id
                ],
            )
        initial_mapping_count = int(
            self.connection.execute(
                "SELECT COUNT(*) FROM chunk_vector_mappings WHERE chunking_configuration_id=? AND embedding_space_id=?",
                (chunking_configuration_id, space.identity),
            ).fetchone()[0]
        )
        unique: dict[str, tuple[EmbeddingInputIdentity, str, list[CorpusChunk]]] = {}
        for chunk in chunks:
            encoded = self._encoded_document(space, chunk.text)
            input_identity = EmbeddingInputIdentity.create(
                space.identity, "document", encoded
            )
            vector_id = self._vector_identity(
                space.identity, input_identity.input_identity
            )
            if vector_id not in unique:
                unique[vector_id] = (input_identity, encoded, [])
            unique[vector_id][2].append(chunk)

        hits = 0
        cached_mappings = []
        misses: list[tuple[str, EmbeddingInputIdentity, str, list[CorpusChunk]]] = []
        for vector_id, (input_identity, encoded, mapped_chunks) in unique.items():
            cached = self._get_cached_vector(vector_id, space, input_identity)
            if cached is None:
                misses.append((vector_id, input_identity, encoded, mapped_chunks))
            else:
                hits += 1
                cached_mappings.append((vector_id, input_identity, mapped_chunks))

        if cached_mappings:
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                if (
                    self.store.chunk_generation(chunking_configuration_id)
                    != chunk_generation
                ):
                    raise DenseIndexError(
                        "canonical chunk generation changed during materialization"
                    )
                for vector_id, input_identity, mapped_chunks in cached_mappings:
                    self._persist_mappings(
                        space,
                        chunking_configuration_id,
                        vector_id,
                        input_identity,
                        mapped_chunks,
                    )
                self.connection.commit()
            except Exception:
                self.connection.rollback()
                raise

        inference_calls = 0
        inference_duration = 0.0
        new_vectors = 0
        for offset in range(0, len(misses), batch_size):
            batch = misses[offset : offset + batch_size]
            result = provider.embed_document_batch(
                [item[2][len(space.document_prefix) :] for item in batch]
            )
            inference_calls += 1
            inference_duration += result.observation.wall_duration_seconds
            if (
                result.embedding_space_id != space.identity
                or result.mode != "documents"
            ):
                raise DenseIndexError(
                    "provider returned a result for an incompatible space"
                )
            if len(result.vectors) != len(batch) or len(
                result.encoded_input_sha256
            ) != len(batch):
                raise DenseIndexError("provider returned an incomplete embedding batch")
            prepared: list[
                tuple[str, EmbeddingInputIdentity, list[CorpusChunk], bytes]
            ] = []
            for item, fingerprint, vector in zip(
                batch, result.encoded_input_sha256, result.vectors, strict=True
            ):
                vector_id, input_identity, encoded, mapped_chunks = item
                if fingerprint != input_identity.encoded_input_sha256:
                    raise DenseIndexError(
                        "provider encoded input differs from cache identity"
                    )
                prepared.append(
                    (
                        vector_id,
                        input_identity,
                        mapped_chunks,
                        self._encode_vector(vector, space),
                    )
                )
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                current_generation = self.store.chunk_generation(
                    chunking_configuration_id
                )
                if current_generation != chunk_generation:
                    raise DenseIndexError(
                        "canonical chunk generation changed during materialization"
                    )
                for vector_id, input_identity, mapped_chunks, blob in prepared:
                    vector_hash = hashlib.sha256(blob).hexdigest()
                    self.connection.execute(
                        "INSERT OR IGNORE INTO embedding_vectors VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            vector_id,
                            space.identity,
                            input_identity.input_identity,
                            input_identity.encoded_input_sha256,
                            input_identity.encoding_role,
                            space.dimensions,
                            space.numeric_representation,
                            space.normalization_policy,
                            VECTOR_FORMAT,
                            vector_hash,
                            blob,
                        ),
                    )
                    cached = self._get_cached_vector(vector_id, space, input_identity)
                    if cached is None:
                        raise DenseIndexError("vector persistence failed validation")
                    new_vectors += int(
                        self.connection.execute("SELECT changes()").fetchone()[0] == 1
                    )
                    self._persist_mappings(
                        space,
                        chunking_configuration_id,
                        vector_id,
                        input_identity,
                        mapped_chunks,
                    )
                self.connection.commit()
            except Exception:
                self.connection.rollback()
                raise

        final_generation = self.store.chunk_generation(chunking_configuration_id)
        if final_generation != chunk_generation:
            raise DenseIndexError(
                "canonical chunk generation changed during materialization"
            )
        mapping_count = int(
            self.connection.execute(
                "SELECT COUNT(*) FROM chunk_vector_mappings WHERE chunking_configuration_id=? AND embedding_space_id=?",
                (chunking_configuration_id, space.identity),
            ).fetchone()[0]
        )
        complete = mapping_count == len(chunks)
        db_bytes = self._database_size_bytes()
        return EmbeddingMaterializationOutcome(
            embedding_space_id=space.identity,
            chunking_configuration_id=chunking_configuration_id,
            captured_chunk_generation=chunk_generation,
            complete=complete,
            observation=MaterializationObservation(
                requested_chunks=len(chunks),
                unique_inputs=len(unique),
                existing_cache_hits=hits,
                cache_misses=len(misses),
                newly_embedded_vectors=new_vectors,
                reused_vectors=len(chunks) - new_vectors,
                new_chunk_vector_mappings=max(0, mapping_count - initial_mapping_count),
                inference_calls=inference_calls,
                inference_duration_seconds=inference_duration,
                materialization_duration_seconds=perf_counter() - started,
                raw_vector_bytes_written=new_vectors * space.dimensions * 4,
                storage_observation_status="measured"
                if db_bytes is not None
                else "unavailable",
                database_bytes_after=db_bytes,
            ),
        )

    def _persist_mappings(
        self,
        space: EmbeddingSpaceConfig,
        chunking_configuration_id: str,
        vector_id: str,
        input_identity: EmbeddingInputIdentity,
        chunks: Sequence[CorpusChunk],
    ) -> None:
        inserted = 0
        for chunk in chunks:
            cursor = self.connection.execute(
                "INSERT OR IGNORE INTO chunk_vector_mappings VALUES (?, ?, ?, ?, ?)",
                (
                    chunk.chunk_id,
                    chunking_configuration_id,
                    space.identity,
                    input_identity.input_identity,
                    vector_id,
                ),
            )
            inserted += cursor.rowcount
        if inserted:
            configuration_id = DenseIndexConfiguration(
                chunking_configuration_id=chunking_configuration_id,
                embedding_space_id=space.identity,
            ).configuration_id
            self._bump_mapping_generation(configuration_id)

    def build_index(
        self, configuration: DenseIndexConfiguration
    ) -> DenseIndexDescriptor:
        started = perf_counter()
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            space_row = self.connection.execute(
                "SELECT space_json FROM embedding_spaces WHERE embedding_space_id=?",
                (configuration.embedding_space_id,),
            ).fetchone()
            if space_row is None:
                raise DenseIndexError(
                    "cannot build dense index: embedding space is missing"
                )
            space = EmbeddingSpaceConfig.model_validate_json(space_row[0])
            if space.identity != configuration.embedding_space_id:
                raise DenseIndexError(
                    "cannot build dense index: embedding space identity mismatch"
                )
            chunk_generation = self.store.chunk_generation(
                configuration.chunking_configuration_id
            )
            mapping_generation = self._mapping_generation(
                configuration.configuration_id
            )
            rows = self.connection.execute(
                "SELECT c.chunk_id, c.document_id, c.revision_id, c.section_id, c.chunk_json, c.chunking_configuration_id, m.chunking_configuration_id AS mapping_chunking_configuration_id, m.input_identity, m.vector_identity, v.vector_sha256, v.embedding_space_id, v.input_identity AS vector_input_identity, v.encoded_input_sha256, v.encoding_role, v.numeric_representation, v.normalization_policy, v.vector_format, v.vector_blob, v.dimensions, length(v.vector_blob) AS byte_length FROM chunks c LEFT JOIN chunk_vector_mappings m ON m.chunk_id=c.chunk_id AND m.embedding_space_id=? LEFT JOIN embedding_vectors v ON v.vector_identity=m.vector_identity WHERE c.chunking_configuration_id=? ORDER BY c.chunk_id",
                (
                    configuration.embedding_space_id,
                    configuration.chunking_configuration_id,
                ),
            ).fetchall()
            if any(row["vector_identity"] is None for row in rows):
                raise DenseIndexError(
                    "cannot build dense index: chunk vector mappings are incomplete"
                )
            digest_rows: list[tuple[str, str, str]] = []
            revisions = {}
            fingerprints = {}
            for row in rows:
                chunk = CorpusChunk.model_validate_json(row["chunk_json"])
                if chunk.revision_id not in revisions:
                    revisions[chunk.revision_id] = self.store.get_revision(
                        chunk.revision_id
                    )
                    fingerprints[chunk.revision_id] = self.store._section_fingerprints(
                        revisions[chunk.revision_id]
                    )
                self.store._verify_canonical_chunk(
                    chunk,
                    row,
                    revisions[chunk.revision_id],
                    fingerprints[chunk.revision_id][chunk.section_id],
                )
                blob = bytes(row["vector_blob"])
                vector_hash = hashlib.sha256(blob).hexdigest()
                if vector_hash != row["vector_sha256"]:
                    raise DenseIndexError(
                        "cannot build dense index: vector fingerprint mismatch"
                    )
                input_identity = EmbeddingInputIdentity(
                    input_identity=row["input_identity"],
                    embedding_space_id=configuration.embedding_space_id,
                    encoding_role="document",
                    encoded_input_sha256=self._encoded_document_hash_for_chunk(
                        configuration.embedding_space_id, chunk
                    ),
                )
                vector_id = self._vector_identity(
                    configuration.embedding_space_id, input_identity.input_identity
                )
                if (
                    vector_id != row["vector_identity"]
                    or row["embedding_space_id"] != configuration.embedding_space_id
                    or row["vector_input_identity"] != row["input_identity"]
                    or row["mapping_chunking_configuration_id"]
                    != configuration.chunking_configuration_id
                ):
                    raise DenseIndexError(
                        "cannot build dense index: mapping identity mismatch"
                    )
                metadata = CachedVectorMetadata(
                    vector_identity=row["vector_identity"],
                    embedding_space_id=row["embedding_space_id"],
                    input_identity=row["vector_input_identity"],
                    encoded_input_sha256=row["encoded_input_sha256"],
                    encoding_role=row["encoding_role"],
                    dimensions=row["dimensions"],
                    numeric_representation=row["numeric_representation"],
                    normalization_policy=row["normalization_policy"],
                    vector_format=row["vector_format"],
                    vector_sha256=row["vector_sha256"],
                    byte_length=row["byte_length"],
                )
                self._validate_cached_metadata(metadata, blob, space, input_identity)
                self._decode_vector(blob, row["dimensions"])
                digest_rows.append((chunk.chunk_id, vector_id, vector_hash))
            digest = hashlib.sha256(
                json.dumps(digest_rows, separators=(",", ":")).encode()
            ).hexdigest()
            descriptor = DenseIndexDescriptor.create(
                configuration,
                chunk_generation,
                mapping_generation,
                digest,
                perf_counter() - started,
            )
            self.connection.execute(
                "INSERT INTO dense_index_descriptors VALUES (?, ?, ?) ON CONFLICT(configuration_id) DO UPDATE SET configuration_json=excluded.configuration_json, descriptor_json=excluded.descriptor_json",
                (
                    configuration.configuration_id,
                    configuration.model_dump_json(),
                    descriptor.model_dump_json(),
                ),
            )
            self.connection.commit()
            return descriptor
        except Exception:
            self.connection.rollback()
            raise

    def _encoded_document_hash_for_chunk(
        self, space_id: str, chunk: CorpusChunk
    ) -> str:
        row = self.connection.execute(
            "SELECT space_json FROM embedding_spaces WHERE embedding_space_id=?",
            (space_id,),
        ).fetchone()
        if row is None:
            raise DenseIndexError("embedding space is not registered")
        space = EmbeddingSpaceConfig.model_validate_json(row[0])
        encoded = self._encoded_document(space, chunk.text)
        return hashlib.sha256(encoded.encode()).hexdigest()

    def get_descriptor(self, configuration_id: str) -> DenseIndexDescriptor:
        row = self.connection.execute(
            "SELECT configuration_json, descriptor_json FROM dense_index_descriptors WHERE configuration_id=?",
            (configuration_id,),
        ).fetchone()
        if row is None:
            raise DenseIndexError("dense index descriptor is missing")
        try:
            descriptor = DenseIndexDescriptor.model_validate_json(
                row["descriptor_json"]
            )
            configuration = DenseIndexConfiguration.model_validate_json(
                row["configuration_json"]
            )
        except ValidationError as error:
            raise DenseIndexError("dense index descriptor is malformed") from error
        if (
            configuration.configuration_id != configuration_id
            or descriptor.configuration != configuration
        ):
            raise DenseIndexError("dense index configuration identity mismatch")
        return descriptor

    def retrieve(
        self,
        request: RetrievalRequest,
        *,
        document_top_k: int | None = None,
        prepared_query=None,
        join_transaction: bool = False,
    ) -> RetrievalResult:
        if document_top_k is not None and not 1 <= document_top_k <= 1000:
            raise ValueError("document_top_k must be between 1 and 1000")
        started = perf_counter()
        self.store.get_collection(request.collection_id)
        descriptor = self.get_descriptor(request.configuration_id)
        if (
            request.expected_index_identity
            and descriptor.index_identity != request.expected_index_identity
        ):
            raise DenseIndexError("expected dense index identity does not match")
        configuration = descriptor.configuration
        if (
            request.chunking_configuration_id
            and request.chunking_configuration_id
            != configuration.chunking_configuration_id
        ):
            raise DenseIndexError(
                "requested chunking configuration does not match dense index"
            )
        space_row = self.connection.execute(
            "SELECT space_json FROM embedding_spaces WHERE embedding_space_id=?",
            (configuration.embedding_space_id,),
        ).fetchone()
        if space_row is None:
            raise DenseIndexError("dense index embedding space is missing")
        space = EmbeddingSpaceConfig.model_validate_json(space_row[0])
        if prepared_query is None:
            query_started = perf_counter()
            query_result = self._provider_for_space(space).embed_query_result(
                request.query
            )
            query_duration = perf_counter() - query_started
            if (
                query_result.embedding_space_id != space.identity
                or len(query_result.vectors) != 1
            ):
                raise DenseIndexError("query embedding result is incompatible")
            query_vector = query_result.vectors[0]
            provider_query_duration = query_result.observation.provider_duration_seconds
            provider_model_load_duration = (
                query_result.observation.model_load_duration_seconds
            )
        else:
            if (
                prepared_query.space_identity != space.identity
                or len(prepared_query.vectors) != 1
            ):
                raise DenseIndexError(
                    "prepared query embedding is incompatible with dense index"
                )
            query_duration = prepared_query.elapsed_seconds
            query_vector = prepared_query.vectors[0]
            if len(query_vector) != space.dimensions or any(
                not math.isfinite(float(value)) for value in query_vector
            ):
                raise DenseIndexError(
                    "prepared query vector has incompatible dimensions or values"
                )
            vector_norm = math.sqrt(
                math.fsum(float(value) * float(value) for value in query_vector)
            )
            if abs(vector_norm - 1.0) > UNIT_NORM_TOLERANCE:
                raise DenseIndexError("prepared query vector is not unit normalized")
            provider_query_duration = prepared_query.provider_duration_seconds
            provider_model_load_duration = prepared_query.model_load_duration_seconds
        load_started = perf_counter()
        if join_transaction and not self.connection.in_transaction:
            raise DenseIndexError("caller-owned retrieval transaction is not active")
        owns_transaction = not join_transaction
        if owns_transaction:
            self.connection.execute("BEGIN")
        try:
            freshness_started = perf_counter()
            current_descriptor = self.get_descriptor(request.configuration_id)
            current_chunk_generation = self.store.chunk_generation(
                configuration.chunking_configuration_id
            )
            current_mapping_generation = self._mapping_generation(
                configuration.configuration_id
            )
            if current_descriptor.index_identity != descriptor.index_identity or (
                current_chunk_generation,
                current_mapping_generation,
            ) != (
                descriptor.built_chunk_generation,
                descriptor.built_mapping_generation,
            ):
                raise DenseIndexError("dense index descriptor is stale or changed")
            freshness_duration = perf_counter() - freshness_started
            snapshot_started = perf_counter()
            snapshot = self._snapshot_cache.get(request.configuration_id)
            reused = (
                snapshot is not None
                and snapshot.descriptor.index_identity == descriptor.index_identity
                and snapshot.descriptor.built_chunk_generation
                == descriptor.built_chunk_generation
                and snapshot.descriptor.built_mapping_generation
                == descriptor.built_mapping_generation
            )
            if not reused:
                if snapshot is not None:
                    self._snapshot_cache.pop(request.configuration_id, None)
                    self._snapshot_cache_bytes -= snapshot.byte_size
                snapshot = self._build_candidate_snapshot(descriptor, space)
                self._cache_snapshot(request.configuration_id, snapshot)
            elif snapshot is not None:
                self._snapshot_cache.move_to_end(request.configuration_id)
            snapshot_build_duration = (
                perf_counter() - snapshot_started if not reused else None
            )
            eligibility_started = perf_counter()
            eligible_rows = self.connection.execute(
                "SELECT c.chunk_id, d.current_metadata_snapshot_id FROM chunks c JOIN chunk_vector_mappings m ON m.chunk_id=c.chunk_id AND m.embedding_space_id=? JOIN collection_membership cm ON cm.document_id=c.document_id AND cm.revision_id=c.revision_id AND cm.collection_id=? JOIN documents d ON d.document_id=c.document_id WHERE c.chunking_configuration_id=? ORDER BY c.document_id, c.revision_id, c.section_id, c.chunk_id",
                (
                    configuration.embedding_space_id,
                    request.collection_id,
                    configuration.chunking_configuration_id,
                ),
            ).fetchall()
            eligibility_duration = perf_counter() - eligibility_started
            metadata_ids = {}
            indices = []
            for row in eligible_rows:
                index = snapshot.index_by_chunk_id.get(row["chunk_id"])
                if index is None:
                    raise DenseIndexError(
                        "eligible mapping is absent from validated dense snapshot"
                    )
                indices.append(index)
                metadata_ids[row["chunk_id"]] = row["current_metadata_snapshot_id"]
            candidate_count = len(indices)
            load_duration = perf_counter() - load_started
            if candidate_count:
                query = np.asarray(query_vector, dtype=np.float32)
                score_started = perf_counter()
                scores = snapshot.matrix[indices] @ query
                similarity_duration = perf_counter() - score_started
                rank_started = perf_counter()
                canonical_scores = scores
                canonical_order = sorted(
                    range(candidate_count),
                    key=lambda pos: (
                        snapshot.chunks[indices[pos]].document_id,
                        snapshot.chunks[indices[pos]].revision_id,
                        snapshot.chunks[indices[pos]].section_id,
                        snapshot.chunks[indices[pos]].start_offset,
                        snapshot.chunks[indices[pos]].end_offset,
                        snapshot.chunks[indices[pos]].chunk_id,
                    ),
                )
                canonical_scores = scores[canonical_order]
                score_order = np.argsort(-canonical_scores, kind="stable")[
                    : request.top_k
                ]
                selected_positions = [
                    canonical_order[int(index)] for index in score_order
                ]
                order = [indices[position] for position in selected_positions]
                ranking_duration = perf_counter() - rank_started
            else:
                similarity_duration = 0.0
                ranking_duration = 0.0
                selected_positions = []
                order = []
            result_started = perf_counter()
            hits = tuple(
                RankedRetrievalHit(
                    rank=rank,
                    chunk=self.store.get_chunk(
                        snapshot.chunks[index].chunk_id,
                        metadata_ids[snapshot.chunks[index].chunk_id],
                    ),
                    score=float(scores[position]),
                    score_semantics="cosine_equivalent_normalized_dot_product_higher_is_better_v1",
                    retrieval_method="numpy_exact_dense_v1",
                )
                for rank, (index, position) in enumerate(
                    zip(order, selected_positions, strict=True), 1
                )
            )
            document_hits = ()
            document_aggregation_duration = 0.0
            if document_top_k is not None and candidate_count:
                document_started = perf_counter()
                document_best = {}
                for position in canonical_order:
                    candidate_index = indices[position]
                    chunk = snapshot.chunks[candidate_index]
                    current = document_best.get(chunk.document_id)
                    score = float(scores[position])
                    # Candidates are visited in canonical provenance order, so
                    # exact within-document ties retain the canonical first.
                    if current is None or score > current[0]:
                        document_best[chunk.document_id] = (score, candidate_index)
                ordered_documents = sorted(
                    document_best.items(),
                    key=lambda item: (
                        -item[1][0],
                        snapshot.chunks[item[1][1]].document_id,
                        snapshot.chunks[item[1][1]].revision_id,
                        snapshot.chunks[item[1][1]].section_id,
                        snapshot.chunks[item[1][1]].start_offset,
                        snapshot.chunks[item[1][1]].end_offset,
                        snapshot.chunks[item[1][1]].chunk_id,
                    ),
                )[:document_top_k]
                document_hits = tuple(
                    RankedDocumentHit(
                        rank=rank,
                        document_id=chunk.source.provider_source_id,
                        canonical_document_id=canonical_id,
                        score=score,
                        best_chunk=RankedRetrievalHit(
                            rank=rank,
                            chunk=self.store.get_chunk(
                                chunk.chunk_id, metadata_ids[chunk.chunk_id]
                            ),
                            score=score,
                            score_semantics="cosine_equivalent_normalized_dot_product_higher_is_better_v1",
                            retrieval_method="numpy_exact_dense_v1",
                        ),
                    )
                    for rank, (canonical_id, (score, chunk_index)) in enumerate(
                        ordered_documents, 1
                    )
                    for chunk in (snapshot.chunks[chunk_index],)
                )
                document_aggregation_duration = perf_counter() - document_started
            result_construction_duration = perf_counter() - result_started
            if owns_transaction:
                self.connection.commit()
        except Exception:
            if owns_transaction:
                self.connection.rollback()
            raise
        return RetrievalResult(
            request=request,
            hits=hits,
            candidate_count=candidate_count,
            elapsed_seconds=perf_counter() - started,
            index_identity=descriptor.index_identity,
            query_terms=(),
            chunking_configuration_id=configuration.chunking_configuration_id,
            freshness_validation="dense_generation_match",
            embedding_space_identity=configuration.embedding_space_id,
            stage_timings=RetrievalStageTimings(
                query_embedding_seconds=query_duration,
                candidate_loading_seconds=load_duration,
                similarity_seconds=similarity_duration,
                ranking_seconds=ranking_duration,
                provider_query_inference_seconds=provider_query_duration,
                provider_model_load_seconds=provider_model_load_duration,
                snapshot_build_seconds=snapshot_build_duration,
                eligibility_seconds=eligibility_duration,
                snapshot_reused=bool(reused),
                snapshot_memory_bytes=snapshot.byte_size,
                document_aggregation_seconds=document_aggregation_duration,
                result_construction_seconds=result_construction_duration,
                freshness_check_seconds=freshness_duration,
            ),
            document_hits=document_hits,
        )

    def retrieve_in_transaction(
        self,
        request: RetrievalRequest,
        *,
        prepared_query,
        document_top_k: int | None = None,
    ) -> RetrievalResult:
        """Run dense scoring in a caller-owned transaction after query embedding."""
        if not self.connection.in_transaction:
            raise DenseIndexError("caller-owned retrieval transaction is not active")
        return self.retrieve(
            request,
            document_top_k=document_top_k,
            prepared_query=prepared_query,
            join_transaction=True,
        )

    def _provider_for_space(self, space: EmbeddingSpaceConfig) -> EmbeddingProvider:
        provider = self.embedding_provider
        if provider is None or provider.space.identity != space.identity:
            raise DenseIndexError("no query embedding provider is bound to this space")
        return provider

    def audit_index(self, configuration_id: str) -> DenseIndexAuditResult:
        started = perf_counter()
        issues: list[str] = []
        checked = 0
        try:
            descriptor = self.get_descriptor(configuration_id)
            configuration = descriptor.configuration
            if (
                self.store.chunk_generation(configuration.chunking_configuration_id)
                != descriptor.built_chunk_generation
            ):
                issues.append("canonical chunk generation is stale")
            if (
                self._mapping_generation(configuration_id)
                != descriptor.built_mapping_generation
            ):
                issues.append("dense mapping generation is stale")
            rows = self.connection.execute(
                "SELECT c.chunk_id, c.chunk_json, c.document_id, c.revision_id, c.section_id, c.chunking_configuration_id, m.chunking_configuration_id AS mapping_chunking_configuration_id, m.input_identity AS mapping_input_identity, m.vector_identity AS mapping_vector_identity, v.*, length(v.vector_blob) AS byte_length FROM chunks c LEFT JOIN chunk_vector_mappings m ON m.chunk_id=c.chunk_id AND m.embedding_space_id=? LEFT JOIN embedding_vectors v ON v.vector_identity=m.vector_identity WHERE c.chunking_configuration_id=? ORDER BY c.chunk_id",
                (
                    configuration.embedding_space_id,
                    configuration.chunking_configuration_id,
                ),
            ).fetchall()
            digest_rows = []
            space_row = self.connection.execute(
                "SELECT space_json FROM embedding_spaces WHERE embedding_space_id=?",
                (configuration.embedding_space_id,),
            ).fetchone()
            if space_row is None:
                raise DenseIndexError("embedding space is missing")
            space = EmbeddingSpaceConfig.model_validate_json(space_row[0])
            for row in rows:
                try:
                    if row["mapping_vector_identity"] is None:
                        raise DenseIndexError("missing chunk vector mapping")
                    chunk = CorpusChunk.model_validate_json(row["chunk_json"])
                    self.store._verify_canonical_chunk(chunk, row)
                    blob = bytes(row["vector_blob"])
                    metadata = CachedVectorMetadata(
                        vector_identity=row["vector_identity"],
                        embedding_space_id=row["embedding_space_id"],
                        input_identity=row["input_identity"],
                        encoded_input_sha256=row["encoded_input_sha256"],
                        encoding_role=row["encoding_role"],
                        dimensions=row["dimensions"],
                        numeric_representation=row["numeric_representation"],
                        normalization_policy=row["normalization_policy"],
                        vector_format=row["vector_format"],
                        vector_sha256=row["vector_sha256"],
                        byte_length=row["byte_length"],
                    )
                    expected_input = EmbeddingInputIdentity.create(
                        space.identity,
                        "document",
                        self._encoded_document(space, chunk.text),
                    )
                    if (
                        row["mapping_input_identity"] != expected_input.input_identity
                        or row["input_identity"] != expected_input.input_identity
                        or row["mapping_vector_identity"] != row["vector_identity"]
                        or row["mapping_chunking_configuration_id"]
                        != configuration.chunking_configuration_id
                    ):
                        raise DenseIndexError(
                            "mapping identity disagrees with cached vector"
                        )
                    self._validate_cached_metadata(
                        metadata, blob, space, expected_input
                    )
                    checked += 1
                    digest_rows.append(
                        (
                            chunk.chunk_id,
                            metadata.vector_identity,
                            metadata.vector_sha256,
                        )
                    )
                except (
                    ValueError,
                    ValidationError,
                    DenseIndexError,
                    KeyError,
                    TypeError,
                ):
                    issues.append(
                        f"mapping {row['chunk_id']} failed integrity validation"
                    )
            digest = hashlib.sha256(
                json.dumps(digest_rows, separators=(",", ":")).encode()
            ).hexdigest()
            if digest != descriptor.canonical_mapping_vector_sha256:
                issues.append("canonical mapping/vector digest differs from descriptor")
            expected_identity = _digest("didx", (configuration_id, digest))
            if expected_identity != descriptor.index_identity:
                issues.append(
                    "dense index identity differs from canonical mapping/vector set"
                )
        except (DenseIndexError, sqlite3.Error, ValidationError) as error:
            issues.append(str(error))
        return DenseIndexAuditResult(
            configuration_id=configuration_id,
            passed=not issues,
            checked_mappings=checked,
            elapsed_seconds=perf_counter() - started,
            issues=tuple(issues),
        )

    def _database_size_bytes(self) -> int | None:
        if self.store.path == ":memory:":
            return None
        try:
            return sum(
                path.stat().st_size
                for path in (Path(self.store.path), Path(self.store.path + "-wal"))
                if path.exists()
            )
        except OSError:
            return None
