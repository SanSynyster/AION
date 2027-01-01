"""Canonical corpus records layered on AION's existing source contracts."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from hashlib import sha256
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_serializer,
    model_validator,
)

from aion.retrieval.documents import ContentSection, SourceReference

Identity = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]*:[0-9a-f]{64}$")]
NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _digest(prefix: str, payload: object) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return f"{prefix}:{sha256(encoded.encode('utf-8')).hexdigest()}"


class DocumentCollection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    collection_id: Identity
    name: NonEmpty
    description: str | None = None


class CanonicalDocument(BaseModel):
    """Logical document identity is the existing provider plus provider ID."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    document_id: Identity
    source: SourceReference

    @classmethod
    def from_source(cls, source: SourceReference) -> CanonicalDocument:
        return cls(
            document_id=_digest("doc", source.provider_scoped_identity), source=source
        )


class CanonicalizationProfile(BaseModel):
    """Versioned parser and normalization identity for canonical content."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    format: Literal["provided_sections", "html", "pdf", "markdown", "plain_text"]
    parser_version: NonEmpty
    normalization_version: NonEmpty
    maximum_input_bytes: int = Field(
        default=20 * 1024 * 1024, ge=1, le=100 * 1024 * 1024
    )
    maximum_characters: int = Field(default=250_000, ge=1, le=1_000_000)
    maximum_sections: int = Field(default=200, ge=1, le=1_000)
    maximum_pages: int = Field(default=100, ge=1, le=1_000)

    @property
    def profile_id(self) -> str:
        return _digest("can", self.model_dump(mode="json"))

    @classmethod
    def for_format(cls, format: str, **limits) -> CanonicalizationProfile:
        parsers = {
            "provided_sections": ("aion-sections-v1", "exact-sections-v1"),
            "html": ("beautifulsoup-html-parser-v1", "html-block-whitespace-v1"),
            "pdf": ("pypdf-page-text-v1", "pdf-page-strip-v1"),
            "markdown": ("aion-markdown-atx-v1", "utf8-exact-lines-v1"),
            "plain_text": ("aion-utf8-text-v1", "utf8-sig-preserve-newlines-v1"),
        }
        if format not in parsers:
            raise ValueError(f"unsupported canonicalization format: {format}")
        parser, normalization = parsers[format]
        return cls(
            format=format,
            parser_version=parser,
            normalization_version=normalization,
            **limits,
        )


class SourceMetadataSnapshot(BaseModel):
    """Immutable content-addressed semantic source metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    metadata_snapshot_id: Identity
    document_id: Identity
    source: SourceReference
    metadata_sha256: str

    @classmethod
    def create(
        cls, document: CanonicalDocument, source: SourceReference
    ) -> SourceMetadataSnapshot:
        if source.provider_scoped_identity != document.source.provider_scoped_identity:
            raise ValueError("metadata source does not match logical document")
        payload = source.model_dump(mode="json")
        digest = sha256(
            json.dumps(
                payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
        return cls(
            metadata_snapshot_id=_digest("meta", (document.document_id, digest)),
            document_id=document.document_id,
            source=source,
            metadata_sha256=digest,
        )


class IngestionManifest(BaseModel):
    """Non-identity extraction observations associated with an ingestion."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    profile_id: Identity
    input_format: str
    extraction_status: Literal["complete", "partial", "unavailable"]
    byte_count: int | None = Field(default=None, ge=0)
    source_bytes_sha256: str | None = None
    encoding: str | None = None
    extracted_characters: int = Field(default=0, ge=0)
    retained_characters: int = Field(default=0, ge=0)
    pages_processed: int | None = Field(default=None, ge=0)
    page_count: int | None = Field(default=None, ge=0)
    section_count: int = Field(default=0, ge=0)
    document_title: str | None = None
    limitations: tuple[str, ...] = ()


class SourceMetadataObservation(BaseModel):
    """One acquisition observation; timestamps do not affect snapshot identity."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    observation_id: NonEmpty
    document_id: Identity
    metadata_snapshot_id: Identity
    canonical_revision_id: Identity | None = None
    observed_at: datetime | None = None
    provider_revision_id: str | None = None
    provider_revision_timestamp: datetime | None = None
    acquisition_method: NonEmpty
    manifest: IngestionManifest | None = None

    @classmethod
    def create(
        cls,
        snapshot: SourceMetadataSnapshot,
        *,
        canonical_revision_id: str | None,
        observed_at: datetime | None,
        provider_revision_id: str | None,
        provider_revision_timestamp: datetime | None,
        acquisition_method: str,
        manifest: IngestionManifest | None,
        observation_id: str | None = None,
    ) -> SourceMetadataObservation:
        return cls(
            observation_id=observation_id or f"obs:{uuid4().hex}",
            document_id=snapshot.document_id,
            metadata_snapshot_id=snapshot.metadata_snapshot_id,
            canonical_revision_id=canonical_revision_id,
            observed_at=observed_at,
            provider_revision_id=provider_revision_id,
            provider_revision_timestamp=provider_revision_timestamp,
            acquisition_method=acquisition_method,
            manifest=manifest,
        )


class StoredSection(BaseModel):
    """Exact section text; offsets use zero-based Python Unicode characters."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    section_id: NonEmpty
    section_type: str
    text: str
    heading: str | None = None
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    source_location_url: str | None = None
    truncated: bool = False

    @model_validator(mode="after")
    def page_range_is_consistent(self):
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError("page_start and page_end must be supplied together")
        if self.page_start is not None and self.page_end < self.page_start:
            raise ValueError("page_end must be greater than or equal to page_start")
        return self

    @classmethod
    def from_content_section(cls, section: ContentSection) -> StoredSection:
        return cls.model_validate(section.model_dump())

    @property
    def text_sha256(self) -> str:
        return sha256(self.text.encode("utf-8")).hexdigest()


class DocumentRevision(BaseModel):
    """Immutable content revision; acquisition timestamps are intentionally absent."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    revision_id: Identity
    document_id: Identity
    source: SourceReference
    sections: tuple[StoredSection, ...]
    content_sha256: str
    identity_version: Literal[1, 2] = 1
    canonicalization_profile_id: Identity | None = None

    @classmethod
    def create(
        cls, document: CanonicalDocument, sections: tuple[StoredSection, ...]
    ) -> DocumentRevision:
        if len({section.section_id for section in sections}) != len(sections):
            raise ValueError("section IDs must be unique within a revision")
        content = [section.model_dump(mode="json") for section in sections]
        fingerprint = sha256(
            json.dumps(
                content, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
        # Source metadata is revisioned too; no ingestion/inspection timestamp participates.
        revision_id = _digest(
            "rev",
            {
                "document_id": document.document_id,
                "source": document.source.model_dump(mode="json"),
                "sections": content,
            },
        )
        return cls(
            revision_id=revision_id,
            document_id=document.document_id,
            source=document.source,
            sections=sections,
            content_sha256=fingerprint,
        )

    @classmethod
    def create_v2(
        cls,
        document: CanonicalDocument,
        sections: tuple[StoredSection, ...],
        profile: CanonicalizationProfile,
    ) -> DocumentRevision:
        if len({section.section_id for section in sections}) != len(sections):
            raise ValueError("section IDs must be unique within a revision")
        payload = [section.model_dump(mode="json") for section in sections]
        content_hash = sha256(
            json.dumps(
                payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
        revision_id = _digest(
            "rev",
            {
                "identity_version": 2,
                "document_id": document.document_id,
                "canonicalization_profile_id": profile.profile_id,
                "content_sha256": content_hash,
            },
        )
        return cls(
            revision_id=revision_id,
            document_id=document.document_id,
            # This is the source metadata captured when the content revision
            # was first seen. Later metadata is held by immutable snapshots.
            source=document.source,
            sections=sections,
            content_sha256=content_hash,
            identity_version=2,
            canonicalization_profile_id=profile.profile_id,
        )

    def verify_identity(self) -> bool:
        if CanonicalDocument.from_source(self.source).document_id != self.document_id:
            return False
        section_payload = [section.model_dump(mode="json") for section in self.sections]
        content_hash = sha256(
            json.dumps(
                section_payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        if content_hash != self.content_sha256:
            return False
        if self.identity_version == 1:
            expected = DocumentRevision.create(
                CanonicalDocument.from_source(self.source), self.sections
            )
            return expected.revision_id == self.revision_id
        if self.canonicalization_profile_id is None:
            return False
        expected_id = _digest(
            "rev",
            {
                "identity_version": 2,
                "document_id": self.document_id,
                "canonicalization_profile_id": self.canonicalization_profile_id,
                "content_sha256": self.content_sha256,
            },
        )
        return expected_id == self.revision_id


class ChunkingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    strategy: Literal[
        "fixed_characters_v1",
        "recursive_characters_v1",
        "structure_aware_v1",
        "semantic_embedding_v1",
    ] = "fixed_characters_v1"
    max_characters: int = Field(default=800, ge=1, le=100_000)
    overlap_characters: int = Field(default=0, ge=0, le=99_999)
    separator_hierarchy: (
        tuple[Literal["paragraph", "line", "sentence", "whitespace"], ...] | None
    ) = None
    structural_block_policy: Literal["inferred_paragraphs_v1"] | None = None
    boundary_embedding_space_id: str | None = None
    semantic_unit_policy: Literal["sentence_like_offsets_v1"] | None = None
    semantic_encoding_policy_id: str | None = None
    semantic_context_policy: (
        Literal["independent_unit_v1", "previous_current_next_lf_v1"] | None
    ) = None
    semantic_distance_method: Literal["float32_cosine_distance_v1"] | None = None
    semantic_threshold_policy: Literal["fixed_distance_greater_than_v1"] | None = None
    semantic_distance_threshold: float | None = Field(default=None, ge=0, le=2)
    minimum_target_characters: int | None = Field(default=None, ge=1, le=100_000)
    oversized_unit_fallback: Literal["greedy_whitespace_hard_v1"] | None = None
    semantic_overlap_policy: Literal["zero_overlap_v1"] | None = None
    semantic_packing_policy: Literal["accept_then_force_size_v1"] | None = None

    @model_validator(mode="after")
    def validate_strategy_parameters(self):
        if self.overlap_characters >= self.max_characters:
            raise ValueError("overlap_characters must be smaller than max_characters")
        if self.strategy == "fixed_characters_v1":
            if (
                self.separator_hierarchy is not None
                or self.structural_block_policy is not None
            ):
                raise ValueError(
                    "fixed character chunking does not accept strategy parameters"
                )
            if any(
                value is not None
                for value in (
                    self.boundary_embedding_space_id,
                    self.semantic_unit_policy,
                    self.semantic_encoding_policy_id,
                    self.semantic_context_policy,
                    self.semantic_distance_method,
                    self.semantic_threshold_policy,
                    self.semantic_distance_threshold,
                    self.minimum_target_characters,
                    self.oversized_unit_fallback,
                    self.semantic_overlap_policy,
                    self.semantic_packing_policy,
                )
            ):
                raise ValueError("fixed chunking does not accept semantic parameters")
        elif self.strategy == "recursive_characters_v1":
            if self.structural_block_policy is not None:
                raise ValueError(
                    "recursive chunking does not accept a structural block policy"
                )
            if any(
                value is not None
                for value in (
                    self.boundary_embedding_space_id,
                    self.semantic_unit_policy,
                    self.semantic_encoding_policy_id,
                    self.semantic_context_policy,
                    self.semantic_distance_method,
                    self.semantic_threshold_policy,
                    self.semantic_distance_threshold,
                    self.minimum_target_characters,
                    self.oversized_unit_fallback,
                    self.semantic_overlap_policy,
                    self.semantic_packing_policy,
                )
            ):
                raise ValueError(
                    "recursive chunking does not accept semantic parameters"
                )
            if self.separator_hierarchy is None:
                object.__setattr__(
                    self,
                    "separator_hierarchy",
                    ("paragraph", "line", "sentence", "whitespace"),
                )
            if len(set(self.separator_hierarchy)) != len(self.separator_hierarchy):
                raise ValueError("separator hierarchy entries must be unique")
        elif self.strategy == "structure_aware_v1":
            if any(
                value is not None
                for value in (
                    self.boundary_embedding_space_id,
                    self.semantic_unit_policy,
                    self.semantic_encoding_policy_id,
                    self.semantic_context_policy,
                    self.semantic_distance_method,
                    self.semantic_threshold_policy,
                    self.semantic_distance_threshold,
                    self.minimum_target_characters,
                    self.oversized_unit_fallback,
                    self.semantic_overlap_policy,
                    self.semantic_packing_policy,
                )
            ):
                raise ValueError(
                    "structure chunking does not accept semantic parameters"
                )
            if self.structural_block_policy is None:
                object.__setattr__(
                    self, "structural_block_policy", "inferred_paragraphs_v1"
                )
            if self.separator_hierarchy is None:
                object.__setattr__(
                    self,
                    "separator_hierarchy",
                    ("paragraph", "line", "sentence", "whitespace"),
                )
            if len(set(self.separator_hierarchy)) != len(self.separator_hierarchy):
                raise ValueError("separator hierarchy entries must be unique")
        else:
            required = {
                "boundary_embedding_space_id": self.boundary_embedding_space_id,
                "semantic_unit_policy": self.semantic_unit_policy,
                "semantic_encoding_policy_id": self.semantic_encoding_policy_id,
                "semantic_context_policy": self.semantic_context_policy,
                "semantic_distance_method": self.semantic_distance_method,
                "semantic_threshold_policy": self.semantic_threshold_policy,
                "semantic_distance_threshold": self.semantic_distance_threshold,
                "minimum_target_characters": self.minimum_target_characters,
                "oversized_unit_fallback": self.oversized_unit_fallback,
                "semantic_overlap_policy": self.semantic_overlap_policy,
                "semantic_packing_policy": self.semantic_packing_policy,
            }
            missing = tuple(key for key, value in required.items() if value is None)
            if missing:
                raise ValueError(f"semantic chunking fields are required: {missing}")
            if self.overlap_characters != 0:
                raise ValueError(
                    "semantic_embedding_v1 currently requires zero overlap"
                )
            if self.minimum_target_characters > self.max_characters:
                raise ValueError("minimum target must not exceed maximum chunk size")
            if (
                self.separator_hierarchy is not None
                or self.structural_block_policy is not None
            ):
                raise ValueError(
                    "semantic chunking does not accept deterministic strategy parameters"
                )
        return self

    @model_serializer(mode="plain")
    def serialize_identity_fields(self) -> dict[str, object]:
        """Keep the established fixed-strategy wire and identity shape unchanged."""
        result: dict[str, object] = {
            "strategy": self.strategy,
            "max_characters": self.max_characters,
            "overlap_characters": self.overlap_characters,
        }
        if self.strategy != "fixed_characters_v1":
            result["separator_hierarchy"] = self.separator_hierarchy
        if self.strategy == "structure_aware_v1":
            result["structural_block_policy"] = self.structural_block_policy
        if self.strategy == "semantic_embedding_v1":
            result.update(
                {
                    "boundary_embedding_space_id": self.boundary_embedding_space_id,
                    "semantic_unit_policy": self.semantic_unit_policy,
                    "semantic_encoding_policy_id": self.semantic_encoding_policy_id,
                    "semantic_context_policy": self.semantic_context_policy,
                    "semantic_distance_method": self.semantic_distance_method,
                    "semantic_threshold_policy": self.semantic_threshold_policy,
                    "semantic_distance_threshold": self.semantic_distance_threshold,
                    "minimum_target_characters": self.minimum_target_characters,
                    "oversized_unit_fallback": self.oversized_unit_fallback,
                    "semantic_overlap_policy": self.semantic_overlap_policy,
                    "semantic_packing_policy": self.semantic_packing_policy,
                }
            )
        return result


class LexicalIndexConfiguration(BaseModel):
    """Semantic identity for one isolated lexical index representation."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    implementation: Literal["sqlite_fts5"] = "sqlite_fts5"
    implementation_version: NonEmpty = "sqlite-fts5-bm25-literal-v1"
    indexed_fields: tuple[Literal["chunk_text"], ...] = ("chunk_text",)
    tokenizer: NonEmpty = "unicode61"
    tokenizer_options: tuple[str, ...] = ()
    ranking_policy: NonEmpty = "sqlite_bm25_ascending"
    chunking_configuration_id: Identity
    corpus_scope: Literal["all_retained_revisions"] = "all_retained_revisions"

    @model_validator(mode="after")
    def supported_baseline(self):
        if self.tokenizer != "unicode61" or self.tokenizer_options:
            raise ValueError(
                "only FTS5 unicode61 without options is currently supported"
            )
        if self.indexed_fields != ("chunk_text",):
            raise ValueError("the lexical baseline indexes chunk_text only")
        if self.ranking_policy != "sqlite_bm25_ascending":
            raise ValueError("the lexical baseline uses ascending SQLite BM25")
        return self

    @property
    def configuration_id(self) -> Identity:
        return _digest("icfg", self.model_dump(mode="json"))


class LexicalIndexDescriptor(BaseModel):
    """Build record whose identity excludes build time and generation number."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    configuration: LexicalIndexConfiguration
    built_generation: int = Field(ge=0)
    canonical_chunk_set_sha256: str
    index_identity: Identity
    built_at: datetime
    build_duration_seconds: float = Field(ge=0)
    lifecycle_state: Literal["ready"] = "ready"

    @classmethod
    def create(
        cls,
        configuration: LexicalIndexConfiguration,
        *,
        generation: int,
        chunk_set_sha256: str,
        build_duration_seconds: float,
        built_at: datetime | None = None,
    ) -> LexicalIndexDescriptor:
        return cls(
            configuration=configuration,
            built_generation=generation,
            canonical_chunk_set_sha256=chunk_set_sha256,
            index_identity=_digest(
                "idx", (configuration.configuration_id, chunk_set_sha256)
            ),
            built_at=built_at or datetime.now(UTC),
            build_duration_seconds=build_duration_seconds,
        )


class CorpusChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    chunk_id: Identity
    document_id: Identity
    revision_id: Identity
    section_id: NonEmpty
    section_type: str
    start_offset: int = Field(ge=0)
    end_offset: int = Field(gt=0)
    text: str
    text_sha256: str
    source: SourceReference
    heading: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    source_location_url: str | None = None
    section_sha256: str
    chunking_config_id: Identity
    metadata_snapshot_id: Identity | None = None

    @classmethod
    def identity(
        cls,
        revision_id: str,
        section_id: str,
        start: int,
        end: int,
        config_id: str,
        text_hash: str,
    ) -> str:
        return _digest(
            "chk", (revision_id, section_id, start, end, config_id, text_hash)
        )


class CollectionMembership(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    collection_id: Identity
    document_id: Identity
    revision_id: Identity
