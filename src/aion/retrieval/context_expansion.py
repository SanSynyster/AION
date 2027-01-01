"""Deterministic expansion from retrieved children to exact canonical spans."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Sequence
from time import perf_counter
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from aion.evaluation.reference_spans import CanonicalReferenceSpan
from aion.evidence import (
    EvidenceRecord,
    PassageReference,
    content_sha256,
    evidence_identifier,
)
from aion.retrieval.context_configurations import ContextExpansionConfig
from aion.retrieval.corpus import (
    CorpusChunk,
    DocumentRevision,
    StoredSection,
)


class ContextChildReference(BaseModel):
    """Ranking provenance for a canonical child, kept separate from expansion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    revision_id: str = Field(min_length=1)
    section_id: str = Field(min_length=1)
    start_offset: int = Field(ge=0)
    end_offset: int = Field(gt=0)
    text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    chunking_configuration_id: str = Field(min_length=1)
    original_rank: int = Field(ge=1)
    ranking_rank: int = Field(ge=1)
    reranker_rank: int | None = Field(default=None, ge=1)
    retrieval_configuration_id: str | None = None
    retrieval_index_identity: str | None = None
    retrieval_score: FiniteFloat | None = None
    reranker_model_identity: str | None = None
    reranker_configuration_identity: str | None = None
    reranker_score: FiniteFloat | None = None
    reranker_score_semantics: str | None = None
    text_representation_id: str | None = None
    component_provenance: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_half_open_chunk_span(self):
        if self.end_offset <= self.start_offset:
            raise ValueError("child offsets must form a nonempty half-open span")
        return self

    @classmethod
    def from_chunk(
        cls,
        chunk: CorpusChunk,
        original_rank: int,
        ranking_rank: int | None = None,
        **provenance,
    ) -> ContextChildReference:
        return cls(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            revision_id=chunk.revision_id,
            section_id=chunk.section_id,
            start_offset=chunk.start_offset,
            end_offset=chunk.end_offset,
            text_sha256=chunk.text_sha256,
            chunking_configuration_id=chunk.chunking_config_id,
            original_rank=original_rank,
            ranking_rank=ranking_rank or original_rank,
            **provenance,
        )


class ContextBoundaryObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requested_before: int = Field(ge=0)
    requested_after: int = Field(ge=0)
    available_before: int = Field(ge=0)
    available_after: int = Field(ge=0)
    clipped_before: bool = False
    clipped_after: bool = False
    requested_before_characters: int = Field(default=0, ge=0)
    requested_after_characters: int = Field(default=0, ge=0)
    actual_before_characters: int = Field(default=0, ge=0)
    actual_after_characters: int = Field(default=0, ge=0)
    boundary_policy_applied: str = "none"


class ExpandedCanonicalContext(BaseModel):
    """One exact canonical span derived from one ranked child reference."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["succeeded", "failed"]
    failure_code: str | None = None
    failure_message: str | None = None
    child: ContextChildReference
    original_child_evidence_id: str | None = None
    document_id: str
    revision_id: str
    section_id: str
    child_start_offset: int = Field(ge=0)
    child_end_offset: int = Field(gt=0)
    span: CanonicalReferenceSpan | None = None
    expanded_text: str | None = None
    expanded_text_sha256: str | None = None
    expanded_span_identity: str | None = None
    expansion_operation_identity: str
    configuration_identity: str
    strategy_applied: str
    neighbouring_chunk_ids: tuple[str, ...] = ()
    included_intervening_characters: int = Field(default=0, ge=0)
    added_context_characters: int = Field(default=0, ge=0)
    boundary: ContextBoundaryObservation
    child_preserved: bool = False
    timing_seconds: dict[str, FiniteFloat] = Field(default_factory=dict)

    @model_validator(mode="after")
    def success_has_exact_span(self):
        if self.status == "succeeded":
            if self.span is None or self.expanded_text is None:
                raise ValueError("successful context expansion requires canonical text")
            if content_sha256(self.expanded_text) != self.expanded_text_sha256:
                raise ValueError("expanded text fingerprint mismatch")
            if self.span.span_id != self.expanded_span_identity:
                raise ValueError("expanded span identity mismatch")
            if not self.child_preserved:
                raise ValueError("successful expansion must preserve the child")
        return self


class ExpansionBatchDiagnostics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    input_children: int = Field(ge=0)
    successful_expansions: int = Field(ge=0)
    failed_expansions: int = Field(ge=0)
    unique_expanded_spans: int = Field(ge=0)
    exact_duplicate_spans: int = Field(ge=0)
    overlapping_span_pairs: int = Field(ge=0)
    raw_context_characters: int = Field(ge=0)
    unique_canonical_characters: int = Field(ge=0)


class ExpandedContextBatch(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["succeeded", "failed"]
    configuration: ContextExpansionConfig
    configuration_identity: str
    results: tuple[ExpandedCanonicalContext, ...] = ()
    diagnostics: ExpansionBatchDiagnostics
    timing_seconds: dict[str, FiniteFloat] = Field(default_factory=dict)


class CanonicalContextResolver(Protocol):
    def get_revision(self, revision_id: str) -> DocumentRevision: ...

    def get_chunk(self, chunk_id: str) -> CorpusChunk: ...

    def list_chunks(
        self, revision_id: str, section_id: str, chunking_config_id: str
    ) -> tuple[CorpusChunk, ...]: ...


class InMemoryCanonicalContextResolver:
    """Deterministic resolver for authored fixtures and offline examples."""

    def __init__(
        self, revisions: Sequence[DocumentRevision], chunks: Sequence[CorpusChunk]
    ):
        self._revisions = {item.revision_id: item for item in revisions}
        self._chunks = {item.chunk_id: item for item in chunks}
        if len(self._revisions) != len(revisions) or len(self._chunks) != len(chunks):
            raise ValueError("fixture canonical identities must be unique")

    def get_revision(self, revision_id: str) -> DocumentRevision:
        try:
            return self._revisions[revision_id]
        except KeyError as error:
            raise KeyError(f"missing_revision:{revision_id}") from error

    def get_chunk(self, chunk_id: str) -> CorpusChunk:
        try:
            return self._chunks[chunk_id]
        except KeyError as error:
            raise KeyError(f"missing_chunk:{chunk_id}") from error

    def list_chunks(
        self, revision_id: str, section_id: str, chunking_config_id: str
    ) -> tuple[CorpusChunk, ...]:
        return tuple(
            sorted(
                (
                    item
                    for item in self._chunks.values()
                    if item.revision_id == revision_id
                    and item.section_id == section_id
                    and item.chunking_config_id == chunking_config_id
                ),
                key=lambda item: (item.start_offset, item.end_offset, item.chunk_id),
            )
        )


class SQLiteCanonicalContextResolver:
    """SELECT-only canonical resolver for a caller-owned SQLite connection."""

    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection
        self._revisions: dict[str, DocumentRevision] = {}
        self._chunks: dict[str, CorpusChunk] = {}
        self._chunk_lists: dict[tuple[str, str, str], tuple[CorpusChunk, ...]] = {}

    def get_revision(self, revision_id: str) -> DocumentRevision:
        if revision_id in self._revisions:
            return self._revisions[revision_id]
        row = self.connection.execute(
            "SELECT * FROM revisions WHERE revision_id=?", (revision_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"missing_revision:{revision_id}")
        section_rows = self.connection.execute(
            "SELECT section_id, section_json FROM sections WHERE revision_id=? ORDER BY ordinal, rowid",
            (revision_id,),
        ).fetchall()
        sections = tuple(
            StoredSection.model_validate_json(item["section_json"])
            for item in section_rows
        )
        if any(
            item.section_id != row["section_id"]
            for item, row in zip(sections, section_rows, strict=True)
        ):
            raise ValueError("stored section identity mismatch")
        revision = DocumentRevision.model_validate(
            {
                "revision_id": row["revision_id"],
                "document_id": row["document_id"],
                "source": json.loads(row["source_json"]),
                "sections": [item.model_dump(mode="json") for item in sections],
                "content_sha256": row["content_sha256"],
                "identity_version": row["identity_version"],
                "canonicalization_profile_id": row["canonicalization_profile_id"],
            }
        )
        if not revision.verify_identity():
            raise ValueError("canonical revision identity failed verification")
        self._revisions[revision_id] = revision
        return revision

    def get_chunk(self, chunk_id: str) -> CorpusChunk:
        if chunk_id in self._chunks:
            return self._chunks[chunk_id]
        row = self.connection.execute(
            "SELECT chunk_id, revision_id, document_id, section_id, chunk_json FROM chunks WHERE chunk_id=?",
            (chunk_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"missing_chunk:{chunk_id}")
        chunk = CorpusChunk.model_validate_json(row["chunk_json"])
        if (chunk.chunk_id, chunk.revision_id, chunk.document_id, chunk.section_id) != (
            row["chunk_id"],
            row["revision_id"],
            row["document_id"],
            row["section_id"],
        ):
            raise ValueError("stored chunk identity mismatch")
        self._chunks[chunk_id] = chunk
        return chunk

    def list_chunks(
        self, revision_id: str, section_id: str, chunking_config_id: str
    ) -> tuple[CorpusChunk, ...]:
        key = (revision_id, section_id, chunking_config_id)
        if key in self._chunk_lists:
            return self._chunk_lists[key]
        rows = self.connection.execute(
            "SELECT chunk_id FROM chunks WHERE revision_id=? AND section_id=? AND chunking_configuration_id=? ORDER BY json_extract(chunk_json, '$.start_offset'), json_extract(chunk_json, '$.end_offset'), chunk_id",
            (revision_id, section_id, chunking_config_id),
        ).fetchall()
        result = tuple(self.get_chunk(row["chunk_id"]) for row in rows)
        self._chunk_lists[key] = result
        return result


def _operation_identity(
    child_id: str, configuration_identity: str, span_identity: str | None
) -> str:
    payload = f"{child_id}\0{configuration_identity}\0{span_identity or 'failed'}"
    return "ctxop:" + hashlib.sha256(payload.encode()).hexdigest()


def _failed(
    child: ContextChildReference,
    config: ContextExpansionConfig,
    code: str,
    message: str,
    *,
    document_id: str = "unresolved",
    revision_id: str = "unresolved",
    section_id: str = "unresolved",
    child_start_offset: int = 0,
    child_end_offset: int = 1,
    timing: dict[str, float] | None = None,
) -> ExpandedCanonicalContext:
    return ExpandedCanonicalContext(
        status="failed",
        failure_code=code,
        failure_message=message,
        child=child,
        document_id=document_id,
        revision_id=revision_id,
        section_id=section_id,
        child_start_offset=child_start_offset,
        child_end_offset=child_end_offset,
        expansion_operation_identity=_operation_identity(
            child.chunk_id, config.configuration_identity, None
        ),
        configuration_identity=config.configuration_identity,
        strategy_applied=config.strategy,
        boundary=ContextBoundaryObservation(
            requested_before=config.neighbours_before,
            requested_after=config.neighbours_after,
            available_before=0,
            available_after=0,
        ),
        timing_seconds=timing or {},
    )


def expand_child(
    child_reference: ContextChildReference,
    resolver: CanonicalContextResolver,
    configuration: ContextExpansionConfig,
) -> ExpandedCanonicalContext:
    """Resolve and expand one child without changing its identity or score."""
    total_start = perf_counter()
    timing: dict[str, float] = {}
    try:
        start = perf_counter()
        child = resolver.get_chunk(child_reference.chunk_id)
        timing["child_reference_validation"] = perf_counter() - start
    except KeyError as error:
        code = (
            "missing_canonical_chunk"
            if "chunk" in str(error)
            else "missing_canonical_document"
        )
        return _failed(child_reference, configuration, code, str(error), timing=timing)
    except (ValueError, sqlite3.Error) as error:
        return _failed(
            child_reference,
            configuration,
            "child_provenance_mismatch",
            str(error),
            timing=timing,
        )

    revision_start = perf_counter()
    try:
        revision = resolver.get_revision(child.revision_id)
    except KeyError as error:
        return _failed(
            child_reference,
            configuration,
            "missing_immutable_revision",
            str(error),
            document_id=child.document_id,
            revision_id=child.revision_id,
            section_id=child.section_id,
            child_start_offset=child.start_offset,
            child_end_offset=child.end_offset,
            timing=timing,
        )
    timing["canonical_section_resolution"] = perf_counter() - revision_start
    if child_reference.chunk_id != child.chunk_id:
        return _failed(
            child_reference,
            configuration,
            "missing_canonical_chunk",
            "resolved child identity differs",
            timing=timing,
        )
    if (
        child_reference.document_id,
        child_reference.revision_id,
        child_reference.section_id,
        child_reference.start_offset,
        child_reference.end_offset,
        child_reference.text_sha256,
        child_reference.chunking_configuration_id,
    ) != (
        child.document_id,
        child.revision_id,
        child.section_id,
        child.start_offset,
        child.end_offset,
        child.text_sha256,
        child.chunking_config_id,
    ):
        return _failed(
            child_reference,
            configuration,
            "child_provenance_mismatch",
            "ranked child reference conflicts with canonical chunk",
            document_id=child.document_id,
            revision_id=child.revision_id,
            section_id=child.section_id,
            child_start_offset=child.start_offset,
            child_end_offset=child.end_offset,
            timing=timing,
        )
    if (revision.document_id, revision.revision_id) != (
        child.document_id,
        child.revision_id,
    ):
        return _failed(
            child_reference,
            configuration,
            "child_provenance_mismatch",
            "child does not belong to the selected revision",
            document_id=child.document_id,
            revision_id=child.revision_id,
            section_id=child.section_id,
            child_start_offset=child.start_offset,
            child_end_offset=child.end_offset,
            timing=timing,
        )
    section = next(
        (item for item in revision.sections if item.section_id == child.section_id),
        None,
    )
    if section is None:
        return _failed(
            child_reference,
            configuration,
            "missing_canonical_section",
            "child section is missing",
            document_id=child.document_id,
            revision_id=child.revision_id,
            section_id=child.section_id,
            child_start_offset=child.start_offset,
            child_end_offset=child.end_offset,
            timing=timing,
        )
    if not (0 <= child.start_offset < child.end_offset <= len(section.text)):
        return _failed(
            child_reference,
            configuration,
            "invalid_child_offsets",
            "child offsets are outside canonical section",
            document_id=child.document_id,
            revision_id=child.revision_id,
            section_id=child.section_id,
            child_start_offset=child.start_offset,
            child_end_offset=child.end_offset,
            timing=timing,
        )
    if (
        section.text[child.start_offset : child.end_offset] != child.text
        or content_sha256(child.text) != child.text_sha256
    ):
        return _failed(
            child_reference,
            configuration,
            "child_text_fingerprint_mismatch",
            "child text differs from canonical section substring",
            document_id=child.document_id,
            revision_id=child.revision_id,
            section_id=child.section_id,
            child_start_offset=child.start_offset,
            child_end_offset=child.end_offset,
            timing=timing,
        )

    expansion_start = perf_counter()
    strategy_applied = configuration.strategy
    lo, hi = child.start_offset, child.end_offset
    neighbours: tuple[CorpusChunk, ...] = ()
    available_before = available_after = 0
    clipped_before = clipped_after = False
    requested_before_characters = requested_after_characters = 0
    actual_before_characters = actual_after_characters = 0
    if configuration.strategy == "neighbours":
        try:
            compatible = resolver.list_chunks(
                child.revision_id, child.section_id, child.chunking_config_id
            )
        except (KeyError, ValueError, sqlite3.Error) as error:
            return _failed(
                child_reference,
                configuration,
                "neighbour_resolution_failed",
                str(error),
                document_id=child.document_id,
                revision_id=child.revision_id,
                section_id=child.section_id,
                child_start_offset=child.start_offset,
                child_end_offset=child.end_offset,
                timing=timing,
            )
        ordered = sorted(
            compatible,
            key=lambda item: (item.start_offset, item.end_offset, item.chunk_id),
        )
        if any(
            (
                item.document_id,
                item.revision_id,
                item.section_id,
                item.chunking_config_id,
            )
            != (
                child.document_id,
                child.revision_id,
                child.section_id,
                child.chunking_config_id,
            )
            for item in ordered
        ):
            return _failed(
                child_reference,
                configuration,
                "incompatible_neighbour_provenance",
                "neighbour list crossed a canonical boundary",
                document_id=child.document_id,
                revision_id=child.revision_id,
                section_id=child.section_id,
                child_start_offset=child.start_offset,
                child_end_offset=child.end_offset,
                timing=timing,
            )
        if any(
            not (0 <= item.start_offset < item.end_offset <= len(section.text))
            or section.text[item.start_offset : item.end_offset] != item.text
            or content_sha256(item.text) != item.text_sha256
            for item in ordered
        ):
            return _failed(
                child_reference,
                configuration,
                "neighbour_text_fingerprint_mismatch",
                "neighbour chunk text is inconsistent with canonical section",
                document_id=child.document_id,
                revision_id=child.revision_id,
                section_id=child.section_id,
                child_start_offset=child.start_offset,
                child_end_offset=child.end_offset,
                timing=timing,
            )
        positions = [
            i for i, item in enumerate(ordered) if item.chunk_id == child.chunk_id
        ]
        if len(positions) != 1:
            return _failed(
                child_reference,
                configuration,
                "missing_child_chunk",
                "child absent or duplicated in canonical ordered chunks",
                document_id=child.document_id,
                revision_id=child.revision_id,
                section_id=child.section_id,
                child_start_offset=child.start_offset,
                child_end_offset=child.end_offset,
                timing=timing,
            )
        index = positions[0]
        before = ordered[max(0, index - configuration.neighbours_before) : index]
        after = ordered[index + 1 : index + 1 + configuration.neighbours_after]
        available_before = len(before)
        available_after = len(after)
        clipped_before = available_before < configuration.neighbours_before
        clipped_after = available_after < configuration.neighbours_after
        neighbours = (*before, *after)
        if before:
            lo = min(lo, before[0].start_offset)
        if after:
            hi = max(hi, max(item.end_offset for item in after))
    elif configuration.strategy == "bounded_parent":
        maximum = configuration.maximum_characters or 0
        child_length = child.end_offset - child.start_offset
        if child_length > maximum:
            return _failed(
                child_reference,
                configuration,
                "child_exceeds_context_bound",
                f"child length {child_length} exceeds strict bound {maximum}",
                document_id=child.document_id,
                revision_id=child.revision_id,
                section_id=child.section_id,
                child_start_offset=child.start_offset,
                child_end_offset=child.end_offset,
                timing=timing,
            )
        extra = maximum - child_length
        requested_before_characters = extra // 2
        requested_after_characters = extra - requested_before_characters
        left = min(child.start_offset, requested_before_characters)
        right = min(
            len(section.text) - child.end_offset,
            requested_after_characters + requested_before_characters - left,
        )
        left = min(child.start_offset, extra - right)
        actual_before_characters = left
        actual_after_characters = right
        clipped_before = left < requested_before_characters
        clipped_after = right < requested_after_characters
        lo, hi = child.start_offset - left, child.end_offset + right
        if configuration.boundary_policy == "whitespace_inward":
            # Keep section edges and boundaries already at whitespace/word edges.
            left_text = section.text[lo : child.start_offset]
            left_is_aligned = (
                lo == 0
                or section.text[lo].isspace()
                or (lo > 0 and section.text[lo - 1].isspace())
            )
            if left_text and not left_is_aligned:
                left_boundary = next(
                    (index for index, char in enumerate(left_text) if char.isspace()),
                    -1,
                )
                if left_boundary >= 0:
                    lo += left_boundary + 1
            right_text = section.text[child.end_offset : hi]
            right_is_aligned = (
                hi == len(section.text)
                or section.text[hi - 1].isspace()
                or (hi < len(section.text) and section.text[hi].isspace())
            )
            if right_text and not right_is_aligned:
                right_boundary = next(
                    (
                        index
                        for index in range(len(right_text) - 1, -1, -1)
                        if right_text[index].isspace()
                    ),
                    -1,
                )
                if right_boundary >= 0:
                    hi = child.end_offset + right_boundary + 1
    elif configuration.strategy == "full_section":
        maximum = configuration.maximum_characters or 0
        if len(section.text) > maximum:
            if configuration.full_section_overflow == "fail":
                return _failed(
                    child_reference,
                    configuration,
                    "section_exceeds_context_limit",
                    f"section length {len(section.text)} exceeds limit {maximum}",
                    document_id=child.document_id,
                    revision_id=child.revision_id,
                    section_id=child.section_id,
                    child_start_offset=child.start_offset,
                    child_end_offset=child.end_offset,
                    timing=timing,
                )
            child_length = child.end_offset - child.start_offset
            if child_length > maximum:
                return _failed(
                    child_reference,
                    configuration,
                    "child_exceeds_context_bound",
                    f"child length {child_length} exceeds full-section fallback bound {maximum}",
                    document_id=child.document_id,
                    revision_id=child.revision_id,
                    section_id=child.section_id,
                    child_start_offset=child.start_offset,
                    child_end_offset=child.end_offset,
                    timing=timing,
                )
            extra = maximum - child_length
            requested_before_characters = extra // 2
            requested_after_characters = extra - requested_before_characters
            left = min(child.start_offset, requested_before_characters)
            right = min(
                len(section.text) - child.end_offset,
                requested_after_characters + requested_before_characters - left,
            )
            left = min(child.start_offset, extra - right)
            actual_before_characters = left
            actual_after_characters = right
            clipped_before = left < requested_before_characters
            clipped_after = right < requested_after_characters
            lo, hi = child.start_offset - left, child.end_offset + right
            strategy_applied = "full_section_bounded_parent_fallback"
        else:
            lo, hi = 0, len(section.text)

    timing["expansion_computation"] = perf_counter() - expansion_start
    if not (lo <= child.start_offset < child.end_offset <= hi <= len(section.text)):
        return _failed(
            child_reference,
            configuration,
            "invalid_expanded_offsets",
            "computed context failed to contain child",
            document_id=child.document_id,
            revision_id=child.revision_id,
            section_id=child.section_id,
            child_start_offset=child.start_offset,
            child_end_offset=child.end_offset,
            timing=timing,
        )
    expanded_text = section.text[lo:hi]
    fingerprint_start = perf_counter()
    text_hash = content_sha256(expanded_text)
    span = CanonicalReferenceSpan.from_revision(revision, child.section_id, lo, hi)
    timing["fingerprint_validation"] = perf_counter() - fingerprint_start
    if (
        span.text_sha256 != text_hash
        or expanded_text != section.text[span.start_offset : span.end_offset]
    ):
        return _failed(
            child_reference,
            configuration,
            "expanded_text_fingerprint_mismatch",
            "expanded text is not canonical substring",
            document_id=child.document_id,
            revision_id=child.revision_id,
            section_id=child.section_id,
            child_start_offset=child.start_offset,
            child_end_offset=child.end_offset,
            timing=timing,
        )
    boundary = ContextBoundaryObservation(
        requested_before=configuration.neighbours_before,
        requested_after=configuration.neighbours_after,
        available_before=available_before,
        available_after=available_after,
        clipped_before=clipped_before,
        clipped_after=clipped_after,
        requested_before_characters=requested_before_characters,
        requested_after_characters=requested_after_characters,
        actual_before_characters=actual_before_characters,
        actual_after_characters=actual_after_characters,
        boundary_policy_applied=configuration.boundary_policy,
    )
    result_start = perf_counter()
    operation_id = _operation_identity(
        child.chunk_id, configuration.configuration_identity, span.span_id
    )
    timing["result_construction"] = perf_counter() - result_start
    timing["total_expansion"] = perf_counter() - total_start
    return ExpandedCanonicalContext(
        status="succeeded",
        child=child_reference,
        document_id=child.document_id,
        revision_id=child.revision_id,
        section_id=child.section_id,
        child_start_offset=child.start_offset,
        child_end_offset=child.end_offset,
        span=span,
        expanded_text=expanded_text,
        expanded_text_sha256=text_hash,
        expanded_span_identity=span.span_id,
        expansion_operation_identity=operation_id,
        configuration_identity=configuration.configuration_identity,
        strategy_applied=strategy_applied,
        neighbouring_chunk_ids=tuple(item.chunk_id for item in neighbours),
        included_intervening_characters=_intervening_characters(
            child, neighbours, lo, hi
        ),
        added_context_characters=max(
            0, hi - lo - (child.end_offset - child.start_offset)
        ),
        boundary=boundary,
        child_preserved=True,
        original_child_evidence_id=child_evidence_identity(child, revision),
        timing_seconds=timing,
    )


def _intervening_characters(
    child: CorpusChunk, neighbours: Sequence[CorpusChunk], start: int, end: int
) -> int:
    intervals = sorted(
        [(child.start_offset, child.end_offset)]
        + [(item.start_offset, item.end_offset) for item in neighbours]
    )
    covered = 0
    current_start: int | None = None
    current_end: int | None = None
    for left, right in intervals:
        if current_start is None:
            current_start, current_end = left, right
        elif left <= current_end:
            current_end = max(current_end, right)
        else:
            covered += current_end - current_start
            current_start, current_end = left, right
    if current_start is not None:
        covered += current_end - current_start
    return max(0, end - start - covered)


def expand_ranked_children(
    children: Sequence[ContextChildReference],
    resolver: CanonicalContextResolver,
    configuration: ContextExpansionConfig,
) -> ExpandedContextBatch:
    """Expand an ordered list and report exact deduplication/overlap diagnostics."""
    start = perf_counter()
    results = tuple(expand_child(child, resolver, configuration) for child in children)
    successful = [item for item in results if item.status == "succeeded" and item.span]
    span_ids = [item.expanded_span_identity for item in successful]
    unique = len(set(span_ids))
    raw_chars = sum(
        item.span.end_offset - item.span.start_offset for item in successful
    )
    intervals = sorted(
        successful,
        key=lambda item: (
            item.span.source_id,
            item.span.document_id,
            item.span.revision_id,
            item.span.section_id,
            item.span.start_offset,
            item.span.end_offset,
        ),
    )
    unique_chars = 0
    overlap_pairs = 0
    active_by_key: dict[tuple[str, str, str, str], list[tuple[int, int]]] = {}
    merged: dict[tuple[str, str, str, str], list[tuple[int, int]]] = {}
    for item in intervals:
        span = item.span
        key = (span.source_id, span.document_id, span.revision_id, span.section_id)
        segments = active_by_key.setdefault(key, [])
        if any(
            start < span.end_offset and span.start_offset < end
            for start, end in segments
        ):
            overlap_pairs += sum(
                start < span.end_offset and span.start_offset < end
                for start, end in segments
            )
        segments.append((span.start_offset, span.end_offset))
        current = merged.setdefault(key, [])
        if current and span.start_offset <= current[-1][1]:
            current[-1] = (current[-1][0], max(current[-1][1], span.end_offset))
        else:
            current.append((span.start_offset, span.end_offset))
    unique_chars = sum(end - start for rows in merged.values() for start, end in rows)
    end = perf_counter()
    diagnostics = ExpansionBatchDiagnostics(
        input_children=len(children),
        successful_expansions=len(successful),
        failed_expansions=len(results) - len(successful),
        unique_expanded_spans=unique,
        exact_duplicate_spans=len(successful) - unique,
        overlapping_span_pairs=overlap_pairs,
        raw_context_characters=raw_chars,
        unique_canonical_characters=unique_chars,
    )
    return ExpandedContextBatch(
        status="succeeded",
        configuration=configuration,
        configuration_identity=configuration.configuration_identity,
        results=results,
        diagnostics=diagnostics,
        timing_seconds={"total_expansion_execution": end - start},
    )


def evidence_for_expanded_span(
    expanded: ExpandedCanonicalContext, revision: DocumentRevision
) -> EvidenceRecord:
    """Build a standard evidence record from an exact expanded canonical span."""
    if expanded.status != "succeeded" or expanded.span is None:
        raise ValueError("cannot register a failed expansion as evidence")
    if (expanded.revision_id, expanded.document_id) != (
        revision.revision_id,
        revision.document_id,
    ):
        raise ValueError("expanded span revision/document mismatch")
    section = next(
        (item for item in revision.sections if item.section_id == expanded.section_id),
        None,
    )
    if section is None:
        raise ValueError("expanded canonical section is missing")
    passage = _canonical_passage_reference(
        revision, section, expanded.span.start_offset, expanded.span.end_offset
    )
    if (
        expanded.expanded_text
        != section.text[passage.start_offset : passage.end_offset]
    ):
        raise ValueError("evidence registration changed canonical expanded text")
    text = expanded.expanded_text
    if content_sha256(text) != passage.passage_sha256:
        raise ValueError("expanded evidence fingerprint mismatch")
    return EvidenceRecord(
        evidence_id=evidence_identifier(passage),
        passage=passage,
        text=text,
        acquisition_method="application_section",
        presented_to_model=False,
        section_was_truncated=section.truncated,
        continuation_available=passage.end_offset < len(section.text),
        source_metadata=revision.source,
    )


def child_evidence_identity(child: CorpusChunk, revision: DocumentRevision) -> str:
    section = next(
        (item for item in revision.sections if item.section_id == child.section_id),
        None,
    )
    if section is None:
        raise ValueError("canonical child section is missing")
    return evidence_identifier(
        _canonical_passage_reference(
            revision, section, child.start_offset, child.end_offset
        )
    )


def _canonical_passage_reference(
    revision: DocumentRevision, section: StoredSection, start: int, end: int
) -> PassageReference:
    if not 0 <= start < end <= len(section.text):
        raise ValueError("canonical evidence span is outside its section")
    text = section.text[start:end]
    return PassageReference(
        source_id=f"{revision.source.provider}:{revision.source.provider_source_id}",
        section_id=section.section_id,
        section_type=section.section_type,
        content_version_id=f"canonical-revision:{revision.revision_id}",
        content_version_kind="canonical_revision",
        source_location_url=section.source_location_url,
        page_number=section.page_start
        if section.page_start is not None and section.page_start == section.page_end
        else None,
        start_offset=start,
        end_offset=end,
        section_sha256=content_sha256(section.text),
        passage_sha256=content_sha256(text),
    )
