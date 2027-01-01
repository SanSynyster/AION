"""Embedding-driven, exact-offset semantic chunk materialization."""

from __future__ import annotations

import hashlib
import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median
from time import perf_counter
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

from aion.retrieval.corpus import ChunkingConfig, CorpusChunk, DocumentRevision, _digest
from aion.retrieval.dense import EmbeddingInputIdentity
from aion.retrieval.embeddings import (
    EmbeddingFailure,
    EmbeddingProvider,
)

DOT_TOLERANCE = 1e-5
_ABBREVIATIONS = frozenset(
    {"dr.", "mr.", "mrs.", "ms.", "prof.", "e.g.", "i.e.", "fig.", "vs.", "etc.", "no."}
)
_PARAGRAPH_BREAK = re.compile(
    r"(?:\r\n|\n|\r)[ \t]*(?:\r\n|\n|\r)(?:[ \t]*(?:\r\n|\n|\r))*"
)


class SemanticChunkingError(RuntimeError):
    """Expected semantic boundary inference or materialization failure."""

    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


@dataclass(frozen=True, slots=True)
class TextUnit:
    start: int
    end: int
    text: str


class AdjacentUnitDistance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    section_id: str
    left_unit_index: int = Field(ge=0)
    right_unit_index: int = Field(ge=1)
    distance: FiniteFloat = Field(ge=0, le=2)


class SemanticBoundaryDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    section_id: str
    offset: int = Field(ge=0)
    distance: FiniteFloat = Field(ge=0, le=2)


class SemanticBoundaryObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text_unit_count: int = Field(ge=0)
    unique_boundary_inputs: int = Field(ge=0)
    operation_local_input_reuses: int = Field(ge=0)
    operation_cache_hits: int = Field(ge=0)
    provider_calls: int = Field(ge=0)
    provider_inference_seconds: FiniteFloat = Field(ge=0)
    segmentation_seconds: FiniteFloat = Field(ge=0)
    total_materialization_seconds: FiniteFloat = Field(ge=0)
    input_policy: Literal["independent_unit_v1", "previous_current_next_lf_v1"]


class SemanticChunkingDiagnostics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    canonical_section_count: int = Field(ge=0)
    text_unit_count: int = Field(ge=0)
    embedded_unit_count: int = Field(ge=0)
    adjacent_distances: tuple[AdjacentUnitDistance, ...]
    candidate_boundary_offsets: tuple[SemanticBoundaryDecision, ...]
    accepted_boundary_offsets: tuple[SemanticBoundaryDecision, ...]
    suppressed_boundary_offsets: tuple[SemanticBoundaryDecision, ...]
    candidate_semantic_boundaries: int = Field(ge=0)
    accepted_semantic_boundaries: int = Field(ge=0)
    suppressed_semantic_boundaries: int = Field(ge=0)
    forced_size_boundaries: int = Field(ge=0)
    oversized_unit_fallbacks: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    minimum_chunk_characters: int = Field(ge=0)
    median_chunk_characters: float = Field(ge=0)
    maximum_chunk_characters: int = Field(ge=0)
    canonical_character_count: int = Field(ge=0)
    unique_covered_characters: int = Field(ge=0)
    missing_canonical_characters: int = Field(ge=0)
    repeated_characters: int = Field(ge=0)
    boundary_observation: SemanticBoundaryObservation


class SemanticChunkingOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    chunks: tuple[CorpusChunk, ...]
    diagnostics: SemanticChunkingDiagnostics


def segment_canonical_text(text: str) -> tuple[TextUnit, ...]:
    """Create contiguous sentence-like units without altering canonical text.

    Punctuation followed by whitespace is a candidate boundary. Common English
    abbreviations and decimal points are excluded with small local heuristics.
    Blank-line boundaries also terminate a unit. Whitespace belongs to the
    preceding unit, so offsets cover the original text without reconstruction.
    """
    if not text:
        return ()
    cuts: set[int] = {match.end() for match in _PARAGRAPH_BREAK.finditer(text)}
    index = 0
    while index < len(text):
        if text[index] not in ".!?…。！？":
            index += 1
            continue
        punctuation_end = index + 1
        while punctuation_end < len(text) and text[punctuation_end] in ".!?…。！？":
            punctuation_end += 1
        if punctuation_end >= len(text) or not text[punctuation_end].isspace():
            index = punctuation_end
            continue
        if (
            text[index] == "."
            and index > 0
            and punctuation_end < len(text)
            and text[index - 1].isdigit()
            and text[punctuation_end].isdigit()
        ):
            index = punctuation_end
            continue
        token_start = punctuation_end - 1
        while token_start > 0 and not text[token_start - 1].isspace():
            token_start -= 1
        token = text[token_start:punctuation_end].casefold()
        if token in _ABBREVIATIONS:
            index = punctuation_end
            continue
        end = punctuation_end
        while end < len(text) and text[end].isspace():
            end += 1
        cuts.add(end)
        index = end
    ordered = sorted(cut for cut in cuts if 0 < cut < len(text))
    units: list[TextUnit] = []
    start = 0
    for end in ordered + [len(text)]:
        if end > start:
            units.append(TextUnit(start, end, text[start:end]))
            start = end
    return tuple(units)


def _unit_input(units: Sequence[TextUnit], index: int, policy: str) -> str:
    if policy == "independent_unit_v1":
        return units[index].text
    return "\n".join(
        units[neighbor].text
        for neighbor in range(max(0, index - 1), min(len(units), index + 2))
    )


def _embed_units(
    units: tuple[TextUnit, ...],
    config: ChunkingConfig,
    provider: EmbeddingProvider,
    *,
    batch_size: int,
    embedding_cache: dict[str, tuple[float, ...]],
) -> tuple[tuple[np.ndarray, ...], int, int, int, float]:
    space = provider.space
    if space.identity != config.boundary_embedding_space_id:
        raise SemanticChunkingError(
            "embedding_space_mismatch",
            "boundary provider space differs from semantic configuration",
        )
    if space.document_policy_id != config.semantic_encoding_policy_id:
        raise SemanticChunkingError(
            "encoding_policy_mismatch",
            "provider document encoding policy differs from semantic configuration",
        )
    policy = config.semantic_context_policy
    inputs = tuple(_unit_input(units, index, policy) for index in range(len(units)))
    unique: dict[str, tuple[str, list[int]]] = {}
    for index, raw_input in enumerate(inputs):
        encoded = f"{space.document_prefix}{raw_input}"
        identity = EmbeddingInputIdentity.create(space.identity, "document", encoded)
        if identity.input_identity not in unique:
            unique[identity.input_identity] = (raw_input, [])
        unique[identity.input_identity][1].append(index)
    vectors: list[np.ndarray | None] = [None] * len(units)
    cache_hits = 0
    missing_items = []
    for input_id, (raw_input, indices) in unique.items():
        cached_vector = embedding_cache.get(input_id)
        if cached_vector is None:
            missing_items.append((input_id, (raw_input, indices)))
            continue
        cached_array = np.asarray(cached_vector, dtype=np.float32)
        if cached_array.size != space.dimensions or not np.isfinite(cached_array).all():
            raise SemanticChunkingError(
                "invalid_cached_vector",
                "operation cache contains an invalid boundary vector",
            )
        norm = float(np.linalg.norm(cached_array.astype(np.float64)))
        if norm == 0 or abs(norm - 1) > 1e-4:
            raise SemanticChunkingError(
                "invalid_cached_vector", "operation cache vector is not normalized"
            )
        for index in indices:
            vectors[index] = cached_array
            cache_hits += 1
    calls = 0
    inference_seconds = 0.0
    unique_items = tuple(missing_items)
    for offset in range(0, len(unique_items), batch_size):
        batch = unique_items[offset : offset + batch_size]
        raw_texts = [value[0] for _, value in batch]
        try:
            result = provider.embed_document_batch(raw_texts)
        except EmbeddingFailure as error:
            raise SemanticChunkingError(error.category, str(error)) from error
        calls += 1
        inference_seconds += result.observation.wall_duration_seconds
        if result.embedding_space_id != space.identity or result.mode != "documents":
            raise SemanticChunkingError(
                "provider_result_mismatch",
                "provider returned incompatible boundary embeddings",
            )
        if len(result.vectors) != len(batch) or len(result.encoded_input_sha256) != len(
            batch
        ):
            raise SemanticChunkingError(
                "invalid_vector_count", "provider returned an incomplete boundary batch"
            )
        for (input_identity, (_raw_input, indices)), fingerprint, vector in zip(
            batch, result.encoded_input_sha256, result.vectors, strict=True
        ):
            exact_encoded = f"{space.document_prefix}{_raw_input}"
            expected = EmbeddingInputIdentity.create(
                space.identity, "document", exact_encoded
            )
            if (
                expected.input_identity != input_identity
                or fingerprint != expected.encoded_input_sha256
            ):
                raise SemanticChunkingError(
                    "encoded_input_mismatch",
                    "provider input fingerprint differs from semantic boundary identity",
                )
            array = np.asarray(vector, dtype=np.float32)
            if (
                array.ndim != 1
                or array.size != space.dimensions
                or not np.isfinite(array).all()
            ):
                raise SemanticChunkingError(
                    "invalid_vector", "boundary vector has invalid shape or values"
                )
            norm = float(np.linalg.norm(array.astype(np.float64)))
            if norm == 0 or abs(norm - 1) > 1e-4:
                raise SemanticChunkingError(
                    "invalid_vector",
                    "boundary vector violates the provider normalization contract",
                )
            for index in indices:
                vectors[index] = array
            embedding_cache[input_identity] = tuple(float(value) for value in array)
    if any(vector is None for vector in vectors):
        raise SemanticChunkingError(
            "invalid_vector_count", "one or more text units were not embedded"
        )
    return tuple(vectors), len(unique), cache_hits, calls, inference_seconds


def _adjacent_distances(vectors: Sequence[np.ndarray]) -> tuple[float, ...]:
    distances: list[float] = []
    for left, right in itertools.pairwise(vectors):
        similarity = float(np.dot(left, right))
        if similarity < -1 - DOT_TOLERANCE or similarity > 1 + DOT_TOLERANCE:
            raise SemanticChunkingError(
                "invalid_similarity", "unit cosine score exceeded numerical tolerance"
            )
        similarity = min(1.0, max(-1.0, similarity))
        distances.append(1.0 - similarity)
    return tuple(distances)


def _oversized_ranges(text: str, maximum: int) -> tuple[tuple[int, int], ...]:
    ranges: list[tuple[int, int]] = []
    cursor = 0
    while cursor < len(text):
        limit = min(len(text), cursor + maximum)
        stop = limit
        if limit < len(text):
            whitespace = max(
                text.rfind(" ", cursor + 1, limit),
                text.rfind("\t", cursor + 1, limit),
            )
            if whitespace > cursor:
                stop = whitespace + 1
        if stop <= cursor:
            stop = limit
        ranges.append((cursor, stop))
        cursor = stop
    return tuple(ranges)


def _form_ranges(
    units: tuple[TextUnit, ...], distances: tuple[float, ...], config: ChunkingConfig
) -> tuple[
    tuple[tuple[int, int], ...],
    tuple[int, int, int, int, int],
    tuple[tuple[int, float], ...],
    tuple[tuple[int, float], ...],
]:
    if not units:
        return (), (0, 0, 0, 0, 0), (), ()
    maximum = config.max_characters
    minimum = config.minimum_target_characters
    threshold = config.semantic_distance_threshold
    output: list[tuple[int, int]] = []
    accepted_offsets: list[tuple[int, float]] = []
    suppressed_offsets: list[tuple[int, float]] = []
    candidates = accepted = suppressed = forced = oversized = 0
    start: int | None = None
    end: int | None = None
    for index, unit in enumerate(units):
        if index > 0 and distances[index - 1] > threshold:
            candidates += 1
            boundary = (units[index - 1].end, distances[index - 1])
            current_length = end - start if start is not None and end is not None else 0
            if current_length >= minimum:
                output.append((start, end))
                accepted += 1
                accepted_offsets.append(boundary)
                start = end = None
            else:
                suppressed += 1
                suppressed_offsets.append(boundary)
        if unit.end - unit.start > maximum:
            if start is not None and end is not None:
                output.append((start, end))
                forced += 1
            pieces = _oversized_ranges(unit.text, maximum)
            output.extend(
                (unit.start + left, unit.start + right) for left, right in pieces
            )
            oversized += 1
            forced += len(pieces) - 1
            start = end = None
            continue
        if start is None:
            start = unit.start
        if end is not None and unit.end - start > maximum:
            output.append((start, end))
            forced += 1
            start = unit.start
        end = unit.end
    if start is not None and end is not None and end > start:
        output.append((start, end))
    return (
        tuple(output),
        (candidates, accepted, suppressed, forced, oversized),
        tuple(accepted_offsets),
        tuple(suppressed_offsets),
    )


def semantic_chunk_revision(
    revision: DocumentRevision,
    config: ChunkingConfig,
    provider: EmbeddingProvider,
    *,
    batch_size: int = 32,
    embedding_cache: dict[str, tuple[float, ...]] | None = None,
) -> SemanticChunkingOutcome:
    """Embed section-local units and create constrained exact-offset chunks."""
    if config.strategy != "semantic_embedding_v1":
        raise ValueError("semantic_chunk_revision requires semantic_embedding_v1")
    if batch_size < 1 or batch_size > 256:
        raise ValueError("batch_size must be between 1 and 256")
    started = perf_counter()
    selected_cache = embedding_cache if embedding_cache is not None else {}
    config_id = _digest("cfg", config.model_dump(mode="json"))
    chunks: list[CorpusChunk] = []
    distances_for_report: list[AdjacentUnitDistance] = []
    candidate_offsets: list[SemanticBoundaryDecision] = []
    accepted_offsets: list[SemanticBoundaryDecision] = []
    suppressed_offsets: list[SemanticBoundaryDecision] = []
    total_units = unique_inputs = cache_hits = calls = 0
    inference_duration = 0.0
    candidate_count = accepted_count = suppressed_count = forced_count = (
        oversized_count
    ) = 0
    segmentation_duration = 0.0
    for section in revision.sections:
        segmentation_started = perf_counter()
        units = segment_canonical_text(section.text)
        total_units += len(units)
        if not units:
            segmentation_duration += perf_counter() - segmentation_started
            continue
        inference_before = inference_duration
        vectors, unique_count, reused_count, provider_calls, inference_seconds = (
            _embed_units(
                units,
                config,
                provider,
                batch_size=batch_size,
                embedding_cache=selected_cache,
            )
        )
        unique_inputs += unique_count
        cache_hits += reused_count
        calls += provider_calls
        inference_duration += inference_seconds
        distances = _adjacent_distances(vectors)
        for index, distance in enumerate(distances):
            distances_for_report.append(
                AdjacentUnitDistance(
                    section_id=section.section_id,
                    left_unit_index=index,
                    right_unit_index=index + 1,
                    distance=distance,
                )
            )
        ranges, counts, accepted_local, suppressed_local = _form_ranges(
            units, distances, config
        )
        candidates, accepted, suppressed, forced, oversized = counts
        candidate_count += candidates
        accepted_count += accepted
        suppressed_count += suppressed
        forced_count += forced
        oversized_count += oversized
        candidate_offsets.extend(
            SemanticBoundaryDecision(
                section_id=section.section_id,
                offset=units[index].end,
                distance=distance,
            )
            for index, distance in enumerate(distances)
            if distance > config.semantic_distance_threshold
        )
        accepted_offsets.extend(
            SemanticBoundaryDecision(
                section_id=section.section_id, offset=offset, distance=distance
            )
            for offset, distance in accepted_local
        )
        suppressed_offsets.extend(
            SemanticBoundaryDecision(
                section_id=section.section_id, offset=offset, distance=distance
            )
            for offset, distance in suppressed_local
        )
        for start, end in ranges:
            text = section.text[start:end]
            fingerprint = hashlib.sha256(text.encode("utf-8")).hexdigest()
            chunks.append(
                CorpusChunk(
                    chunk_id=CorpusChunk.identity(
                        revision.revision_id,
                        section.section_id,
                        start,
                        end,
                        config_id,
                        fingerprint,
                    ),
                    document_id=revision.document_id,
                    revision_id=revision.revision_id,
                    section_id=section.section_id,
                    section_type=section.section_type,
                    start_offset=start,
                    end_offset=end,
                    text=text,
                    text_sha256=fingerprint,
                    source=revision.source,
                    heading=section.heading,
                    page_start=section.page_start,
                    page_end=section.page_end,
                    source_location_url=section.source_location_url,
                    section_sha256=section.text_sha256,
                    chunking_config_id=config_id,
                )
            )
        segmentation_duration += (
            perf_counter()
            - segmentation_started
            - (inference_duration - inference_before)
        )
    lengths = [chunk.end_offset - chunk.start_offset for chunk in chunks]
    canonical_characters = sum(len(section.text) for section in revision.sections)
    covered = 0
    gaps = 0
    for section in revision.sections:
        section_chunks = sorted(
            (chunk.start_offset, chunk.end_offset)
            for chunk in chunks
            if chunk.section_id == section.section_id
        )
        end = 0
        for chunk_start, chunk_end in section_chunks:
            if chunk_start > end:
                gaps += chunk_start - end
            covered += max(0, chunk_end - max(chunk_start, end))
            end = max(end, chunk_end)
        if end < len(section.text):
            gaps += len(section.text) - end
    total_chunk_characters = sum(lengths)
    missing = max(0, canonical_characters - covered)
    diagnostics = SemanticChunkingDiagnostics(
        canonical_section_count=len(revision.sections),
        text_unit_count=total_units,
        embedded_unit_count=total_units,
        adjacent_distances=tuple(distances_for_report),
        candidate_boundary_offsets=tuple(candidate_offsets),
        accepted_boundary_offsets=tuple(accepted_offsets),
        suppressed_boundary_offsets=tuple(suppressed_offsets),
        candidate_semantic_boundaries=candidate_count,
        accepted_semantic_boundaries=accepted_count,
        suppressed_semantic_boundaries=suppressed_count,
        forced_size_boundaries=forced_count,
        oversized_unit_fallbacks=oversized_count,
        chunk_count=len(chunks),
        minimum_chunk_characters=min(lengths, default=0),
        median_chunk_characters=median(lengths) if lengths else 0.0,
        maximum_chunk_characters=max(lengths, default=0),
        canonical_character_count=canonical_characters,
        unique_covered_characters=covered,
        missing_canonical_characters=missing,
        repeated_characters=max(0, total_chunk_characters - covered),
        boundary_observation=SemanticBoundaryObservation(
            text_unit_count=total_units,
            unique_boundary_inputs=unique_inputs,
            operation_local_input_reuses=max(0, total_units - unique_inputs),
            operation_cache_hits=cache_hits,
            provider_calls=calls,
            provider_inference_seconds=inference_duration,
            segmentation_seconds=max(0.0, segmentation_duration),
            total_materialization_seconds=perf_counter() - started,
            input_policy=config.semantic_context_policy,
        ),
    )
    if (
        gaps
        or missing
        or any(
            chunk.end_offset - chunk.start_offset > config.max_characters
            for chunk in chunks
        )
    ):
        raise SemanticChunkingError(
            "range_invariant_failure",
            "semantic chunks failed coverage or maximum-size validation",
        )
    return SemanticChunkingOutcome(chunks=tuple(chunks), diagnostics=diagnostics)


def materialize_semantic_revision(
    store,
    revision_id: str,
    config: ChunkingConfig,
    provider: EmbeddingProvider,
    *,
    batch_size: int = 32,
    embedding_cache: dict[str, tuple[float, ...]] | None = None,
) -> tuple[SemanticChunkingOutcome, int]:
    """Infer outside a write transaction, then atomically persist complete ranges."""
    revision = store.get_revision(revision_id)
    outcome = semantic_chunk_revision(
        revision,
        config,
        provider,
        batch_size=batch_size,
        embedding_cache=embedding_cache,
    )
    try:
        inserted = store.persist_chunk_representation(
            revision_id, config, outcome.chunks
        )
    except (ValueError, ValidationError) as error:
        raise SemanticChunkingError("materialization_conflict", str(error)) from error
    return outcome, inserted
