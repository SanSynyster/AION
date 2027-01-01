"""Deterministic section-aware chunking over exact canonical character ranges."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from statistics import mean
from typing import Literal

from pydantic import BaseModel, ConfigDict

from aion.retrieval.corpus import (
    ChunkingConfig,
    CorpusChunk,
    DocumentRevision,
    _digest,
)


@dataclass(frozen=True, slots=True)
class _Span:
    start: int
    end: int
    boundary: Literal[
        "fixed",
        "paragraph",
        "line",
        "sentence",
        "whitespace",
        "hard",
        "structure",
        "end",
    ]


class ChunkingDiagnostics(BaseModel):
    """Exact character-range diagnostics; no relevance judgments are involved."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    chunk_count: int
    minimum_chunk_characters: int
    maximum_chunk_characters: int
    mean_chunk_characters: float
    total_canonical_characters: int
    total_chunk_characters: int
    unique_covered_characters: int
    coverage_gaps: int
    actual_overlap_characters: int
    duplicate_character_volume: int
    size_distribution: tuple[tuple[int, int], ...]
    structural_block_splits: int
    hard_boundary_fallbacks: int


_BOUNDARY_PATTERNS: dict[str, re.Pattern[str]] = {
    "paragraph": re.compile(r"\r?\n[ \t]*\r?\n(?:[ \t]*\r?\n)*"),
    "line": re.compile(r"\r\n|\n|\r"),
    # A deliberately small sentence heuristic; punctuation must be followed by
    # whitespace or the end of the section. It does not claim full NLP parsing.
    "sentence": re.compile(r"[.!?]+(?=[ \t]+|$)"),
    "whitespace": re.compile(r"\s+"),
}
_PARAGRAPH_PATTERN = _BOUNDARY_PATTERNS["paragraph"]


def _boundary_positions(text: str, kind: str) -> tuple[int, ...]:
    pattern = _BOUNDARY_PATTERNS[kind]
    return tuple(match.end() for match in pattern.finditer(text))


def _recursive_spans(text: str, config: ChunkingConfig) -> tuple[_Span, ...]:
    if not text:
        return ()
    hierarchy = config.separator_hierarchy or ()
    boundaries = {kind: _boundary_positions(text, kind) for kind in hierarchy}
    spans: list[_Span] = []
    start = 0
    length = len(text)
    while start < length:
        limit = min(length, start + config.max_characters)
        end = limit
        selected: str = "hard" if limit < length else "end"
        if limit < length:
            minimum = start + config.overlap_characters
            found = False
            for kind in hierarchy:
                positions = boundaries[kind]
                index = bisect_right(positions, limit) - 1
                if index >= 0 and positions[index] > minimum:
                    end = positions[index]
                    selected = kind
                    found = True
                    break
            if not found:
                end = limit
                selected = "hard"
        spans.append(_Span(start=start, end=end, boundary=selected))
        if end == length:
            break
        next_start = end - config.overlap_characters
        if next_start <= start:
            raise ValueError("recursive chunking failed to make forward progress")
        start = next_start
    return tuple(spans)


def _structural_block_ends(text: str) -> tuple[int, ...]:
    """Infer paragraph block ends from exact blank-line separators in a section."""
    if not text:
        return ()
    ends = [match.end() for match in _PARAGRAPH_PATTERN.finditer(text)]
    if not ends or ends[-1] != len(text):
        ends.append(len(text))
    return tuple(ends)


def _structure_spans(text: str, config: ChunkingConfig) -> tuple[_Span, ...]:
    if not text:
        return ()
    block_ends = _structural_block_ends(text)
    spans: list[_Span] = []
    start = 0
    while start < len(text):
        selected_end = start
        first_block_index = bisect_right(block_ends, start)
        first_end = block_ends[first_block_index]
        if first_end - start > config.max_characters:
            # Split a large inferred block once; do not rescan its shrinking
            # suffix on every emitted chunk.
            spans.extend(
                _Span(
                    start=start + span.start,
                    end=start + span.end,
                    boundary=span.boundary,
                )
                for span in _recursive_spans(text[start:first_end], config)
            )
            if first_end == len(text):
                break
            start = first_end - config.overlap_characters
            continue
        overflowing_block_end: int | None = None
        for block_index in range(first_block_index, len(block_ends)):
            block_end = block_ends[block_index]
            if block_end - start <= config.max_characters:
                selected_end = block_end
                continue
            overflowing_block_end = block_end
            break
        if (
            overflowing_block_end is not None
            and selected_end - start <= config.overlap_characters
        ):
            # Do not emit a tiny overlap-only tail of a completed block. Merge
            # that tail with the start of the following oversized block and
            # use the same exact-range recursive fallback.
            spans.extend(
                _Span(
                    start=start + span.start,
                    end=start + span.end,
                    boundary=span.boundary,
                )
                for span in _recursive_spans(text[start:overflowing_block_end], config)
            )
            if overflowing_block_end == len(text):
                break
            start = overflowing_block_end - config.overlap_characters
            continue
        spans.append(_Span(start=start, end=selected_end, boundary="structure"))
        if selected_end == len(text):
            break
        # Small structural blocks can be shorter than the requested overlap.
        # In that case overlap is boundary-aware and falls back to zero so the
        # next block begins with forward progress.
        next_start = (
            selected_end - config.overlap_characters
            if selected_end - start > config.overlap_characters
            else selected_end
        )
        if next_start <= start:
            raise ValueError("structure-aware chunking failed to make forward progress")
        start = next_start
    return tuple(spans)


def _spans_for_text(text: str, config: ChunkingConfig) -> tuple[_Span, ...]:
    if not text:
        return ()
    if config.strategy == "recursive_characters_v1":
        return _recursive_spans(text, config)
    if config.strategy == "structure_aware_v1":
        return _structure_spans(text, config)
    spans: list[_Span] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + config.max_characters)
        spans.append(_Span(start=start, end=end, boundary="fixed"))
        if end == len(text):
            break
        start = end - config.overlap_characters
    return tuple(spans)


def chunk_revision(
    revision: DocumentRevision, config: ChunkingConfig
) -> tuple[CorpusChunk, ...]:
    """Create deterministic exact-substring chunks, preserving section boundaries."""
    if config.strategy == "semantic_embedding_v1":
        raise ValueError(
            "semantic embedding chunking requires materialize_semantic_revision"
        )
    config_id = _digest("cfg", config.model_dump(mode="json"))
    result: list[CorpusChunk] = []
    for section in revision.sections:
        if not section.text:
            continue
        # Shared per section, including for fixed-character compatibility.
        section_fingerprint = section.text_sha256
        for span in _spans_for_text(section.text, config):
            text = section.text[span.start : span.end]
            fingerprint = sha256(text.encode("utf-8")).hexdigest()
            result.append(
                CorpusChunk(
                    chunk_id=CorpusChunk.identity(
                        revision.revision_id,
                        section.section_id,
                        span.start,
                        span.end,
                        config_id,
                        fingerprint,
                    ),
                    document_id=revision.document_id,
                    revision_id=revision.revision_id,
                    section_id=section.section_id,
                    section_type=section.section_type,
                    start_offset=span.start,
                    end_offset=span.end,
                    text=text,
                    text_sha256=fingerprint,
                    source=revision.source,
                    heading=section.heading,
                    page_start=section.page_start,
                    page_end=section.page_end,
                    source_location_url=section.source_location_url,
                    section_sha256=section_fingerprint,
                    chunking_config_id=config_id,
                )
            )
    return tuple(result)


def chunking_diagnostics(
    revision: DocumentRevision,
    config: ChunkingConfig,
    chunks: tuple[CorpusChunk, ...] | None = None,
) -> ChunkingDiagnostics:
    """Summarize exact range coverage, overlap and strategy boundary decisions."""
    chunks = chunks if chunks is not None else chunk_revision(revision, config)
    spans_by_section: dict[str, tuple[_Span, ...]] = {
        section.section_id: _spans_for_text(section.text, config)
        for section in revision.sections
    }
    expected_ranges = [
        (section.section_id, span.start, span.end)
        for section in revision.sections
        for span in spans_by_section[section.section_id]
    ]
    observed_ranges = [
        (chunk.section_id, chunk.start_offset, chunk.end_offset) for chunk in chunks
    ]
    expected_config_id = _digest("cfg", config.model_dump(mode="json"))
    if observed_ranges != expected_ranges or any(
        chunk.document_id != revision.document_id
        or chunk.revision_id != revision.revision_id
        or chunk.chunking_config_id != expected_config_id
        for chunk in chunks
    ):
        raise ValueError("diagnostic chunks do not match revision and configuration")
    all_spans = [span for spans in spans_by_section.values() for span in spans]
    lengths = [span.end - span.start for span in all_spans]
    unique_covered = 0
    gaps = 0
    overlap = 0
    structural_splits = 0
    for section in revision.sections:
        spans = spans_by_section[section.section_id]
        covered_end = 0
        block_end_set = (
            set(_structural_block_ends(section.text))
            if config.strategy == "structure_aware_v1"
            else set()
        )
        for span in spans:
            if span.start > covered_end:
                gaps += span.start - covered_end
                unique_covered += span.end - span.start
            elif span.start < covered_end:
                overlap += min(covered_end, span.end) - span.start
                unique_covered += max(0, span.end - covered_end)
            else:
                unique_covered += span.end - span.start
            if (
                config.strategy == "structure_aware_v1"
                and span.end < len(section.text)
                and span.end not in block_end_set
            ):
                structural_splits += 1
            covered_end = max(covered_end, span.end)
        if covered_end < len(section.text):
            gaps += len(section.text) - covered_end
    size_counts = Counter(lengths)
    total_chunk_chars = sum(lengths)
    return ChunkingDiagnostics(
        chunk_count=len(chunks),
        minimum_chunk_characters=min(lengths, default=0),
        maximum_chunk_characters=max(lengths, default=0),
        mean_chunk_characters=mean(lengths) if lengths else 0.0,
        total_canonical_characters=sum(
            len(section.text) for section in revision.sections
        ),
        total_chunk_characters=total_chunk_chars,
        unique_covered_characters=unique_covered,
        coverage_gaps=gaps,
        actual_overlap_characters=overlap,
        duplicate_character_volume=total_chunk_chars - unique_covered,
        size_distribution=tuple(sorted(size_counts.items())),
        structural_block_splits=structural_splits,
        hard_boundary_fallbacks=sum(span.boundary == "hard" for span in all_spans),
    )
