"""Bounded local and supplied-content ingestion into canonical corpus revisions."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from pydantic import BaseModel, ConfigDict

from aion.retrieval.corpus import (
    CanonicalizationProfile,
    IngestionManifest,
    StoredSection,
)
from aion.retrieval.document_extraction import extract_html, extract_pdf
from aion.retrieval.document_fetch import DocumentRetrievalConfig
from aion.retrieval.documents import SourceReference
from aion.retrieval.errors import DocumentExtractionError
from aion.retrieval.storage import SQLiteCorpusStore


class IngestionOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    status: Literal[
        "unsupported_format",
        "decode_failure",
        "extraction_failure",
        "unavailable",
        "partial",
        "complete",
    ]
    revision_id: str | None = None
    metadata_snapshot_id: str | None = None
    observation_id: str | None = None
    section_count: int = 0
    message: str | None = None


def _markdown_sections(text: str, source_url: str) -> tuple[StoredSection, ...]:
    """Split only ATX headings outside fenced blocks; retain exact source slices."""
    lines = text.splitlines(keepends=True)
    starts = []
    offset = 0
    fenced = False
    for line in lines:
        stripped = line.lstrip()
        if re.match(r"^(```|~~~)", stripped):
            fenced = not fenced
        match = (
            None
            if fenced
            else re.match(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*(?:\r?\n)?$", line)
        )
        if match:
            starts.append((offset, match.group(2).strip()))
        offset += len(line)
    if not text:
        return ()
    boundaries = [0] + [pos for pos, _ in starts if pos > 0]
    ranges = list(zip(boundaries, boundaries[1:] + [len(text)], strict=True))
    output = []
    for index, (start, end) in enumerate(ranges):
        body = text[start:end]
        if not body.strip():
            continue
        heading = None
        if starts:
            eligible = [(pos, title) for pos, title in starts if pos <= start]
            if eligible:
                heading = eligible[-1][1]
        output.append(
            StoredSection(
                section_id=f"markdown-{len(output) + 1:04d}",
                section_type="document_text",
                text=body,
                heading=heading,
                source_location_url=source_url,
            )
        )
    return tuple(output)


class CanonicalIngestionService:
    """Small format adapter; acquisition itself remains the caller's responsibility."""

    def __init__(
        self, store: SQLiteCorpusStore, *, max_input_bytes: int = 20 * 1024 * 1024
    ):
        if max_input_bytes < 1:
            raise ValueError("max_input_bytes must be positive")
        self.store = store
        self.max_input_bytes = max_input_bytes

    def ingest_bytes(
        self,
        source: SourceReference,
        data: bytes,
        format: str,
        *,
        source_url: str | None = None,
        provider_revision_id: str | None = None,
        provider_revision_timestamp=None,
    ) -> IngestionOutcome:
        if len(data) > self.max_input_bytes:
            return IngestionOutcome(
                status="extraction_failure",
                message="input exceeds configured byte limit",
            )
        if format not in {"plain_text", "markdown", "html", "pdf"}:
            return IngestionOutcome(
                status="unsupported_format", message=f"unsupported format: {format}"
            )
        url = source_url or source.canonical_url
        profile = CanonicalizationProfile.for_format(
            format, maximum_input_bytes=self.max_input_bytes
        )
        manifest_args = {
            "byte_count": len(data),
            "source_bytes_sha256": hashlib.sha256(data).hexdigest(),
        }
        limitations: tuple[str, ...] = ()
        title = None
        pages = processed = None
        if format == "plain_text":
            try:
                text = data.decode("utf-8-sig", errors="strict")
            except UnicodeDecodeError as error:
                return IngestionOutcome(status="decode_failure", message=str(error))
            original_chars = len(text)
            text = text[: profile.maximum_characters]
            truncated = len(text) < original_chars
            sections = (
                (
                    StoredSection(
                        section_id="text-0001",
                        section_type="document_text",
                        text=text,
                        source_location_url=url,
                        truncated=truncated,
                    ),
                )
                if text.strip()
                else ()
            )
            status = "partial" if truncated else "complete"
            encoding = "utf-8-sig"
        elif format == "markdown":
            try:
                text = data.decode("utf-8-sig", errors="strict")
            except UnicodeDecodeError as error:
                return IngestionOutcome(status="decode_failure", message=str(error))
            original_len = len(text)
            text = text[: profile.maximum_characters]
            sections = _markdown_sections(text, url)
            if original_len > len(text) and sections:
                sections = (
                    *sections[:-1],
                    sections[-1].model_copy(update={"truncated": True}),
                )
            status = "partial" if original_len > len(text) else "complete"
            encoding = "utf-8-sig"
        elif format in {"html", "pdf"}:
            payload = SimpleNamespace(body=data, detected_format=format, final_url=url)
            try:
                result = (
                    extract_html(
                        payload,
                        config=DocumentRetrievalConfig(
                            max_extracted_characters=profile.maximum_characters,
                            max_sections=profile.maximum_sections,
                            max_pdf_pages=profile.maximum_pages,
                        ),
                    )
                    if format == "html"
                    else extract_pdf(
                        payload,
                        config=DocumentRetrievalConfig(
                            max_extracted_characters=profile.maximum_characters,
                            max_sections=profile.maximum_sections,
                            max_pdf_pages=profile.maximum_pages,
                        ),
                    )
                )
            except (DocumentExtractionError, ValueError) as error:
                return IngestionOutcome(status="extraction_failure", message=str(error))
            sections = result.sections
            status = "unavailable" if not sections else "partial"
            limitations = result.limitations
            title = result.document_title
            pages, processed = result.page_count, result.pages_processed
            encoding = None
        if not sections:
            return IngestionOutcome(
                status="unavailable",
                message="no usable canonical content was extracted",
            )
        manifest = IngestionManifest(
            profile_id=profile.profile_id,
            input_format=format,
            extraction_status="partial" if status == "partial" else "complete",
            **manifest_args,
            encoding=encoding,
            extracted_characters=sum(len(item.text) for item in sections),
            retained_characters=sum(len(item.text) for item in sections),
            pages_processed=processed,
            page_count=pages,
            section_count=len(sections),
            document_title=title,
            limitations=limitations,
        )
        revision, snapshot, observation = self.store.ingest_revision(
            source,
            sections,
            profile=profile,
            provider_revision_id=provider_revision_id,
            provider_revision_timestamp=provider_revision_timestamp,
            acquisition_method="supplied_content",
            manifest=manifest,
        )
        return IngestionOutcome(
            status=status,
            revision_id=revision.revision_id,
            metadata_snapshot_id=snapshot.metadata_snapshot_id,
            observation_id=observation.observation_id,
            section_count=len(sections),
        )

    def ingest_local_file(
        self,
        *,
        root: str | Path,
        namespace: str,
        relative_path: str,
        source_metadata: dict,
        format: str | None = None,
    ) -> IngestionOutcome:
        if not namespace.strip():
            return IngestionOutcome(
                status="extraction_failure",
                message="import namespace must not be empty",
            )
        try:
            root_path = Path(root).resolve(strict=True)
        except OSError:
            return IngestionOutcome(
                status="extraction_failure",
                message="selected import root is unavailable",
            )
        requested = Path(relative_path)
        if requested.is_absolute() or ".." in requested.parts:
            return IngestionOutcome(
                status="extraction_failure", message="path must be root-relative"
            )
        try:
            path = (root_path / requested).resolve(strict=True)
        except OSError:
            return IngestionOutcome(
                status="extraction_failure", message="root-relative file is unavailable"
            )
        if not path.is_relative_to(root_path) or not path.is_file():
            return IngestionOutcome(
                status="extraction_failure",
                message="file must remain within the selected import root",
            )
        normalized = path.relative_to(root_path).as_posix()
        source_id = hashlib.sha256(f"{namespace}\0{normalized}".encode()).hexdigest()
        allowed_metadata = {
            "doi",
            "source_type",
            "publication_year",
            "publication_date",
            "authors",
            "publication_source",
            "open_access",
            "is_retracted",
            "peer_review_status",
        }
        source = SourceReference(
            provider="local_file",
            provider_source_id=source_id,
            title=str(source_metadata.get("title") or path.name),
            canonical_url=f"local://{hashlib.sha256(namespace.encode()).hexdigest()[:16]}/{source_id}",
            **{
                key: value
                for key, value in source_metadata.items()
                if key in allowed_metadata
            },
        )
        try:
            with path.open("rb") as stream:
                data = stream.read(self.max_input_bytes + 1)
        except OSError:
            return IngestionOutcome(
                status="extraction_failure",
                message="could not read selected root-relative file",
            )
        chosen = format or path.suffix.lower().lstrip(".")
        chosen = {
            "txt": "plain_text",
            "text": "plain_text",
            "md": "markdown",
            "htm": "html",
        }.get(chosen, chosen)
        return self.ingest_bytes(source, data, chosen, source_url=source.canonical_url)
