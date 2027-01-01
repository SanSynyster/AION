"""Offline demonstration of canonical format ingestion and revision lifecycle."""

from __future__ import annotations

import tempfile
from pathlib import Path

from aion.retrieval.documents import SourceReference
from aion.retrieval.ingestion import CanonicalIngestionService
from aion.retrieval.storage import SQLiteCorpusStore


def tiny_pdf() -> bytes:
    """A tiny original one-page PDF containing selectable synthetic text."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length 62 >>\nstream\nBT /F1 12 Tf 72 720 Td (Fictional muon chamber record) Tj ET\nendstream",
    ]
    data = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, body in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f"{index} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = len(data)
    data.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        data.extend(f"{offset:010d} 00000 n \n".encode())
    data.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(data)


def source(key: str, title: str) -> SourceReference:
    return SourceReference(
        provider="aion-example",
        provider_source_id=key,
        title=title,
        canonical_url=f"local://example/{key}",
    )


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="aion-ingestion-") as folder:
        root = Path(folder)
        import_root = root / "files"
        import_root.mkdir()
        (import_root / "notes.txt").write_text(
            "Muon chamber drift was measured.\n", encoding="utf-8"
        )
        (import_root / "protocol.md").write_text(
            "# Protocol\nMuon tracer procedure.\n\n## Result\nStable drift.\n",
            encoding="utf-8",
        )
        with SQLiteCorpusStore(root / "corpus.sqlite") as store:
            service = CanonicalIngestionService(store)
            html = service.ingest_bytes(
                source("html", "HTML fixture"),
                b"<article><h1>Muon study</h1><p>Chamber drift record.</p></article>",
                "html",
            )
            pdf = service.ingest_bytes(source("pdf", "PDF fixture"), tiny_pdf(), "pdf")
            text = service.ingest_local_file(
                root=import_root,
                namespace="synthetic",
                relative_path="notes.txt",
                source_metadata={"title": "Notes"},
            )
            markdown = service.ingest_local_file(
                root=import_root,
                namespace="synthetic",
                relative_path="protocol.md",
                source_metadata={"title": "Protocol"},
            )
            print("format results:")
            for label, result in (
                ("HTML", html),
                ("PDF", pdf),
                ("text", text),
                ("Markdown", markdown),
            ):
                print(
                    f"  {label}: {result.status}, revision={result.revision_id}, sections={result.section_count}"
                )

            first = store.get_revision(text.revision_id)
            same_content_new_metadata = service.ingest_bytes(
                SourceReference(
                    provider="local_file",
                    provider_source_id=first.source.provider_source_id,
                    title="Updated title",
                    canonical_url=first.source.canonical_url,
                ),
                b"Muon chamber drift was measured.\n",
                "plain_text",
            )
            print(
                f"metadata-only update reused revision: {same_content_new_metadata.revision_id == text.revision_id}"
            )
            collection = store.create_collection("synthetic-notes")
            store.add_revision_to_collection_if_absent(
                collection.collection_id, first.document_id, first.revision_id
            )
            (import_root / "notes.txt").write_text(
                "Muon chamber drift changed.\n", encoding="utf-8"
            )
            changed = service.ingest_local_file(
                root=import_root,
                namespace="synthetic",
                relative_path="notes.txt",
                source_metadata={"title": "Notes"},
            )
            store.replace_collection_revision(
                collection.collection_id,
                first.document_id,
                first.revision_id,
                changed.revision_id,
            )
            print(
                f"changed content created revision: {changed.revision_id != first.revision_id}"
            )
            print(
                f"historical revision remains resolvable: {store.get_revision(first.revision_id).revision_id == first.revision_id}"
            )


if __name__ == "__main__":
    main()
