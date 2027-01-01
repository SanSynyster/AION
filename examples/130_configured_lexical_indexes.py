"""Offline configuration-isolated FTS5 indexes and generation lifecycle."""

from __future__ import annotations

import tempfile
from pathlib import Path

from aion.retrieval.corpus import ChunkingConfig
from aion.retrieval.documents import ContentSection, SourceReference
from aion.retrieval.results import RetrievalRequest
from aion.retrieval.storage import LexicalIndexError, SQLiteCorpusStore


def main() -> None:
    source = SourceReference(
        provider="synthetic-011c",
        provider_source_id="fictional-lumen-report",
        title="Fictional lumen chamber observations",
        canonical_url="https://example.invalid/lumen-report",
    )
    original_text = (
        "Muon tracer pulses were recorded in the lumen chamber. "
        "Repeated calibration reduced chamber drift. "
        "The synthetic MTR-7 sensor measured stable muon counts. "
    ) * 8
    sections = (
        ContentSection(
            section_id="methods",
            section_type="document_text",
            heading="Methods",
            text=original_text,
        ),
        ContentSection(
            section_id="results",
            section_type="document_text",
            heading="Results",
            text="The fictional chamber showed stable tracer readings.",
        ),
    )
    with tempfile.TemporaryDirectory(prefix="aion-index-011c-") as folder:
        path = Path(folder) / "corpus.sqlite"
        with SQLiteCorpusStore(path) as store:
            small = ChunkingConfig(max_characters=90, overlap_characters=10)
            large = ChunkingConfig(max_characters=180, overlap_characters=20)
            revision, _, _ = store.ingest_revision(source, sections, config=small)
            collection = store.create_collection("fictional-lumen")
            store.add_revision_to_collection_if_absent(
                collection.collection_id, revision.document_id, revision.revision_id
            )
            store.materialize_chunks(large)

            small_config = store.index_configuration(small)
            large_config = store.index_configuration(large)
            small_descriptor = store.build_index(small_config)
            large_descriptor = store.build_index(large_config)
            print("Independent lexical index descriptors:")
            print(
                f"  90-char config: {small_config.configuration_id} index={small_descriptor.index_identity}"
            )
            print(
                f"  180-char config: {large_config.configuration_id} index={large_descriptor.index_identity}"
            )
            for config in (small_config, large_config):
                result = store.retrieve(
                    RetrievalRequest(
                        query="muon tracer",
                        collection_id=collection.collection_id,
                        configuration_id=config.configuration_id,
                        expected_index_identity=store.get_index_descriptor(
                            config.configuration_id
                        ).index_identity,
                    )
                )
                print(
                    f"  query via {config.chunking_configuration_id[:16]} returned {len(result.hits)} hits; configs={[hit.chunk.chunking_config_id[:12] for hit in result.hits]}"
                )

            small_generation = store.chunk_generation(
                small_config.chunking_configuration_id
            )
            same, _, _ = store.ingest_revision(
                source.model_copy(update={"title": "Retitled fictional report"}),
                sections,
                config=small,
            )
            assert same.revision_id == revision.revision_id
            assert (
                store.chunk_generation(small_config.chunking_configuration_id)
                == small_generation
            )
            print(f"metadata-only update preserved generation {small_generation}")

            changed_sections = (
                sections[0].model_copy(
                    update={
                        "text": original_text + " Additional fictional chamber note."
                    }
                ),
                sections[1],
            )
            changed, _, _ = store.ingest_revision(
                source, changed_sections, config=small
            )
            try:
                store.retrieve(
                    RetrievalRequest(
                        query="muon tracer",
                        collection_id=collection.collection_id,
                        configuration_id=small_config.configuration_id,
                    )
                )
            except LexicalIndexError as error:
                print(f"new chunks correctly made the selected index stale: {error}")
            store.replace_collection_revision(
                collection.collection_id,
                revision.document_id,
                revision.revision_id,
                changed.revision_id,
            )
            rebuilt = store.build_index(small_config)
            repeated = store.build_index(small_config)
            print(
                f"rebuilt index identity={rebuilt.index_identity}; repeat stable={rebuilt.index_identity == repeated.index_identity}"
            )
            audit = store.audit_index(small_config.configuration_id)
            print(
                f"explicit integrity audit passed={audit.passed}, chunks_checked={audit.checked_chunks}, duration={audit.elapsed_seconds:.6f}s"
            )


if __name__ == "__main__":
    main()
