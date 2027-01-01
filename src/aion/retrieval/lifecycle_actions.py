"""Canonical ingestion and retrieval-resource actions for research plans."""

from __future__ import annotations

from time import perf_counter

from aion.plan_executor import (
    ActionOutcome,
    CanonicalIngestionOutput,
    ExpectedActionFailure,
    PreparedRetrievalResourcesOutput,
    StepResourceMeasurements,
)
from aion.research_plans import (
    CanonicalIngestionInputs,
    PrepareCorpusRetrievalInputs,
)
from aion.retrieval.corpus import (
    CanonicalizationProfile,
    IngestionManifest,
    StoredSection,
)
from aion.retrieval.dense import DenseIndexConfiguration, DenseIndexError
from aion.retrieval.storage import (
    CorpusNotFoundError,
    LexicalIndexError,
)


class CanonicalCorpusLifecycleHandlers:
    """Handlers over existing workspace, corpus, chunk and index services."""

    def __init__(self, *, workspace, corpus_store, dense_index_manager=None):
        self.workspace = workspace
        self.store = corpus_store
        self.dense = dense_index_manager

    @property
    def handlers(self):
        return {
            "ingest_canonical_source": self.ingest,
            "prepare_corpus_retrieval": self.prepare,
        }

    def ingest(self, step, inputs: CanonicalIngestionInputs, context):
        started = perf_counter()
        try:
            entry = self.workspace.resolve(inputs.source_id)
        except Exception as error:
            raise ExpectedActionFailure("source_unavailable", str(error)) from error
        inspected = entry.inspected
        if not inspected.sections or inspected.content_availability in {
            "metadata_only",
            "content_unavailable",
        }:
            raise ExpectedActionFailure(
                "source_content_unavailable",
                "the acquired source has no extracted sections to ingest",
            )
        profile = CanonicalizationProfile.for_format("provided_sections")
        chunking_id = self.store.index_configuration(
            inputs.chunking
        ).chunking_configuration_id
        try:
            self.store.get_collection(inputs.collection_id)
            from aion.retrieval.corpus import CanonicalDocument, DocumentRevision

            document = CanonicalDocument.from_source(inspected.source)
            stored_sections = tuple(
                StoredSection.from_content_section(section)
                for section in inspected.sections
            )
            predicted = DocumentRevision.create_v2(document, stored_sections, profile)
            existing = self.store.connection.execute(
                "SELECT 1 FROM revisions WHERE revision_id=?", (predicted.revision_id,)
            ).fetchone()
            previous_chunks = self.store.connection.execute(
                "SELECT count(*) FROM chunks WHERE revision_id=? AND chunking_configuration_id=?",
                (predicted.revision_id, chunking_id),
            ).fetchone()[0]
            manifest = IngestionManifest(
                profile_id=profile.profile_id,
                input_format="provided_sections",
                extraction_status=(
                    "complete"
                    if inspected.content_availability == "full_document_content"
                    else "partial"
                ),
                extracted_characters=sum(
                    len(section.text) for section in inspected.sections
                ),
                retained_characters=sum(
                    len(section.text) for section in inspected.sections
                ),
                section_count=len(inspected.sections),
                document_title=inspected.document_title or inspected.source.title,
                limitations=inspected.limitations,
            )
            revision, snapshot, observation = self.store.ingest_revision(
                inspected.source,
                inspected.sections,
                profile=profile,
                config=inputs.chunking,
                provider_revision_id=inspected.revision_id,
                provider_revision_timestamp=inspected.revision_timestamp,
                acquisition_method=inspected.retrieval_method,
                manifest=manifest,
            )
            prior_membership = self.store.connection.execute(
                "SELECT revision_id FROM collection_membership WHERE collection_id=? AND document_id=?",
                (inputs.collection_id, revision.document_id),
            ).fetchone()
            if inputs.membership_policy == "replace_if_revision_matches":
                self.store.replace_collection_revision(
                    inputs.collection_id,
                    revision.document_id,
                    inputs.expected_current_revision_id,
                    revision.revision_id,
                )
            else:
                self.store.add_revision_to_collection_if_absent(
                    inputs.collection_id, revision.document_id, revision.revision_id
                )
            chunks_added = (
                self.store.connection.execute(
                    "SELECT count(*) FROM chunks WHERE revision_id=? AND chunking_configuration_id=?",
                    (revision.revision_id, chunking_id),
                ).fetchone()[0]
                - previous_chunks
            )
        except ExpectedActionFailure:
            raise
        except CorpusNotFoundError as error:
            raise ExpectedActionFailure("collection_unavailable", str(error)) from error
        except Exception as error:
            raise ExpectedActionFailure(
                "canonical_ingestion_failed", str(error)
            ) from error
        return ActionOutcome(
            output=CanonicalIngestionOutput(
                output_type="canonical_ingestion",
                source_id=entry.key,
                collection_id=inputs.collection_id,
                document_id=revision.document_id,
                revision_id=revision.revision_id,
                metadata_snapshot_id=snapshot.metadata_snapshot_id,
                observation_id=observation.observation_id,
                content_availability=inspected.content_availability,
                section_count=len(revision.sections),
                revision_reused=existing is not None,
                membership_added=prior_membership is None,
                chunking_configuration_id=chunking_id,
                chunks_added=max(0, chunks_added),
            ),
            limitations=inspected.limitations,
            resources=StepResourceMeasurements(
                tool_requests=1,
                http_requests=0,
                elapsed_ms=(perf_counter() - started) * 1000,
            ),
        )

    def prepare(self, step, inputs: PrepareCorpusRetrievalInputs, context):
        started = perf_counter()
        try:
            self.store.get_collection(inputs.collection_id)
            provider = None
            space = inputs.embedding_space
            if inputs.retrieval_mode in {"dense", "hybrid"}:
                if self.dense is None:
                    raise ExpectedActionFailure(
                        "dense_index_unavailable",
                        "dense preparation requires a configured DenseIndexManager",
                    )
                provider = self.dense.embedding_provider
                if provider is None:
                    raise ExpectedActionFailure(
                        "embedding_provider_unavailable",
                        "dense preparation requires an explicitly configured embedding provider",
                    )
                if provider.space.identity != space.identity:
                    raise ExpectedActionFailure(
                        "incompatible_embedding_space",
                        "configured embedding provider does not match requested space",
                    )
            chunks_added, _generation = self.store.materialize_chunks(inputs.chunking)
            chunking_id = self.store.index_configuration(
                inputs.chunking
            ).chunking_configuration_id
            lexical_descriptor = None
            dense_descriptor = None
            lexical_configuration_id = None
            lexical_index_identity = None
            dense_configuration_id = None
            dense_index_identity = None
            lexical_built = False
            dense_built = False
            lexical_reused = False
            dense_reused = False
            embedding_observation = None

            if inputs.retrieval_mode in {"sparse", "hybrid"}:
                lexical = self.store.index_configuration(inputs.chunking)
                try:
                    descriptor = self.store.get_index_descriptor(
                        lexical.configuration_id
                    )
                    audit = self.store.audit_index(lexical.configuration_id)
                    fresh = audit.passed
                except LexicalIndexError:
                    descriptor = None
                    fresh = False
                if not fresh:
                    if descriptor is None and not inputs.prepare_missing:
                        raise ExpectedActionFailure(
                            "index_unavailable", "compatible lexical index is missing"
                        )
                    if descriptor is not None and not inputs.refresh_stale:
                        raise ExpectedActionFailure(
                            "stale_index", "compatible lexical index is stale"
                        )
                    descriptor = self.store.build_index(lexical)
                    lexical_built = True
                else:
                    lexical_reused = True
                lexical_descriptor = descriptor
                lexical_configuration_id = descriptor.configuration.configuration_id
                lexical_index_identity = descriptor.index_identity

            if inputs.retrieval_mode in {"dense", "hybrid"}:
                dense_config = DenseIndexConfiguration(
                    chunking_configuration_id=chunking_id,
                    embedding_space_id=space.identity,
                )
                try:
                    descriptor = self.dense.get_descriptor(
                        dense_config.configuration_id
                    )
                    audit = self.dense.audit_index(dense_config.configuration_id)
                    fresh = audit.passed
                except DenseIndexError:
                    descriptor = None
                    fresh = False
                if not fresh:
                    if descriptor is None and not inputs.prepare_missing:
                        raise ExpectedActionFailure(
                            "index_unavailable", "compatible dense index is missing"
                        )
                    if descriptor is not None and not inputs.refresh_stale:
                        raise ExpectedActionFailure(
                            "stale_index", "compatible dense index is stale"
                        )
                    materialized = self.dense.materialize_embeddings(
                        space, provider, chunking_id
                    )
                    embedding_observation = materialized.observation
                    if not materialized.complete:
                        raise ExpectedActionFailure(
                            "embedding_preparation_failed",
                            "embedding materialization did not complete",
                        )
                    descriptor = self.dense.build_index(dense_config)
                    dense_built = True
                else:
                    dense_reused = True
                dense_descriptor = descriptor
                dense_configuration_id = descriptor.configuration.configuration_id
                dense_index_identity = descriptor.index_identity
        except ExpectedActionFailure:
            raise
        except CorpusNotFoundError as error:
            raise ExpectedActionFailure("collection_unavailable", str(error)) from error
        except (LexicalIndexError, DenseIndexError, ValueError, RuntimeError) as error:
            raise ExpectedActionFailure(
                "index_preparation_failed", str(error)
            ) from error
        elapsed = perf_counter() - started
        return ActionOutcome(
            output=PreparedRetrievalResourcesOutput(
                output_type="prepared_retrieval_resources",
                collection_id=inputs.collection_id,
                retrieval_mode=inputs.retrieval_mode,
                chunking_configuration_id=chunking_id,
                lexical_configuration_id=lexical_configuration_id,
                lexical_index_identity=lexical_index_identity,
                dense_configuration_id=dense_configuration_id,
                dense_index_identity=dense_index_identity,
                lexical_descriptor=lexical_descriptor,
                dense_descriptor=dense_descriptor,
                chunks_added=chunks_added,
                lexical_index_built=lexical_built,
                dense_index_built=dense_built,
                lexical_index_reused=lexical_reused,
                dense_index_reused=dense_reused,
                embedding_observations=embedding_observation,
                elapsed_seconds=elapsed,
            ),
            resources=StepResourceMeasurements(
                tool_requests=1,
                http_requests=0,
                elapsed_ms=elapsed * 1000,
            ),
        )
