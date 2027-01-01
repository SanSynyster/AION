"""Inspect Phase 2 capability composition without executing retrieval work."""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

from aion.adaptive_retrieval import (
    AdaptiveRetrievalRequest,
    CapabilityConfiguration,
    RetrievalResourceLimits,
)
from aion.evidence_coverage import EvidenceRequirementSet, RequirementEntry
from aion.phase2_capabilities import (
    Phase2CapabilityResolver,
    Phase2ResearchConfiguration,
    Phase2RetrievalProfile,
    Phase2RuntimeDependencies,
)
from aion.query_understanding import EvidenceRequirement, OriginalQuery
from aion.research_plans import (
    AdaptiveCorpusRetrievalInputs,
    CorpusRetrievalInputs,
    PrepareCorpusRetrievalInputs,
)
from aion.research_run import ResearchDependencies, ResearchRunConfig
from aion.retrieval.context_configurations import (
    ContextExpansionConfig,
    ContextSelectionConfig,
)
from aion.retrieval.corpus import ChunkingConfig
from aion.retrieval.dense import DenseIndexConfiguration, DenseIndexManager
from aion.retrieval.documents import ContentSection, SourceReference
from aion.retrieval.embeddings import EmbeddingSpaceConfig
from aion.retrieval.reranking.candidate_pool import CandidatePoolConfiguration
from aion.retrieval.storage import SQLiteCorpusStore


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="aion-017g2-") as temporary:
        store = SQLiteCorpusStore(Path(temporary) / "corpus.sqlite")
        collection = store.create_collection("offline G2 capability demo")
        store.ingest(
            collection.collection_id,
            SourceReference(
                provider="fixture",
                provider_source_id="g2-demo-source",
                title="Capability composition fixture",
                canonical_url="https://example.invalid/g2-capability",
            ),
            (
                ContentSection(
                    section_id="body",
                    section_type="article_section",
                    text="A deterministic local source for capability inspection.",
                ),
            ),
        )
        chunking = ChunkingConfig()
        lexical = store.index_configuration(chunking)
        store.materialize_chunks(chunking)
        store.build_index(lexical)
        embedding_space = EmbeddingSpaceConfig(
            model_name="offline-fake-embedding",
            model_digest="f" * 64,
            runtime_identity="aion-017g2-example-v1",
            dimensions=4,
            document_policy_id="document-v1",
            query_policy_id="query-v1",
            maximum_input_tokens=128,
        )
        dense_configuration = DenseIndexConfiguration(
            chunking_configuration_id=lexical.chunking_configuration_id,
            embedding_space_id=embedding_space.identity,
        )
        # A fake provider is injected for compatibility inspection only. The
        # resolver does not call it or construct the missing dense index.
        provider = SimpleNamespace(space=embedding_space)
        dense_manager = DenseIndexManager(store, provider)

        lexical_profile = Phase2RetrievalProfile(
            name="lexical",
            profile_id="g2-demo-lexical",
            corpus_identity="g2-demo-corpus",
            retrieval_request=CorpusRetrievalInputs(
                query="profile query template",
                collection_id=collection.collection_id,
                retrieval_mode="sparse",
                retrieval_configuration_id=lexical.configuration_id,
                query_policy_id="unicode_alnum_or_exact_dedup_v1",
                profile="lexical",
            ),
            preparation=PrepareCorpusRetrievalInputs(
                collection_id=collection.collection_id,
                retrieval_mode="sparse",
                chunking=chunking,
            ),
        )
        fast_profile = Phase2RetrievalProfile(
            name="fast",
            profile_id="g2-demo-fast",
            corpus_identity="g2-demo-corpus",
            retrieval_request=CorpusRetrievalInputs(
                query="profile query template",
                collection_id=collection.collection_id,
                retrieval_mode="dense",
                dense_configuration_id=dense_configuration.configuration_id,
                profile="fast",
            ),
            preparation=PrepareCorpusRetrievalInputs(
                collection_id=collection.collection_id,
                retrieval_mode="dense",
                chunking=chunking,
                embedding_space=embedding_space,
            ),
        )
        quality_profile = Phase2RetrievalProfile(
            name="quality",
            profile_id="g2-demo-quality",
            corpus_identity="g2-demo-corpus",
            retrieval_request=CorpusRetrievalInputs(
                query="profile query template",
                collection_id=collection.collection_id,
                retrieval_mode="dense",
                dense_configuration_id=dense_configuration.configuration_id,
                profile="quality",
                candidate_pool=CandidatePoolConfiguration(
                    mode="dense_only",
                    level="passage",
                    sparse_depth=5,
                    dense_depth=5,
                    candidate_cap=5,
                    union_ordering_policy="component_rank_v1",
                    tie_break_policy=("component_order_then_canonical_identity_v1"),
                    text_representation_strategy="canonical_passage_v1",
                ),
                rerank_candidates=True,
                context_expansion=ContextExpansionConfig(strategy="child_only"),
                context_selection=ContextSelectionConfig(
                    policy="child_preserving",
                    budget=1000,
                    candidate_depth=5,
                    budget_unit="serialized_characters",
                ),
            ),
            preparation=fast_profile.preparation,
            reranker_configuration_identity="configured-qwen-reranker-revision",
        )
        query = OriginalQuery(text="What does the fixture state?")
        requirements = EvidenceRequirementSet(
            original_query=query,
            requirements=(
                RequirementEntry(
                    requirement=EvidenceRequirement(
                        description="The fixture statement", basis="explicit"
                    ),
                    required=True,
                    requiredness_source="explicit_user",
                    provenance="explicitly_supplied",
                ),
            ),
            provenance="explicitly_supplied",
            completeness="declared_complete",
        )
        adaptive_profile = Phase2RetrievalProfile(
            name="adaptive",
            profile_id="g2-demo-adaptive",
            corpus_identity="g2-demo-corpus",
            adaptive_request=AdaptiveCorpusRetrievalInputs(
                request=AdaptiveRetrievalRequest(
                    original_query=query,
                    requirement_set=requirements,
                    collection_id=collection.collection_id,
                    caller_initial_strategy="sparse",
                    capabilities=(
                        CapabilityConfiguration(
                            capability="sparse",
                            status="available",
                            configuration_id=lexical.configuration_id,
                            index_identity=store.get_index_descriptor(
                                lexical.configuration_id
                            ).index_identity,
                            expected_index_identity=store.get_index_descriptor(
                                lexical.configuration_id
                            ).index_identity,
                        ),
                    ),
                    permitted_corrective_capabilities=("sparse",),
                    resource_limits=RetrievalResourceLimits(
                        retrieval_operations=2,
                        corrective_iterations=1,
                        cumulative_candidate_depth=20,
                        context_characters=1000,
                    ),
                )
            ),
        )
        configuration = Phase2ResearchConfiguration(
            configuration_id="g2-demo-config",
            corpus_identity="g2-demo-corpus",
            profiles=(
                lexical_profile,
                fast_profile,
                quality_profile,
                adaptive_profile,
            ),
        )
        runtime_dependencies = Phase2RuntimeDependencies(
            corpus_identity=configuration.corpus_identity,
            corpus_store=store,
            dense_index_manager=dense_manager,
            embedding_provider=provider,
        )
        phase1 = ResearchDependencies(
            model=object(), investigation_factory=lambda **_: None
        )
        _, phase1_runtime = phase1.bind_phase2(ResearchRunConfig())
        projection = Phase2CapabilityResolver(
            configuration, runtime_dependencies
        ).describe()
        print(f"Phase 1 default has Phase 2 selection: {phase1_runtime is not None}")
        print(f"Configuration identity: {projection.configuration_identity}")
        for capability in projection.capabilities:
            print(
                f"{capability.profile}: {capability.status}; "
                f"executable={capability.executable}; "
                f"preparation_available={capability.preparation_available}; "
                f"reranking={capability.neural_reranking}; "
                f"reasons={list(capability.reasons)}"
            )
        print(f"Planner-ready profiles: {list(projection.available_profiles)}")
        store.close()


if __name__ == "__main__":
    main()
