"""Run a temporary hybrid retrieval plan through ProductionResearchRuntime."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

from aion.production_research import ProductionResearchRuntime
from aion.research_plans import (
    CorpusRetrievalInputs,
    ExecutableResearchPlan,
    ExecutableStep,
    OutputReference,
    RetrievalEvidenceInputs,
)
from aion.retrieval.corpus import ChunkingConfig
from aion.retrieval.dense import DenseIndexConfiguration, DenseIndexManager
from aion.retrieval.documents import ContentSection, SourceReference
from aion.retrieval.embeddings import (
    EmbeddingBatchResult,
    EmbeddingObservation,
    EmbeddingSpaceConfig,
)
from aion.retrieval.hybrid import HybridFusionConfiguration
from aion.retrieval.storage import SQLiteCorpusStore


class FakeEmbeddings:
    def __init__(self, space: EmbeddingSpaceConfig):
        self.space = space

    def _result(self, texts: tuple[str, ...], mode: str) -> EmbeddingBatchResult:
        prefix = (
            self.space.query_prefix if mode == "query" else self.space.document_prefix
        )
        encoded = tuple(prefix + text for text in texts)
        vectors = []
        for text in encoded:
            vector = [0.0] * self.space.dimensions
            vector[0 if "muon" in text.casefold() else 1] = 1.0
            vectors.append(tuple(vector))
        return EmbeddingBatchResult(
            embedding_space_id=self.space.identity,
            mode=mode,
            vectors=tuple(vectors),
            encoded_input_sha256=tuple(
                hashlib.sha256(text.encode()).hexdigest() for text in encoded
            ),
            raw_vector_norms=tuple(1.0 for _ in vectors),
            final_vector_norms=tuple(1.0 for _ in vectors),
            observation=EmbeddingObservation(
                mode=mode,
                requested_input_count=len(texts),
                returned_vector_count=len(vectors),
                batch_count=int(bool(texts)),
                input_character_count=sum(map(len, encoded)),
                output_dimensions=self.space.dimensions,
                approximate_raw_vector_bytes=len(vectors) * self.space.dimensions * 4,
                wall_duration_seconds=0.001,
            ),
        )

    def embed_document_batch(self, texts):
        return self._result(tuple(texts), "documents")

    def embed_query_result(self, text):
        return self._result((text,), "query")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="aion-017b-") as temporary:
        store = SQLiteCorpusStore(Path(temporary) / "corpus.sqlite")
        collection = store.create_collection("offline-017b-demo")
        store.ingest(
            collection.collection_id,
            SourceReference(
                provider="openalex",
                provider_source_id="demo-paper-1",
                title="Muon chamber methods",
                canonical_url="https://example.invalid/demo-paper-1",
            ),
            (
                ContentSection(
                    section_id="methods",
                    section_type="article_section",
                    heading="Methods",
                    text="A muon tracer was recorded in the instrument chamber.",
                ),
            ),
        )
        sparse_config = store.index_configuration(ChunkingConfig())
        store.build_index(sparse_config)
        space = EmbeddingSpaceConfig(
            model_name="offline-fake",
            model_digest="c" * 64,
            runtime_identity="aion-017b-example-v1",
            dimensions=4,
            document_policy_id="demo-document-v1",
            document_prefix="document: ",
            query_policy_id="demo-query-v1",
            query_prefix="query: ",
            maximum_input_tokens=128,
        )
        provider = FakeEmbeddings(space)
        dense = DenseIndexManager(store, provider)
        chunking_id = sparse_config.chunking_configuration_id
        dense.materialize_embeddings(space, provider, chunking_id)
        dense_config = DenseIndexConfiguration(
            chunking_configuration_id=chunking_id,
            embedding_space_id=space.identity,
        )
        dense_descriptor = dense.build_index(dense_config)
        candidate_id = store.list_collection_chunks(collection.collection_id)[
            0
        ].chunk_id
        plan = ExecutableResearchPlan(
            plan_id="offline-hybrid-demo",
            objective="Retrieve and explicitly register an exact passage.",
            steps=(
                ExecutableStep(
                    step_id="retrieve",
                    action="retrieve_corpus",
                    description="Run explicitly configured hybrid passage retrieval.",
                    inputs=CorpusRetrievalInputs(
                        query="muon chamber",
                        collection_id=collection.collection_id,
                        limit=4,
                        retrieval_mode="hybrid",
                        profile="hybrid",
                        retrieval_configuration_id=sparse_config.configuration_id,
                        query_policy_id="unicode_alnum_or_exact_dedup_v1",
                        dense_configuration_id=dense_config.configuration_id,
                        dense_expected_index_identity=dense_descriptor.index_identity,
                        hybrid_fusion=HybridFusionConfiguration(
                            level="passage",
                            sparse_depth=2,
                            dense_depth=3,
                            sparse_weight=1.2,
                            dense_weight=0.8,
                        ),
                    ),
                    expected_output_type="corpus_retrieval_candidates",
                ),
                ExecutableStep(
                    step_id="register",
                    action="register_retrieval_evidence",
                    description="Register only the chosen canonical candidate.",
                    inputs=RetrievalEvidenceInputs(
                        candidate_ids=(
                            OutputReference(
                                step_id="retrieve",
                                output_type="corpus_retrieval_candidates",
                                selection="explicit_id",
                                selected_id=candidate_id,
                            ),
                        )
                    ),
                    dependencies=("retrieve",),
                    expected_output_type="registered_evidence_ids",
                ),
            ),
        )
        try:
            with ProductionResearchRuntime(
                run_id="offline-017b-demo",
                corpus_store=store,
                dense_index_manager=dense,
            ) as runtime:
                result = runtime.execute(plan)
            print(f"Execution: {result.execution.status}")
            print(f"Registered evidence: {len(result.evidence_ledger.evidence)}")
            for item in result.evidence_ledger.evidence:
                print(
                    f"{item.passage.source_id} / {item.passage.section_id} "
                    f"[{item.passage.start_offset}:{item.passage.end_offset}] "
                    f"presented_to_model={item.presented_to_model}"
                )
            print(
                "Hybrid action resources: 1 retrieval stream, 2 backend retrievals, "
                "1 query embedding; component allocation 5, fused depth 4."
            )
        finally:
            store.close()


if __name__ == "__main__":
    main()
