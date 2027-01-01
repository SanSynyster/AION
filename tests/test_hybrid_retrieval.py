from __future__ import annotations

import hashlib
import sqlite3

import pytest
from pydantic import ValidationError

from aion.evidence_ledger import EvidenceLedger
from aion.operation_recovery import SQLiteOperationStore, StoredOperationOutcome
from aion.plan_executor import (
    ActionExecutionContext,
    ActionOutcome,
    CorpusRetrievalCandidatesOutput,
    ExpectedActionFailure,
    ResearchPlanExecutor,
    ResolvedReferenceUse,
)
from aion.research_plans import (
    CorpusRetrievalInputs,
    ExecutableResearchPlan,
    ExecutableStep,
    OutputReference,
    ResolvedRetrievalEvidenceInputs,
    RetrievalEvidenceInputs,
    StepExecutionResult,
)
from aion.retrieval.actions import CorpusRetrievalActionHandlers
from aion.retrieval.corpus import ChunkingConfig
from aion.retrieval.dense import DenseIndexConfiguration, DenseIndexManager
from aion.retrieval.documents import ContentSection, SourceReference
from aion.retrieval.embeddings import (
    EmbeddingBatchResult,
    EmbeddingObservation,
    EmbeddingSpaceConfig,
)
from aion.retrieval.hybrid import (
    FusionCandidateInput,
    FusionComponentRanking,
    HybridFusionConfiguration,
    HybridRetrievalFailure,
    HybridRetrievalRequest,
    HybridRetriever,
    _fusion_failure_category,
    fuse_rankings,
)
from aion.retrieval.storage import SQLiteCorpusStore


class FakeProvider:
    def __init__(self, space):
        self.space = space

    @staticmethod
    def vector(text):
        text = text.casefold()
        return (1.0, 0.0) if "alpha" in text else (0.0, 1.0)

    def embed_document_batch(self, texts):
        values = tuple(texts)
        encoded = tuple(self.space.document_prefix + item for item in values)
        vectors = tuple(self.vector(item) for item in encoded)
        return EmbeddingBatchResult(
            embedding_space_id=self.space.identity,
            mode="documents",
            vectors=vectors,
            encoded_input_sha256=tuple(
                hashlib.sha256(x.encode()).hexdigest() for x in encoded
            ),
            raw_vector_norms=tuple(1.0 for _ in vectors),
            final_vector_norms=tuple(1.0 for _ in vectors),
            observation=EmbeddingObservation(
                mode="documents",
                requested_input_count=len(values),
                returned_vector_count=len(values),
                batch_count=int(bool(values)),
                input_character_count=sum(map(len, values)),
                output_dimensions=2,
                approximate_raw_vector_bytes=len(values) * 8,
                wall_duration_seconds=0.001,
            ),
        )

    def embed_query_result(self, text):
        encoded = self.space.query_prefix + text
        return EmbeddingBatchResult(
            embedding_space_id=self.space.identity,
            mode="query",
            vectors=(self.vector(encoded),),
            encoded_input_sha256=(hashlib.sha256(encoded.encode()).hexdigest(),),
            raw_vector_norms=(1.0,),
            final_vector_norms=(1.0,),
            observation=EmbeddingObservation(
                mode="query",
                requested_input_count=1,
                returned_vector_count=1,
                batch_count=1,
                input_character_count=len(text),
                output_dimensions=2,
                approximate_raw_vector_bytes=8,
                wall_duration_seconds=0.001,
                provider_duration_seconds=0.0005,
                model_load_duration_seconds=0.0,
                provider_resource_status="reported",
            ),
        )


def ranking(component, entries, *, depth=10, rep="rep", collection="col:" + "a" * 64):
    return FusionComponentRanking(
        component=component,
        collection_id=collection,
        representation_identity=rep,
        retrieval_configuration_id=f"{component}-config",
        index_identity=f"{component}-index",
        requested_depth=depth,
        candidates=tuple(
            FusionCandidateInput(
                identity=identity,
                canonical_document_id=identity,
                revision_id=f"rev-{identity}",
                rank=index,
                score=score,
                score_direction="lower_is_better"
                if component == "sparse"
                else "higher_is_better",
            )
            for index, (identity, score) in enumerate(entries, 1)
        ),
    )


def test_rrf_standard_weighted_union_and_deterministic_ties():
    sparse = ranking("sparse", [("a", -4.0), ("b", -2.0), ("c", -1.0)])
    dense = ranking("dense", [("c", 0.9), ("d", 0.8), ("a", 0.7)])
    config = HybridFusionConfiguration(
        level="document", sparse_depth=10, dense_depth=10
    )
    result = fuse_rankings(sparse, dense, config, final_depth=4)
    assert [item.identity for item in result] == ["a", "c", "b", "d"]
    assert result[0].fused_score == pytest.approx(1 / 61 + 1 / 63)
    assert result[0].sparse.original_score == -4.0
    assert result[0].dense.original_score == 0.7
    weighted = config.model_copy(update={"sparse_weight": 2.0, "rank_constant": 10.0})
    weighted_result = fuse_rankings(sparse, dense, weighted, final_depth=2)
    assert weighted_result[0].fused_score == pytest.approx(2 / 11 + 1 / 13)
    assert fuse_rankings(sparse, dense, config, final_depth=4) == result


def test_rrf_validates_depth_duplicates_and_component_direction():
    config = HybridFusionConfiguration(level="document", sparse_depth=2, dense_depth=2)
    sparse = ranking("sparse", [("a", -2), ("a", -1)], depth=2)
    dense = ranking("dense", [("b", 0.8)], depth=2)
    with pytest.raises(ValueError, match="duplicate"):
        fuse_rankings(sparse, dense, config, final_depth=1)
    sparse = ranking("sparse", [("a", -1)], depth=3)
    with pytest.raises(ValueError, match="depth differs"):
        fuse_rankings(sparse, dense, config, final_depth=1)
    with pytest.raises(ValidationError):
        HybridFusionConfiguration(level="document", rank_constant=float("nan"))
    with pytest.raises(ValidationError):
        HybridFusionConfiguration(level="document", sparse_weight=0.0)


def test_rrf_empty_component_disjoint_union_and_exact_tie_order():
    sparse = ranking("sparse", [("z", -1.0), ("a", -1.0)], depth=2)
    dense = ranking("dense", [("y", 0.8), ("b", 0.8)], depth=2)
    config = HybridFusionConfiguration(level="document", sparse_depth=2, dense_depth=2)
    result = fuse_rankings(sparse, dense, config, final_depth=4)
    assert [item.identity for item in result] == ["y", "z", "a", "b"]
    empty = ranking("sparse", [], depth=2)
    dense_only = fuse_rankings(empty, dense, config, final_depth=1)
    assert dense_only[0].identity == "y"
    assert dense_only[0].sparse is None


def test_document_fusion_keeps_distinct_component_passages():
    # The pure shape uses component hit references; production fixture below exercises actual chunks.
    sparse = ranking("sparse", [("doc", -2.0)], depth=1)
    dense = ranking("dense", [("doc", 0.8)], depth=1)
    config = HybridFusionConfiguration(level="document", sparse_depth=1, dense_depth=1)
    fused = fuse_rankings(sparse, dense, config, final_depth=1)
    assert fused[0].sparse and fused[0].dense
    assert fused[0].sparse.winning_passage is None
    assert fused[0].dense.winning_passage is None


def test_hybrid_retriever_uses_shared_snapshot_and_returns_component_provenance(
    tmp_path,
):
    store = SQLiteCorpusStore(tmp_path / "hybrid.sqlite")
    collection = store.create_collection("hybrid")
    chunking = ChunkingConfig(max_characters=64)
    for key, text in (
        ("alpha-doc", "alpha pathway evidence"),
        ("beta-doc", "beta evidence pathway paper"),
        ("other", "unrelated gamma"),
    ):
        store.ingest(
            collection.collection_id,
            SourceReference(
                provider="fixture",
                provider_source_id=key,
                title=key,
                canonical_url=f"https://example.invalid/{key}",
            ),
            (
                ContentSection(
                    section_id="abstract", section_type="abstract", text=text
                ),
            ),
            chunking,
        )
    lexical = store.index_configuration(chunking)
    lexical_descriptor = store.build_index(lexical)
    space = EmbeddingSpaceConfig(
        model_name="fake-hybrid",
        model_digest="a" * 64,
        runtime_identity="fixture/1",
        dimensions=2,
        document_policy_id="doc-v1",
        document_prefix="doc: ",
        query_policy_id="query-v1",
        query_prefix="query: ",
        maximum_input_tokens=100,
    )
    provider = FakeProvider(space)
    dense = DenseIndexManager(store, provider)
    dense.materialize_embeddings(space, provider, lexical.chunking_configuration_id)
    dense_config = DenseIndexConfiguration(
        chunking_configuration_id=lexical.chunking_configuration_id,
        embedding_space_id=space.identity,
    )
    dense_descriptor = dense.build_index(dense_config)
    request = HybridRetrievalRequest(
        query="alpha evidence",
        collection_id=collection.collection_id,
        sparse_configuration_id=lexical.configuration_id,
        sparse_expected_index_identity=lexical_descriptor.index_identity,
        dense_configuration_id=dense_config.configuration_id,
        dense_expected_index_identity=dense_descriptor.index_identity,
        fusion=HybridFusionConfiguration(
            level="document", sparse_depth=2, dense_depth=2
        ),
        fused_depth=2,
    )
    result = HybridRetriever(store, dense).retrieve(request)
    assert result.sparse_returned_count == 2
    assert result.dense_returned_count == 2
    assert result.candidate_union_count >= 2
    assert result.fused_returned_count == 2
    assert result.canonical_state_identity.startswith("hrc:")
    assert result.ranked[0].sparse and result.ranked[0].dense
    assert result.timings.dense_snapshot_reused is False
    second = HybridRetriever(store, dense).retrieve(request)
    assert second.timings.dense_snapshot_reused is True
    assert [x.identity for x in result.ranked] == [x.identity for x in second.ranked]
    assert store.audit_index(lexical.configuration_id).passed
    assert dense.audit_index(dense_config.configuration_id).passed

    operation_store = SQLiteOperationStore(tmp_path / "hybrid-operations.sqlite")
    planned = request.model_dump(mode="json")
    references = [
        {
            "producer_step_id": "hybrid",
            "output_type": "corpus_retrieval_candidates",
            "selected_output_id": result.ranked[0].identity,
            "collection_id": collection.collection_id,
            "hybrid_retrieval_configuration_identity": result.hybrid_retrieval_configuration_identity,
            "fusion_configuration_identity": result.fusion_configuration_identity,
            "sparse_index_identity": result.sparse_index_identity,
            "dense_index_identity": result.dense_index_identity,
            "canonical_state_identity": result.canonical_state_identity,
        }
    ]
    attempt_id = operation_store.create_attempt(
        session_id="hybrid-session",
        plan_id="hybrid-plan",
        step_id="hybrid-step",
        operation_type="retrieve_corpus",
        planned_inputs=planned,
        resolved_inputs=planned,
        dependency_references=references,
    )[1]
    operation_store.mark_dispatched(attempt_id)
    action_outcome = ActionOutcome(
        output=CorpusRetrievalCandidatesOutput(
            output_type="corpus_retrieval_candidates", result=result
        )
    )
    execution_record = StepExecutionResult(
        step_id="hybrid-step",
        action="retrieve_corpus",
        status="completed",
        output_type="corpus_retrieval_candidates",
        output_references=(result.ranked[0].identity,),
        output_count=result.fused_returned_count,
    )
    stored = StoredOperationOutcome(
        action_outcome=action_outcome,
        execution_record=execution_record,
        pre_workspace={},
        pre_ledger={},
        post_workspace={},
        post_ledger={},
    )
    operation_store.record_outcome(attempt_id, "completed", stored)
    decision_args = {
        "session_id": "hybrid-session",
        "plan_id": "hybrid-plan",
        "step_id": "hybrid-step",
        "operation_type": "retrieve_corpus",
        "planned_inputs": planned,
        "resolved_inputs": planned,
        "dependency_references": references,
    }
    recovered = operation_store.recovery_decision(**decision_args)
    assert recovered["decision"] == "reuse_completed_result"
    restored = recovered["record"]["outcome"].action_outcome.output.result
    assert restored == result
    changed_fusion = dict(planned)
    changed_fusion["fusion"] = {
        **planned["fusion"],
        "rank_constant": 30,
    }
    assert (
        operation_store.recovery_decision(
            **{**decision_args, "planned_inputs": changed_fusion}
        )["decision"]
        == "blocked_representation_mismatch"
    )
    for field, value in (
        ("sparse_index_identity", "changed-sparse"),
        ("dense_index_identity", "changed-dense"),
        ("hybrid_retrieval_configuration_identity", "changed-hybrid"),
        ("canonical_state_identity", "changed-canonical-state"),
    ):
        changed_refs = [dict(references[0], **{field: value})]
        assert (
            operation_store.recovery_decision(
                **{**decision_args, "dependency_references": changed_refs}
            )["decision"]
            == "blocked_representation_mismatch"
        )
    operation_store.close()
    store.close()


def test_wal_membership_commit_between_components_is_invisible_until_next_retrieval(
    tmp_path, monkeypatch
):
    database = tmp_path / "hybrid-wal-snapshot.sqlite"
    store = SQLiteCorpusStore(database)
    store.connection.execute("PRAGMA journal_mode=WAL")
    target = store.create_collection("target")
    source = store.create_collection("source")
    chunking = ChunkingConfig(max_characters=64)
    ingested = {}
    for collection_id, provider_id, text in (
        (target.collection_id, "alpha-a", "alpha evidence one"),
        (target.collection_id, "beta", "beta evidence two"),
        (source.collection_id, "alpha-late", "alpha evidence added later"),
    ):
        revision = store.ingest(
            collection_id,
            SourceReference(
                provider="fixture",
                provider_source_id=provider_id,
                title=provider_id,
                canonical_url=f"https://example.invalid/{provider_id}",
            ),
            (
                ContentSection(
                    section_id="abstract", section_type="abstract", text=text
                ),
            ),
            chunking,
        )
        ingested[provider_id] = revision
    lexical = store.index_configuration(chunking)
    lexical_descriptor = store.build_index(lexical)
    space = EmbeddingSpaceConfig(
        model_name="fake-hybrid-wal",
        model_digest="d" * 64,
        runtime_identity="fixture/1",
        dimensions=2,
        document_policy_id="doc-v1",
        document_prefix="doc: ",
        query_policy_id="query-v1",
        query_prefix="query: ",
        maximum_input_tokens=100,
    )
    provider = FakeProvider(space)
    dense = DenseIndexManager(store, provider)
    dense.materialize_embeddings(space, provider, lexical.chunking_configuration_id)
    dense_config = DenseIndexConfiguration(
        chunking_configuration_id=lexical.chunking_configuration_id,
        embedding_space_id=space.identity,
    )
    dense_descriptor = dense.build_index(dense_config)
    writer = SQLiteCorpusStore(database)
    original_retrieve = store.retrieve_in_transaction
    committed = []

    def retrieve_then_commit(request):
        result = original_retrieve(request)
        if not committed:
            writer.add_revision_to_collection_if_absent(
                target.collection_id,
                ingested["alpha-late"].document_id,
                ingested["alpha-late"].revision_id,
            )
            committed.append(True)
        return result

    monkeypatch.setattr(store, "retrieve_in_transaction", retrieve_then_commit)
    request = HybridRetrievalRequest(
        query="alpha",
        collection_id=target.collection_id,
        sparse_configuration_id=lexical.configuration_id,
        sparse_expected_index_identity=lexical_descriptor.index_identity,
        dense_configuration_id=dense_config.configuration_id,
        dense_expected_index_identity=dense_descriptor.index_identity,
        fusion=HybridFusionConfiguration(
            level="document", sparse_depth=10, dense_depth=10
        ),
        fused_depth=10,
    )
    first = HybridRetriever(store, dense).retrieve(request)
    assert committed
    assert first.sparse_matching_document_count == 1
    assert first.dense_eligible_candidate_count == 2
    assert first.canonical_state_identity

    monkeypatch.setattr(store, "retrieve_in_transaction", original_retrieve)
    second = HybridRetriever(store, dense).retrieve(request)
    assert second.sparse_matching_document_count == 2
    assert second.dense_eligible_candidate_count == 3
    writer.close()
    store.close()


def test_hybrid_rejects_unavailable_dense_provider_and_preserves_strict_failure(
    tmp_path,
):
    store = SQLiteCorpusStore(tmp_path / "failure.sqlite")
    collection = store.create_collection("failure")
    store.ingest(
        collection.collection_id,
        SourceReference(
            provider="fixture",
            provider_source_id="a",
            title="a",
            canonical_url="https://example.invalid/a",
        ),
        (
            ContentSection(
                section_id="body", section_type="document_text", text="alpha"
            ),
        ),
    )
    lexical = store.index_configuration(ChunkingConfig())
    store.build_index(lexical)
    space = EmbeddingSpaceConfig(
        model_name="fake",
        model_digest="b" * 64,
        runtime_identity="fixture/1",
        dimensions=2,
        document_policy_id="doc-v1",
        document_prefix="d:",
        query_policy_id="query-v1",
        query_prefix="q:",
        maximum_input_tokens=100,
    )
    provider = FakeProvider(space)
    dense = DenseIndexManager(store, provider)
    dense.materialize_embeddings(space, provider, lexical.chunking_configuration_id)
    dc = DenseIndexConfiguration(
        chunking_configuration_id=lexical.chunking_configuration_id,
        embedding_space_id=space.identity,
    )
    descriptor = dense.build_index(dc)
    request = HybridRetrievalRequest(
        query="alpha",
        collection_id=collection.collection_id,
        sparse_configuration_id=lexical.configuration_id,
        dense_configuration_id=dc.configuration_id,
        dense_expected_index_identity="idx:" + "0" * 64,
        fusion=HybridFusionConfiguration(
            level="passage", sparse_depth=1, dense_depth=1
        ),
    )
    with pytest.raises(HybridRetrievalFailure):
        HybridRetriever(store, dense).retrieve(request)
    assert descriptor.index_identity != request.dense_expected_index_identity
    store.close()


def test_hybrid_preparation_distinguishes_sqlite_errors_from_provider_errors(
    tmp_path, monkeypatch
):
    store = SQLiteCorpusStore(tmp_path / "failure-classification.sqlite")
    collection = store.create_collection("failure-classification")
    chunking = ChunkingConfig(max_characters=64)
    store.ingest(
        collection.collection_id,
        SourceReference(
            provider="fixture",
            provider_source_id="alpha",
            title="alpha",
            canonical_url="https://example.invalid/alpha",
        ),
        (ContentSection(section_id="abstract", section_type="abstract", text="alpha"),),
        chunking,
    )
    lexical = store.index_configuration(chunking)
    store.build_index(lexical)
    space = EmbeddingSpaceConfig(
        model_name="fake-error-classification",
        model_digest="e" * 64,
        runtime_identity="fixture/1",
        dimensions=2,
        document_policy_id="doc-v1",
        document_prefix="doc: ",
        query_policy_id="query-v1",
        query_prefix="query: ",
        maximum_input_tokens=100,
    )
    provider = FakeProvider(space)
    dense = DenseIndexManager(store, provider)
    dense.materialize_embeddings(space, provider, lexical.chunking_configuration_id)
    dense_config = DenseIndexConfiguration(
        chunking_configuration_id=lexical.chunking_configuration_id,
        embedding_space_id=space.identity,
    )
    descriptor = dense.build_index(dense_config)
    request = HybridRetrievalRequest(
        query="alpha",
        collection_id=collection.collection_id,
        sparse_configuration_id=lexical.configuration_id,
        dense_configuration_id=dense_config.configuration_id,
        dense_expected_index_identity=descriptor.index_identity,
        fusion=HybridFusionConfiguration(
            level="document", sparse_depth=1, dense_depth=1
        ),
    )
    original_get_descriptor = dense.get_descriptor

    def sqlite_failure(*_args, **_kwargs):
        raise sqlite3.OperationalError("/private/path/provider.sqlite is locked")

    monkeypatch.setattr(dense, "get_descriptor", sqlite_failure)
    with pytest.raises(HybridRetrievalFailure) as sqlite_error:
        HybridRetriever(store, dense).retrieve(request)
    assert sqlite_error.value.category == "unexpected_execution_failure"
    assert "provider_failure" not in sqlite_error.value.category
    assert "/private/path" not in str(sqlite_error.value)

    monkeypatch.setattr(dense, "get_descriptor", original_get_descriptor)

    class BrokenQueryProvider(FakeProvider):
        def embed_query_result(self, text):
            raise RuntimeError("provider returned private URL https://secret.invalid")

    monkeypatch.setattr(
        dense, "_provider_for_space", lambda _space: BrokenQueryProvider(space)
    )
    with pytest.raises(HybridRetrievalFailure) as provider_error:
        HybridRetriever(store, dense).retrieve(request)
    assert provider_error.value.category == "embedding_provider_failure"
    assert "secret.invalid" not in str(provider_error.value)
    assert provider_error.value.__cause__ is not None
    store.close()


def test_hybrid_failure_category_distinguishes_representation_and_provenance():
    with pytest.raises(ValueError) as representation_error:
        fuse_rankings(
            ranking("sparse", [("chunk-a", -1.0)], rep="fixed-512"),
            ranking("dense", [("chunk-b", 0.8)], rep="semantic-512"),
            HybridFusionConfiguration(
                level="passage",
                sparse_depth=10,
                dense_depth=10,
            ),
            final_depth=10,
        )
    assert (
        _fusion_failure_category(representation_error.value)
        == "incompatible_passage_representation"
    )

    sparse = FusionComponentRanking(
        component="sparse",
        collection_id="col:" + "a" * 64,
        representation_identity="same-representation",
        retrieval_configuration_id="sparse-config",
        index_identity="sparse-index",
        requested_depth=10,
        candidates=(
            FusionCandidateInput(
                identity="doc:one",
                canonical_document_id="doc:one",
                revision_id="rev:old",
                rank=1,
                score=-1.0,
                score_direction="lower_is_better",
            ),
        ),
    )
    dense = FusionComponentRanking(
        component="dense",
        collection_id="col:" + "a" * 64,
        representation_identity="same-representation",
        retrieval_configuration_id="dense-config",
        index_identity="dense-index",
        requested_depth=10,
        candidates=(
            FusionCandidateInput(
                identity="doc:one",
                canonical_document_id="doc:one",
                revision_id="rev:new",
                rank=1,
                score=0.8,
                score_direction="higher_is_better",
            ),
        ),
    )
    with pytest.raises(ValueError) as provenance_error:
        fuse_rankings(
            sparse,
            dense,
            HybridFusionConfiguration(
                level="document",
                sparse_depth=10,
                dense_depth=10,
            ),
            final_depth=10,
        )
    assert (
        _fusion_failure_category(provenance_error.value)
        == "incompatible_canonical_provenance"
    )
    assert (
        _fusion_failure_category(ValueError("component ranks are invalid"))
        == "invalid_component_ranking"
    )


def test_hybrid_corpus_action_explicitly_registers_selected_canonical_passage(tmp_path):
    store = SQLiteCorpusStore(tmp_path / "hybrid-action.sqlite")
    collection = store.create_collection("hybrid-action")
    chunking = ChunkingConfig(max_characters=64)
    store.ingest(
        collection.collection_id,
        SourceReference(
            provider="fixture",
            provider_source_id="alpha",
            title="alpha",
            canonical_url="https://example.invalid/alpha",
        ),
        (
            ContentSection(
                section_id="abstract",
                section_type="abstract",
                text="alpha evidence passage",
            ),
        ),
        chunking,
    )
    lexical = store.index_configuration(chunking)
    lexical_descriptor = store.build_index(lexical)
    space = EmbeddingSpaceConfig(
        model_name="fake-hybrid-action",
        model_digest="c" * 64,
        runtime_identity="fixture/1",
        dimensions=2,
        document_policy_id="doc-v1",
        document_prefix="doc: ",
        query_policy_id="query-v1",
        query_prefix="query: ",
        maximum_input_tokens=100,
    )
    provider = FakeProvider(space)
    dense = DenseIndexManager(store, provider)
    dense.materialize_embeddings(space, provider, lexical.chunking_configuration_id)
    dense_config = DenseIndexConfiguration(
        chunking_configuration_id=lexical.chunking_configuration_id,
        embedding_space_id=space.identity,
    )
    dense_descriptor = dense.build_index(dense_config)
    hybrid = HybridRetriever(store, dense)
    fusion = HybridFusionConfiguration(level="passage", sparse_depth=2, dense_depth=2)
    probe = hybrid.retrieve(
        HybridRetrievalRequest(
            query="alpha evidence",
            collection_id=collection.collection_id,
            sparse_configuration_id=lexical.configuration_id,
            sparse_expected_index_identity=lexical_descriptor.index_identity,
            dense_configuration_id=dense_config.configuration_id,
            dense_expected_index_identity=dense_descriptor.index_identity,
            fusion=fusion,
            fused_depth=2,
        )
    )
    selected_chunk_id = probe.ranked[0].identity
    ledger = EvidenceLedger("hybrid-retrieval-test")
    handlers = CorpusRetrievalActionHandlers(
        retriever=store,
        resolver=store,
        ledger=ledger,
        hybrid_retriever=hybrid,
    )
    plan = ExecutableResearchPlan(
        plan_id="hybrid-evidence",
        objective="Select an exact hybrid ranked passage.",
        steps=(
            ExecutableStep(
                step_id="hybrid-search",
                action="retrieve_corpus",
                description="Run strict hybrid retrieval.",
                inputs=CorpusRetrievalInputs(
                    query="alpha evidence",
                    collection_id=collection.collection_id,
                    limit=2,
                    retrieval_configuration_id=lexical.configuration_id,
                    expected_index_identity=lexical_descriptor.index_identity,
                    query_policy_id="unicode_alnum_or_exact_dedup_v1",
                    retrieval_mode="hybrid",
                    dense_configuration_id=dense_config.configuration_id,
                    dense_expected_index_identity=dense_descriptor.index_identity,
                    hybrid_fusion=fusion,
                ),
                expected_output_type="corpus_retrieval_candidates",
            ),
            ExecutableStep(
                step_id="register",
                action="register_retrieval_evidence",
                description="Register the explicitly selected fused passage.",
                inputs=RetrievalEvidenceInputs(
                    candidate_ids=(
                        OutputReference(
                            step_id="hybrid-search",
                            output_type="corpus_retrieval_candidates",
                            selection="explicit_id",
                            selected_id=selected_chunk_id,
                        ),
                    )
                ),
                dependencies=("hybrid-search",),
                expected_output_type="registered_evidence_ids",
            ),
        ),
    )
    completed = ResearchPlanExecutor(handlers.handlers).invoke(
        plan, run_id="hybrid-evidence-run"
    )
    assert completed.status == "completed"
    assert selected_chunk_id in completed.step_results[0].output_references
    assert completed.step_results[1].output_type == "registered_evidence_ids"
    resolved = next(
        use
        for use in completed.resolved_reference_uses
        if use.selected_output_id == selected_chunk_id
    )
    assert resolved.hybrid_retrieval_configuration_identity
    assert resolved.fusion_configuration_identity
    assert resolved.hybrid_fused_rank is not None
    assert resolved.hybrid_selected_component in {"sparse", "dense", "both"}
    result = probe
    selected = next(
        hit
        for candidate in result.ranked
        for component in (candidate.sparse, candidate.dense)
        if component is not None
        for hit in (component.winning_passage,)
        if hit is not None and hit.chunk.chunk_id == selected_chunk_id
    )
    registration = handlers.register_selected(
        None,
        ResolvedRetrievalEvidenceInputs(candidate_ids=(selected_chunk_id,)),
        ActionExecutionContext(
            run_id="hybrid-evidence-run-2",
            plan_id="hybrid-evidence",
            resolved_references=(
                ResolvedReferenceUse(
                    producer_step_id="hybrid-search",
                    output_type="corpus_retrieval_candidates",
                    requested_selection="explicit_id",
                    selected_output_id=selected_chunk_id,
                    resolved_input_value=selected_chunk_id,
                    collection_id=collection.collection_id,
                    retrieval_configuration_id=result.hybrid_retrieval_configuration_identity,
                    hybrid_retrieval_configuration_identity=result.hybrid_retrieval_configuration_identity,
                    fusion_configuration_identity=result.fusion_configuration_identity,
                    sparse_index_identity=result.sparse_index_identity,
                    dense_index_identity=result.dense_index_identity,
                    metadata_snapshot_id=selected.chunk.metadata_snapshot_id,
                ),
            ),
        ),
    ).output
    assert registration.acquisitions[0].hybrid_retrieval_configuration_identity
    assert registration.acquisitions[0].fusion_configuration_identity
    assert len(ledger.list_evidence()) == 1
    stored_passage = ledger.get_evidence(
        registration.acquisitions[0].evidence_id
    ).passage
    assert (
        stored_passage.section_id,
        stored_passage.start_offset,
        stored_passage.end_offset,
    ) == (
        selected.chunk.section_id,
        selected.chunk.start_offset,
        selected.chunk.end_offset,
    )
    restored = type(completed).model_validate_json(completed.model_dump_json())
    assert restored == completed
    store.close()


def test_multi_passage_registration_keeps_each_hybrid_reference_with_its_acquisition(
    tmp_path,
):
    store = SQLiteCorpusStore(tmp_path / "hybrid-multi-evidence.sqlite")
    collection = store.create_collection("hybrid-multi-evidence")
    chunking = ChunkingConfig(max_characters=128)
    chunk_ids = []
    for provider_id, text in (
        ("alpha", "alpha evidence passage"),
        ("beta", "beta evidence passage"),
    ):
        store.ingest(
            collection.collection_id,
            SourceReference(
                provider="fixture",
                provider_source_id=provider_id,
                title=provider_id,
                canonical_url=f"https://example.invalid/{provider_id}",
            ),
            (
                ContentSection(
                    section_id="abstract", section_type="abstract", text=text
                ),
            ),
            chunking,
        )
    chunk_ids = [
        chunk.chunk_id
        for chunk in store.list_collection_chunks(collection.collection_id)
    ]
    chunks = {chunk_id: store.get_chunk(chunk_id) for chunk_id in chunk_ids}
    ledger = EvidenceLedger("hybrid-multi-evidence")
    handlers = CorpusRetrievalActionHandlers(
        retriever=store, resolver=store, ledger=ledger
    )

    def reference(chunk_id, rank):
        return ResolvedReferenceUse(
            producer_step_id="hybrid",
            output_type="corpus_retrieval_candidates",
            requested_selection="explicit_id",
            selected_output_id=chunk_id,
            resolved_input_value=chunk_id,
            collection_id=collection.collection_id,
            retrieval_configuration_id="hrc:hybrid-config",
            hybrid_retrieval_configuration_identity="hrc:hybrid-config",
            fusion_configuration_identity="hfc:fusion-config",
            sparse_index_identity="sparse:index",
            dense_index_identity="dense:index",
            metadata_snapshot_id=chunks[chunk_id].metadata_snapshot_id,
            hybrid_fused_candidate_identity=f"document-candidate-{rank}",
            hybrid_fused_rank=rank,
            hybrid_fused_score=0.08 / rank,
            hybrid_selected_component="sparse" if rank == 1 else "dense",
            hybrid_sparse_rank=rank + 2,
            hybrid_sparse_score=-0.1 * rank,
            hybrid_sparse_contribution=1 / (60 + rank + 2),
            hybrid_dense_rank=rank,
            hybrid_dense_score=0.9 - rank / 10,
            hybrid_dense_contribution=4 / (60 + rank),
        )

    ordered = tuple(
        reference(chunk_id, rank) for rank, chunk_id in enumerate(chunk_ids, 1)
    )

    def register(ids, refs, run_id):
        return handlers.register_selected(
            None,
            ResolvedRetrievalEvidenceInputs(candidate_ids=tuple(ids)),
            ActionExecutionContext(
                run_id=run_id,
                plan_id="hybrid-multi-evidence",
                resolved_references=tuple(refs),
            ),
        ).output

    first = register(chunk_ids, ordered, "forward")
    assert len(first.acquisitions) == 2
    by_candidate = {item.candidate_id: item for item in first.acquisitions}
    for candidate_id, ref in zip(chunk_ids, ordered, strict=True):
        acquisition = by_candidate[candidate_id]
        assert acquisition.evidence_id
        assert (
            acquisition.hybrid_fused_candidate_identity
            == ref.hybrid_fused_candidate_identity
        )
        assert acquisition.hybrid_fused_rank == ref.hybrid_fused_rank
        assert (
            acquisition.hybrid_retrieval_configuration_identity
            == ref.hybrid_retrieval_configuration_identity
        )
        assert (
            acquisition.fusion_configuration_identity
            == ref.fusion_configuration_identity
        )
        assert acquisition.sparse_index_identity == ref.sparse_index_identity
        assert acquisition.dense_index_identity == ref.dense_index_identity
        assert acquisition.hybrid_sparse_rank == ref.hybrid_sparse_rank
        assert acquisition.hybrid_sparse_score == ref.hybrid_sparse_score
        assert acquisition.hybrid_sparse_contribution == ref.hybrid_sparse_contribution
        assert acquisition.hybrid_dense_rank == ref.hybrid_dense_rank
        assert acquisition.hybrid_dense_score == ref.hybrid_dense_score
        assert acquisition.hybrid_dense_contribution == ref.hybrid_dense_contribution
        assert (
            acquisition.document_id,
            acquisition.revision_id,
            acquisition.section_id,
        ) == (
            chunks[candidate_id].document_id,
            chunks[candidate_id].revision_id,
            chunks[candidate_id].section_id,
        )

    operation_store = SQLiteOperationStore(tmp_path / "registered-hybrid.sqlite")
    evidence_inputs = ResolvedRetrievalEvidenceInputs(candidate_ids=tuple(chunk_ids))
    dependency_refs = [ref.model_dump(mode="json") for ref in ordered]
    attempt_id = operation_store.create_attempt(
        session_id="evidence-session",
        plan_id="evidence-plan",
        step_id="register",
        operation_type="register_retrieval_evidence",
        planned_inputs=evidence_inputs.model_dump(mode="json"),
        resolved_inputs=evidence_inputs.model_dump(mode="json"),
        dependency_references=dependency_refs,
    )[1]
    operation_store.mark_dispatched(attempt_id)
    output = ActionOutcome(output=first)
    operation_store.record_outcome(
        attempt_id,
        "completed",
        StoredOperationOutcome(
            action_outcome=output,
            execution_record=StepExecutionResult(
                step_id="register",
                action="register_retrieval_evidence",
                status="completed",
                output_type="registered_evidence_ids",
                output_references=first.evidence_ids,
                output_count=len(first.evidence_ids),
            ),
            pre_workspace={},
            pre_ledger={},
            post_workspace={},
            post_ledger={},
        ),
    )
    recovery_args = {
        "session_id": "evidence-session",
        "plan_id": "evidence-plan",
        "step_id": "register",
        "operation_type": "register_retrieval_evidence",
        "planned_inputs": evidence_inputs.model_dump(mode="json"),
        "resolved_inputs": evidence_inputs.model_dump(mode="json"),
        "dependency_references": dependency_refs,
    }
    evidence_recovered = operation_store.recovery_decision(**recovery_args)
    assert evidence_recovered["decision"] == "reuse_completed_result"
    recovered_acquisitions = evidence_recovered["record"][
        "outcome"
    ].action_outcome.output.acquisitions
    assert {x.candidate_id: x.hybrid_fused_rank for x in recovered_acquisitions} == {
        x.candidate_id: x.hybrid_fused_rank for x in first.acquisitions
    }
    for changed_ref in (
        dict(dependency_refs[0], fusion_configuration_identity="changed-fusion"),
        dict(dependency_refs[0], sparse_index_identity="changed-sparse"),
        dict(dependency_refs[0], dense_index_identity="changed-dense"),
        dict(dependency_refs[0], metadata_snapshot_id="changed-metadata"),
    ):
        changed_refs = [changed_ref, dependency_refs[1]]
        assert (
            operation_store.recovery_decision(
                **{**recovery_args, "dependency_references": changed_refs}
            )["decision"]
            == "blocked_representation_mismatch"
        )
    operation_store.close()

    reverse_ledger = EvidenceLedger("hybrid-multi-evidence-reversed")
    reverse_handlers = CorpusRetrievalActionHandlers(
        retriever=store, resolver=store, ledger=reverse_ledger
    )
    reversed_result = reverse_handlers.register_selected(
        None,
        ResolvedRetrievalEvidenceInputs(candidate_ids=tuple(reversed(chunk_ids))),
        ActionExecutionContext(
            run_id="reverse",
            plan_id="hybrid-multi-evidence",
            resolved_references=tuple(reversed(ordered)),
        ),
    ).output
    reverse_by_candidate = {
        item.candidate_id: item for item in reversed_result.acquisitions
    }
    assert {
        key: value.hybrid_fused_rank for key, value in reverse_by_candidate.items()
    } == {key: value.hybrid_fused_rank for key, value in by_candidate.items()}

    failed_ledger = EvidenceLedger("hybrid-multi-evidence-invalid")
    failed_handlers = CorpusRetrievalActionHandlers(
        retriever=store, resolver=store, ledger=failed_ledger
    )
    bad_refs = (ordered[0], ordered[1].model_copy(update={"selected_output_id": "bad"}))
    with pytest.raises(
        ExpectedActionFailure, match="explicit returned retrieval candidate"
    ):
        failed_handlers.register_selected(
            None,
            ResolvedRetrievalEvidenceInputs(candidate_ids=tuple(chunk_ids)),
            ActionExecutionContext(
                run_id="invalid",
                plan_id="hybrid-multi-evidence",
                resolved_references=bad_refs,
            ),
        )
    assert failed_ledger.list_evidence() == ()
    store.close()
