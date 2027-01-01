from __future__ import annotations

import hashlib

import pytest
from pydantic import ValidationError

from aion.adaptive_execution import (
    ActionExecutionResult,
    AdaptiveRetrievalExecutor,
    CanonicalEvidenceAuthenticator,
    ExistingDecompositionActionAdapter,
    ExistingRerankingActionAdapter,
    apply_execution_result,
    execute_and_apply,
)
from aion.adaptive_retrieval import (
    ActionProposal,
    AdaptivePolicyConfiguration,
    AdaptiveRetrievalRequest,
    CapabilityConfiguration,
    ResourceAllocation,
    ResourceMeasurements,
    RetrievalGap,
    RetrievalResourceLimits,
    decide_next_action,
    make_initial_state,
)
from aion.evidence_coverage import (
    AssessmentScope,
    DeterministicStructuralAssessor,
    EvidenceRequirementSet,
    RequirementEntry,
)
from aion.query_understanding import (
    EvidenceRequirement,
    GeneratedQueryVariant,
    GenerationProvenance,
    OriginalQuery,
    TransformationStrategy,
)
from aion.retrieval.context_expansion import SQLiteCanonicalContextResolver
from aion.retrieval.context_selection import ContextSelectionConfig
from aion.retrieval.corpus import ChunkingConfig
from aion.retrieval.decomposition import (
    DecompositionPlan,
    Dependency,
    EvidenceRequirementReference,
    IntermediateBindingSpec,
    IntermediateResolution,
    Subquestion,
    SubquestionIdentity,
)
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
    HybridRetriever,
)
from aion.retrieval.multi_query import (
    EqualTotalCandidateBudget,
    MultiQueryRetrievalRequest,
    MultiQueryRetriever,
)
from aion.retrieval.reranking.candidate_pool import (
    CandidatePoolConfiguration,
    build_candidate_pool,
    sqlite_canonical_text_resolver,
)
from aion.retrieval.reranking.contracts import (
    PairScore,
    RerankerConfiguration,
    RerankerModelIdentity,
    RerankingResult,
    RuntimeObservations,
    TruncationObservation,
)
from aion.retrieval.storage import INDEX_ID, SQLiteCorpusStore

STATE_ID = "adaptive-execution-fixture-state-v1"


class FakeEmbeddingProvider:
    def __init__(self):
        self.space = EmbeddingSpaceConfig(
            model_name="fixture-vector-model",
            model_digest="a" * 64,
            runtime_identity="fixture-runtime-v1",
            dimensions=2,
            document_policy_id="fixture-document-v1",
            document_prefix="doc: ",
            query_policy_id="fixture-query-v1",
            query_prefix="query: ",
            maximum_input_tokens=1024,
        )

    @staticmethod
    def _vector(_text):
        return (1.0, 0.0)

    def embed_document_batch(self, texts):
        values = tuple(texts)
        encoded = tuple(self.space.document_prefix + value for value in values)
        return EmbeddingBatchResult(
            embedding_space_id=self.space.identity,
            mode="documents",
            vectors=tuple(self._vector(value) for value in encoded),
            encoded_input_sha256=tuple(
                hashlib.sha256(value.encode()).hexdigest() for value in encoded
            ),
            raw_vector_norms=tuple(1.0 for _ in encoded),
            final_vector_norms=tuple(1.0 for _ in encoded),
            observation=EmbeddingObservation(
                mode="documents",
                requested_input_count=len(values),
                returned_vector_count=len(values),
                batch_count=int(bool(values)),
                input_character_count=sum(map(len, values)),
                output_dimensions=2,
                approximate_raw_vector_bytes=len(values) * 8,
                wall_duration_seconds=0.001,
                provider_duration_seconds=0.001,
                provider_resource_status="reported",
            ),
        )

    def embed_query_result(self, text):
        encoded = self.space.query_prefix + text
        return EmbeddingBatchResult(
            embedding_space_id=self.space.identity,
            mode="query",
            vectors=(self._vector(encoded),),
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
                provider_duration_seconds=0.001,
                provider_resource_status="reported",
            ),
        )


def runtime(tmp_path, *, indexed=True, assessor=None):
    store = SQLiteCorpusStore(tmp_path / "adaptive.sqlite")
    collection = store.create_collection("adaptive execution fixture")
    store.ingest(
        collection.collection_id,
        SourceReference(
            provider="fixture",
            provider_source_id="paper-1",
            title="Study alpha",
            canonical_url="https://example.invalid/paper-1",
        ),
        (
            ContentSection(
                section_id="results",
                section_type="document_text",
                text="alpha treatment improved the measured outcome",
            ),
        ),
    )
    store.ingest(
        collection.collection_id,
        SourceReference(
            provider="fixture",
            provider_source_id="paper-2",
            title="Study beta",
            canonical_url="https://example.invalid/paper-2",
        ),
        (
            ContentSection(
                section_id="results",
                section_type="document_text",
                text="alpha control outcome observations",
            ),
        ),
    )
    index_identity = store.build_lexical_index() if indexed else None
    resolver = CanonicalEvidenceAuthenticator(
        store=store,
        resolver=store,
        current_state_identity=lambda collection_id: STATE_ID,
    )
    query = OriginalQuery(text="alpha treatment outcome")
    requirements = EvidenceRequirementSet(
        original_query=query,
        requirements=(
            RequirementEntry(
                requirement=EvidenceRequirement(
                    description="Study outcome", basis="explicit"
                ),
                required=True,
                requiredness_source="explicit_user",
                provenance="explicitly_supplied",
            ),
        ),
        provenance="explicitly_supplied",
        completeness="declared_complete",
    )
    capability = CapabilityConfiguration(
        capability="sparse",
        status="available",
        configuration_id=INDEX_ID,
        index_identity=index_identity,
        expected_index_identity=index_identity,
    )
    context_capabilities = (
        CapabilityConfiguration(
            capability="context_selection",
            status="available",
            configuration_id="context-selection-fixture-v1",
        ),
        CapabilityConfiguration(
            capability="context_expansion",
            status="available",
            configuration_id="context-expansion-fixture-v1",
        ),
        CapabilityConfiguration(
            capability="reranker",
            status="available",
            configuration_id="reranker-fixture-v1",
        ),
    )
    request = AdaptiveRetrievalRequest(
        original_query=query,
        requirement_set=requirements,
        collection_id=collection.collection_id,
        expected_canonical_state_identity=STATE_ID,
        capabilities=(capability, *context_capabilities),
        caller_initial_strategy="sparse",
        permitted_corrective_capabilities=(
            "sparse",
            "context_selection",
            "context_expansion",
            "reranker",
        ),
    )
    state = make_initial_state(request, canonical_state_identity=STATE_ID)
    executor = AdaptiveRetrievalExecutor(
        authenticator=resolver,
        sparse_store=store,
        coverage_assessor=assessor or DeterministicStructuralAssessor(),
    )
    return store, executor, state


def test_sparse_action_executes_existing_sqlite_retrieval_and_applies_once(tmp_path):
    _, executor, state = runtime(tmp_path)
    decision = decide_next_action(state)
    assert decision.action is not None
    result, next_state = execute_and_apply(executor, state, decision.action)
    assert result.status == "succeeded", result.failure
    assert result.provider_invocation_status == "not_applicable"
    assert result.candidate_accounting.returned_candidate_occurrences == 2
    assert result.candidate_accounting.newly_acquired_candidates == 2
    assert result.observed_resources.retrieval_operations == 1
    assert len(next_state.candidates) == 2
    assert next_state.reassessment_required
    assert next_state.progress_history[-1].structural == "observed"
    with pytest.raises(ValueError, match="stale adaptive state|already applied"):
        apply_execution_result(next_state, result)


def test_dense_and_hybrid_actions_use_existing_managers_with_fake_embeddings(tmp_path):
    store, _, base_state = runtime(tmp_path)
    chunking_id = store.index_configuration(ChunkingConfig()).chunking_configuration_id
    provider = FakeEmbeddingProvider()
    dense = DenseIndexManager(store, provider)
    materialized = dense.materialize_embeddings(provider.space, provider, chunking_id)
    assert materialized.complete
    dense_configuration = DenseIndexConfiguration(
        chunking_configuration_id=chunking_id,
        embedding_space_id=provider.space.identity,
    )
    descriptor = dense.build_index(dense_configuration)
    dense_capability = CapabilityConfiguration(
        capability="dense",
        status="available",
        configuration_id=dense_configuration.configuration_id,
        index_identity=descriptor.index_identity,
        expected_index_identity=descriptor.index_identity,
    )
    authenticator = CanonicalEvidenceAuthenticator(
        store=store,
        resolver=store,
        current_state_identity=lambda collection_id: STATE_ID,
    )
    dense_request = AdaptiveRetrievalRequest(
        original_query=base_state.request.original_query,
        requirement_set=base_state.request.resolved_requirement_set,
        collection_id=base_state.request.collection_id,
        expected_canonical_state_identity=STATE_ID,
        capabilities=(dense_capability,),
        caller_initial_strategy="dense",
    )
    dense_state = make_initial_state(dense_request, canonical_state_identity=STATE_ID)
    dense_executor = AdaptiveRetrievalExecutor(
        authenticator=authenticator,
        dense_index=dense,
        coverage_assessor=DeterministicStructuralAssessor(),
    )
    dense_action = decide_next_action(dense_state).action
    assert dense_action is not None
    dense_result = dense_executor.execute(dense_state, dense_action)
    assert dense_result.status == "succeeded", dense_result.failure
    assert dense_result.provider_invocation_status == "known_invoked"
    assert dense_result.observed_resources.embedding_operations == 1

    sparse_configuration = store.index_configuration(ChunkingConfig())
    sparse_descriptor = store.build_index(sparse_configuration)
    sparse_capability = CapabilityConfiguration(
        capability="sparse",
        status="available",
        configuration_id=sparse_configuration.configuration_id,
        index_identity=sparse_descriptor.index_identity,
        expected_index_identity=sparse_descriptor.index_identity,
    )
    hybrid_capability = CapabilityConfiguration(
        capability="hybrid",
        status="available",
        configuration_id="hybrid-execution-fixture-v1",
        component_configuration_ids=(
            ("sparse", sparse_capability.configuration_id),
            ("dense", dense_configuration.configuration_id),
        ),
        hybrid_fusion_configuration=HybridFusionConfiguration(
            level="document",
            sparse_depth=2,
            dense_depth=1,
            sparse_weight=0.3,
            dense_weight=0.7,
        ),
        hybrid_fused_depth=3,
    )
    hybrid_request = AdaptiveRetrievalRequest(
        original_query=base_state.request.original_query,
        requirement_set=base_state.request.resolved_requirement_set,
        collection_id=base_state.request.collection_id,
        expected_canonical_state_identity=STATE_ID,
        capabilities=(sparse_capability, dense_capability, hybrid_capability),
        caller_initial_strategy="hybrid",
    )
    hybrid_state = make_initial_state(hybrid_request, canonical_state_identity=STATE_ID)
    hybrid_executor = AdaptiveRetrievalExecutor(
        authenticator=authenticator,
        hybrid_retriever=HybridRetriever(store, dense),
        coverage_assessor=DeterministicStructuralAssessor(),
    )
    sparse_calls = 0
    sparse_retrieve = store.retrieve_in_transaction

    def counted_sparse(*args, **kwargs):
        nonlocal sparse_calls
        sparse_calls += 1
        return sparse_retrieve(*args, **kwargs)

    store.retrieve_in_transaction = counted_sparse
    dense_calls = 0
    dense_retrieve = dense.retrieve_in_transaction

    def counted_dense(*args, **kwargs):
        nonlocal dense_calls
        dense_calls += 1
        return dense_retrieve(*args, **kwargs)

    dense.retrieve_in_transaction = counted_dense
    hybrid_action = decide_next_action(hybrid_state).action
    assert hybrid_action is not None
    hybrid_result = hybrid_executor.execute(hybrid_state, hybrid_action)
    assert hybrid_result.status == "succeeded", hybrid_result.failure
    assert hybrid_result.provider_invocation_status == "known_invoked"
    assert hybrid_action.requested_parameters["hybrid_fusion_configuration_id"] == (
        hybrid_capability.hybrid_fusion_configuration.configuration_id
    )
    assert hybrid_result.execution_provenance["hybrid_fusion_configuration_id"] == (
        hybrid_capability.hybrid_fusion_configuration.configuration_id
    )
    assert hybrid_result.requested_resources.retrieval_operations == 2
    assert hybrid_result.requested_resources.candidate_depth == 3
    assert hybrid_result.requested_resources.embedding_operations == 1
    assert hybrid_result.observed_resources.retrieval_operations == 2
    assert hybrid_result.observed_resources.embedding_operations == 1
    assert (sparse_calls, dense_calls) == (1, 1)
    assert hybrid_result.candidate_accounting.retained_after_fusion == len(
        hybrid_result.incoming_candidates
    )
    bad_parameters = dict(hybrid_action.requested_parameters)
    bad_parameters["hybrid_fusion_configuration_id"] = "unrelated-default-rff-v1"
    bad_action_data = hybrid_action.model_dump(mode="python")
    bad_action_data["requested_parameters"] = bad_parameters
    bad_action_data["action_id"] = None
    bad_action = type(hybrid_action).model_validate(bad_action_data)
    rejected = hybrid_executor.execute(hybrid_state, bad_action)
    assert rejected.status == "rejected"
    assert not rejected.attempted
    assert rejected.provider_invocation_status == "known_not_invoked"


def test_two_stream_hybrid_expansion_accounts_backend_calls_and_blocks_followup(
    tmp_path,
):
    store, _, base_state = runtime(tmp_path)
    chunking_id = store.index_configuration(ChunkingConfig()).chunking_configuration_id
    provider = FakeEmbeddingProvider()
    dense = DenseIndexManager(store, provider)
    assert dense.materialize_embeddings(provider.space, provider, chunking_id).complete
    dense_configuration = DenseIndexConfiguration(
        chunking_configuration_id=chunking_id,
        embedding_space_id=provider.space.identity,
    )
    descriptor = dense.build_index(dense_configuration)
    lexical = store.index_configuration(ChunkingConfig())
    lexical_descriptor = store.build_index(lexical)
    sparse_capability = CapabilityConfiguration(
        capability="sparse",
        status="available",
        configuration_id=lexical.configuration_id,
        index_identity=lexical_descriptor.index_identity,
        expected_index_identity=lexical_descriptor.index_identity,
    )
    dense_capability = CapabilityConfiguration(
        capability="dense",
        status="available",
        configuration_id=dense_configuration.configuration_id,
        index_identity=descriptor.index_identity,
        expected_index_identity=descriptor.index_identity,
    )
    fusion = HybridFusionConfiguration(
        level="document",
        sparse_depth=2,
        dense_depth=1,
        sparse_weight=0.3,
        dense_weight=0.7,
    )
    hybrid_capability = CapabilityConfiguration(
        capability="hybrid",
        status="available",
        configuration_id="hybrid-two-stream-expansion-v1",
        component_configuration_ids=(
            ("sparse", lexical.configuration_id),
            ("dense", dense_configuration.configuration_id),
        ),
        hybrid_fusion_configuration=fusion,
        hybrid_fused_depth=3,
    )
    variant = GeneratedQueryVariant(
        parent_query_id=base_state.request.original_query.query_id,
        parent_exact_input_id=base_state.request.original_query.exact_input_id,
        query_text="alpha measured treatment outcome",
        strategy=TransformationStrategy(name="retrieval_rewrite", version="fixture-v1"),
        purpose="Authored alternative wording for a focused accounting fixture.",
        generation=GenerationProvenance(result_id="authored-expansion-fixture"),
        output_schema_version="authored_expansion_v1",
    )
    request = base_state.request.model_copy(
        update={
            "capabilities": (
                sparse_capability,
                dense_capability,
                hybrid_capability,
                CapabilityConfiguration(
                    capability="query_expansion",
                    status="available",
                    configuration_id="fixture-query-expansion-v1",
                ),
            ),
            "caller_initial_strategy": "hybrid",
            "permitted_corrective_capabilities": (
                "query_expansion",
                "hybrid",
            ),
            "accepted_query_variants": (variant,),
            "resource_limits": RetrievalResourceLimits(
                retrieval_operations=6,
                corrective_iterations=3,
                cumulative_candidate_depth=100,
                embedding_operations=4,
                generation_operations=0,
                reranking_operations=0,
            ),
        }
    )
    request = AdaptiveRetrievalRequest.model_validate(
        request.model_dump(mode="python", exclude={"request_id"})
    )
    state = make_initial_state(request, canonical_state_identity=STATE_ID)
    authenticator = CanonicalEvidenceAuthenticator(
        store=store,
        resolver=store,
        current_state_identity=lambda collection_id: STATE_ID,
    )
    executor = AdaptiveRetrievalExecutor(
        authenticator=authenticator,
        hybrid_retriever=HybridRetriever(store, dense),
        multi_query_retriever=MultiQueryRetriever(
            sparse_store=store,
            dense_index=dense,
            hybrid_retriever=HybridRetriever(store, dense),
        ),
        coverage_assessor=DeterministicStructuralAssessor(),
    )
    sparse_calls = 0
    sparse_retrieve = store.retrieve_in_transaction

    def counted_sparse(*args, **kwargs):
        nonlocal sparse_calls
        sparse_calls += 1
        return sparse_retrieve(*args, **kwargs)

    store.retrieve_in_transaction = counted_sparse
    dense_calls = 0
    dense_retrieve = dense.retrieve_in_transaction

    def counted_dense(*args, **kwargs):
        nonlocal dense_calls
        dense_calls += 1
        return dense_retrieve(*args, **kwargs)

    dense.retrieve_in_transaction = counted_dense
    query_calls = 0
    embed_query = provider.embed_query_result

    def counted_embed(text):
        nonlocal query_calls
        query_calls += 1
        return embed_query(text)

    provider.embed_query_result = counted_embed
    config = AdaptivePolicyConfiguration(default_initial_depth=5, increased_depth=10)

    initial = decide_next_action(state, config).action
    assert initial is not None
    _, state = execute_and_apply(executor, state, initial)
    reassessment = decide_next_action(state, config).action
    assert reassessment is not None and reassessment.action_type == "reassess_evidence"
    _, state = execute_and_apply(executor, state, reassessment)
    state = state.model_copy(
        update={
            "gaps": (
                RetrievalGap(
                    category="accepted_expansion_targets_gap",
                    reason="Authored fixture supplies an eligible accepted alternative.",
                ),
            )
        }
    )
    expansion = decide_next_action(state, config)
    assert expansion.action is not None
    assert expansion.action.action_type == "query_expansion"
    assert expansion.action.requested_resources.retrieval_operations == 4
    assert expansion.action.requested_resources.embedding_operations == 2
    assert expansion.action.requested_resources.candidate_depth == 10
    counts_before_expansion = (sparse_calls, dense_calls, query_calls)
    expansion_result, state = execute_and_apply(executor, state, expansion.action)
    assert expansion_result.execution_provenance["allocated_stream_depths"] == [3, 2]
    assert expansion_result.execution_provenance["backend"] == "hybrid"
    assert expansion_result.observed_resources.retrieval_operations == 4
    assert expansion_result.observed_resources.embedding_operations == 2
    assert (
        sparse_calls - counts_before_expansion[0],
        dense_calls - counts_before_expansion[1],
        query_calls - counts_before_expansion[2],
    ) == (2, 2, 2)
    assert (sparse_calls, dense_calls, query_calls) == (3, 3, 3)
    assert state.resource_state.consumed.retrieval_operations == 6
    assert state.resource_state.consumed.embedding_operations == 3
    assert state.action_history[-1].observed_resources.retrieval_operations == 4
    assert (
        state.action_history[-1].candidate_accounting.requested_candidate_budget == 10
    )
    state = state.model_copy(
        update={
            "gaps": (
                RetrievalGap(
                    category="complementary_retrieval_needed",
                    reason="A second corrective action would require more backend calls.",
                ),
            )
        }
    )
    blocked = decide_next_action(state, config)
    assert blocked.action is None
    assert blocked.terminal_outcome == "budget_exhausted"
    assert (sparse_calls, dense_calls, query_calls) == (3, 3, 3)
    store.close()


def test_reassessment_runs_structural_assessor_without_claiming_support(tmp_path):
    _, executor, state = runtime(tmp_path)
    initial = decide_next_action(state).action
    assert initial is not None
    _, retrieved = execute_and_apply(executor, state, initial)
    reassess = decide_next_action(retrieved).action
    assert reassess is not None and reassess.action_type == "reassess_evidence"
    result, assessed = execute_and_apply(executor, retrieved, reassess)
    assert result.status == "succeeded"
    assert result.coverage_assessment.assessments[0].status == "unresolved_assessment"
    assert result.sufficiency_assessment.decision == "unresolved"
    assert not assessed.reassessment_required


def test_context_selection_uses_existing_selector_and_invalidates_assessment(tmp_path):
    store, _, state = runtime(tmp_path)
    executor = AdaptiveRetrievalExecutor(
        authenticator=CanonicalEvidenceAuthenticator(
            store=store,
            resolver=store,
            current_state_identity=lambda collection_id: STATE_ID,
        ),
        sparse_store=store,
        coverage_assessor=DeterministicStructuralAssessor(),
        context_resolver=SQLiteCanonicalContextResolver(store.connection),
        context_selection=ContextSelectionConfig(
            policy="overlap_greedy", budget=6000, candidate_depth=10
        ),
    )
    retrieval = decide_next_action(state).action
    assert retrieval is not None
    _, retrieved = execute_and_apply(executor, state, retrieval)
    reassessment = decide_next_action(retrieved).action
    assert reassessment is not None
    _, retrieved = execute_and_apply(executor, retrieved, reassessment)
    proposal = ActionProposal(
        action_type="select_context",
        original_query_id=state.request.original_query.query_id,
        exact_input_id=state.request.original_query.exact_input_id,
        required_capability="context_selection",
        retrieval_configuration_id="context-selection-fixture-v1",
        evidence_scope_identity=retrieved.current_scope_identity,
        requested_resources=ResourceAllocation(context_characters=6000),
        rationale="Authored context selection fixture.",
    )
    result, selected = execute_and_apply(executor, retrieved, proposal)
    assert result.status == "succeeded", result.failure
    assert result.context.actual_characters > 0
    assert result.assessment_scope.supplied_evidence_ids
    assert selected.reassessment_required
    assert selected.coverage_assessment is not None
    assert (
        selected.coverage_assessment.scope_identity != selected.current_scope_identity
    )


def test_failed_corrective_retrieval_preserves_prior_canonical_candidates(tmp_path):
    store, executor, state = runtime(tmp_path)
    first = decide_next_action(state).action
    assert first is not None
    _, retrieved = execute_and_apply(executor, state, first)
    reassessment = decide_next_action(retrieved).action
    assert reassessment is not None
    _, retrieved = execute_and_apply(executor, retrieved, reassessment)
    proposal = ActionProposal(
        action_type="increase_depth",
        original_query_id=state.request.original_query.query_id,
        exact_input_id=state.request.original_query.exact_input_id,
        required_capability="sparse",
        retrieval_configuration_id=INDEX_ID,
        evidence_scope_identity=retrieved.current_scope_identity,
        requested_parameters={"depth": 40},
        requested_resources=ResourceAllocation(
            retrieval_operations=1, candidate_depth=40
        ),
        rationale="Authored corrective failure fixture.",
    )
    failing_executor = AdaptiveRetrievalExecutor(
        authenticator=CanonicalEvidenceAuthenticator(
            store=store,
            resolver=store,
            current_state_identity=lambda collection_id: STATE_ID,
        ),
        sparse_store=SQLiteCorpusStore(tmp_path / "missing-index.sqlite"),
    )
    result, after = execute_and_apply(failing_executor, retrieved, proposal)
    assert result.status == "failed"
    assert result.provider_invocation_status == "not_applicable"
    assert after.candidates == retrieved.candidates
    assert after.assessment_scope == retrieved.assessment_scope
    assert not after.reassessment_required
    assert after.resource_state.consumed.candidate_depth is None


def test_injected_reranking_changes_order_without_acquiring_candidates(tmp_path):
    store, _, state = runtime(tmp_path)
    initial_executor = AdaptiveRetrievalExecutor(
        authenticator=CanonicalEvidenceAuthenticator(
            store=store,
            resolver=store,
            current_state_identity=lambda collection_id: STATE_ID,
        ),
        sparse_store=store,
        coverage_assessor=DeterministicStructuralAssessor(),
    )
    retrieval = decide_next_action(state).action
    assert retrieval is not None
    _, retrieved = execute_and_apply(initial_executor, state, retrieval)
    reassessment = decide_next_action(retrieved).action
    assert reassessment is not None
    _, retrieved = execute_and_apply(initial_executor, retrieved, reassessment)
    reversed_order = tuple(reversed(retrieved.candidate_order))

    class FakeRerankerAdapter:
        def execute(self, proposal, current):
            return ActionExecutionResult(
                proposal=proposal,
                state_identity_before=current.state_identity,
                canonical_state_identity=current.canonical_state_identity,
                status="succeeded",
                attempted=True,
                provider_invocation_status="known_invoked",
                returned_candidate_order=reversed_order,
                ordering_changed=reversed_order != current.candidate_order,
                requested_resources=proposal.requested_resources,
                observed_resources=ResourceMeasurements(
                    retrieval_operations=0,
                    reranking_operations=1,
                    elapsed_seconds=0.002,
                ),
                execution_provenance={
                    "adapter": "authored fake around existing reranking boundary",
                    "input_count": len(current.candidates),
                },
            )

    executor = AdaptiveRetrievalExecutor(
        authenticator=CanonicalEvidenceAuthenticator(
            store=store,
            resolver=store,
            current_state_identity=lambda collection_id: STATE_ID,
        ),
        mechanisms={"rerank_candidates": FakeRerankerAdapter()},
    )
    proposal = ActionProposal(
        action_type="rerank_candidates",
        original_query_id=state.request.original_query.query_id,
        exact_input_id=state.request.original_query.exact_input_id,
        required_capability="reranker",
        retrieval_configuration_id="reranker-fixture-v1",
        evidence_scope_identity=retrieved.current_scope_identity,
        requested_resources=ResourceAllocation(reranking_operations=1),
        rationale="Authored reranking adapter fixture.",
    )
    result, reranked = execute_and_apply(executor, retrieved, proposal)
    assert result.ordering_changed
    assert not result.incoming_candidates
    assert reranked.candidate_order == reversed_order
    assert len(reranked.candidates) == len(retrieved.candidates)
    assert (
        reranked.candidate_aggregation_history
        == retrieved.candidate_aggregation_history
    )


def test_stale_scope_proposal_is_rejected_before_retrieval(tmp_path):
    _, executor, state = runtime(tmp_path)
    proposal = decide_next_action(state).action
    assert proposal is not None
    changed = state.model_copy(
        update={
            "assessment_scope": AssessmentScope(
                canonical_state_identity=STATE_ID,
                retrieval_failures=("fixture scope change",),
            )
        }
    )
    result = executor.execute(changed, proposal)
    assert result.status == "rejected"
    assert not result.attempted
    assert result.provider_invocation_status == "known_not_invoked"


def test_incompatible_live_canonical_state_rejects_without_provider_invocation(
    tmp_path,
):
    store, _, state = runtime(tmp_path)
    request = state.request
    proposal = decide_next_action(state).action
    assert proposal is not None
    authenticator = CanonicalEvidenceAuthenticator(
        store=store,
        resolver=store,
        current_state_identity=lambda collection_id: "changed-state",
    )
    executor = AdaptiveRetrievalExecutor(
        authenticator=authenticator, sparse_store=store
    )
    result = executor.execute(state, proposal)
    assert request.expected_canonical_state_identity == STATE_ID
    assert result.status == "rejected"
    assert result.failure.stage == "local_validation"
    assert result.provider_invocation_status == "known_not_invoked"


def test_failed_retrieval_preserves_prior_candidates_and_unknown_cost(tmp_path):
    store, _, state = runtime(tmp_path, indexed=False)
    # A configured index with an obsolete physical identity fails during the
    # backend call. The executor retains unknown candidate/embedding costs.
    proposal = decide_next_action(state).action
    assert proposal is not None
    failed_store = SQLiteCorpusStore(tmp_path / "empty.sqlite")
    executor = AdaptiveRetrievalExecutor(
        authenticator=CanonicalEvidenceAuthenticator(
            store=store,
            resolver=store,
            current_state_identity=lambda collection_id: STATE_ID,
        ),
        sparse_store=failed_store,
    )
    result = executor.execute(state, proposal)
    assert result.status == "failed"
    assert result.attempted
    assert result.observed_resources.candidate_depth is None
    assert result.failure.stage == "provider_invocation"
    _, next_state = execute_and_apply(executor, state, proposal)
    assert next_state.candidates == ()
    assert next_state.resource_state.consumed.candidate_depth is None


def test_execution_result_rejects_allocation_drift(tmp_path):
    _, _, state = runtime(tmp_path)
    proposal = decide_next_action(state).action
    assert proposal is not None
    with pytest.raises(ValidationError, match="allocation differs"):
        ActionExecutionResult(
            proposal=proposal,
            state_identity_before=state.state_identity,
            canonical_state_identity=STATE_ID,
            status="succeeded",
            attempted=True,
            provider_invocation_status="not_applicable",
            requested_resources=proposal.requested_resources.model_copy(
                update={"retrieval_operations": 2}
            ),
        )


def test_existing_reranking_engine_adapter_uses_canonical_candidate_pool(tmp_path):
    store, _, state = runtime(tmp_path)
    base_executor = AdaptiveRetrievalExecutor(
        authenticator=CanonicalEvidenceAuthenticator(
            store=store,
            resolver=store,
            current_state_identity=lambda collection_id: STATE_ID,
        ),
        sparse_store=store,
        coverage_assessor=DeterministicStructuralAssessor(),
    )
    initial = decide_next_action(state).action
    assert initial is not None
    _, state = execute_and_apply(base_executor, state, initial)
    reassessment = decide_next_action(state).action
    assert reassessment is not None
    _, state = execute_and_apply(base_executor, state, reassessment)
    index = state.request.capability("sparse")

    def pool_factory(_proposal, current):
        candidates = []
        by_key = {
            f"{item.candidate.granularity}:{item.candidate.canonical_candidate_id}": item
            for item in current.candidates
        }
        for rank, key in enumerate(current.candidate_order, 1):
            aggregate = by_key[key]
            candidate = aggregate.candidate
            chunk = store.get_chunk(candidate.canonical_candidate_id)
            from aion.retrieval.results import RankedRetrievalHit

            hit = RankedRetrievalHit(rank=rank, chunk=chunk, score=float(rank))
            candidates.append(
                FusionCandidateInput(
                    identity=chunk.chunk_id,
                    canonical_document_id=chunk.document_id,
                    revision_id=chunk.revision_id,
                    rank=rank,
                    score=float(rank),
                    score_direction="lower_is_better",
                    chunk=hit,
                )
            )
        component = FusionComponentRanking(
            component="sparse",
            collection_id=current.request.collection_id,
            canonical_state_identity=current.canonical_state_identity,
            representation_identity=store.get_chunk(
                current.candidates[0].candidate.canonical_candidate_id
            ).chunking_config_id,
            retrieval_configuration_id=index.configuration_id,
            index_identity=index.index_identity,
            requested_depth=max(1, len(candidates)),
            candidates=tuple(candidates),
        )
        configuration = CandidatePoolConfiguration(
            mode="sparse_only",
            level="passage",
            sparse_depth=max(1, len(candidates)),
            dense_depth=max(1, len(candidates)),
            candidate_cap=None,
            union_ordering_policy="component_rank_v1",
            tie_break_policy="component_order_then_canonical_identity_v1",
            text_representation_strategy="exact_canonical_passage_v1",
        )
        resolver = sqlite_canonical_text_resolver(
            store.connection,
            whole_document_chunking_configuration_id=component.representation_identity,
            collection_id=current.request.collection_id,
        )
        return build_candidate_pool(
            current.request.original_query.text,
            configuration,
            sparse=component,
            text_resolver=resolver,
        )

    class FakeProvider:
        def __init__(self):
            self.identity = RerankerModelIdentity(
                model_id="fixture/fake-reranker",
                revision="a" * 40,
                architecture="deterministic fake scorer",
                license="test",
                config_sha256="b" * 64,
                tokenizer_identity="fixture-tokenizer-v1",
            )
            self.configuration = RerankerConfiguration(
                model=self.identity,
                scoring_algorithm="sequence_classification_scalar_v1",
                formatting_id="fixture-pair-v1",
                max_sequence_length=128,
                truncation_policy="reject_if_truncated_v1",
                output_semantics="raw_scalar_logit_v1",
            )
            self.calls = 0

        def score(self, request):
            self.calls += 1
            ordered = tuple(reversed(request.candidates))
            scores = tuple(
                PairScore(
                    candidate=candidate,
                    score=float(len(request.candidates) - rank + 1),
                    score_semantics="raw_scalar_logit_v1",
                    score_rank=rank,
                    truncation=TruncationObservation(
                        original_input_tokens=8,
                        effective_input_tokens=8,
                        sequence_limit=128,
                        truncated=False,
                        query_tokens=2,
                        document_tokens_before=4,
                        document_tokens_after=4,
                        policy="fixture_no_truncation_v1",
                    ),
                )
                for rank, candidate in enumerate(ordered, 1)
            )
            return RerankingResult(
                status="succeeded",
                query=request.query,
                model_identity=self.identity,
                configuration_identity=self.configuration.configuration_identity,
                scores=scores,
                runtime=RuntimeObservations(
                    device="cpu",
                    backend="fake",
                    precision="float32",
                    batch_size=request.batch_size,
                    pair_count=len(scores),
                    input_formatting_seconds=0,
                    tokenization_seconds=0,
                    forward_seconds=0.001,
                    output_conversion_seconds=0,
                    total_seconds=0.001,
                ),
            )

    provider = FakeProvider()
    adapter = ExistingRerankingActionAdapter(
        pool_factory=pool_factory, provider=provider
    )
    executor = AdaptiveRetrievalExecutor(
        authenticator=CanonicalEvidenceAuthenticator(
            store=store,
            resolver=store,
            current_state_identity=lambda collection_id: STATE_ID,
        ),
        mechanisms={"rerank_candidates": adapter},
    )
    proposal = ActionProposal(
        action_type="rerank_candidates",
        original_query_id=state.request.original_query.query_id,
        exact_input_id=state.request.original_query.exact_input_id,
        required_capability="reranker",
        retrieval_configuration_id="reranker-fixture-v1",
        evidence_scope_identity=state.current_scope_identity,
        requested_resources=ResourceAllocation(reranking_operations=1),
        rationale="Exercise the existing reranking engine with canonical text.",
    )
    result, reranked = execute_and_apply(executor, state, proposal)
    assert result.status == "succeeded", result.failure
    assert provider.calls == 1
    assert result.execution_provenance["input_candidate_count"] == len(state.candidates)
    assert result.execution_provenance["scored_candidate_count"] == len(
        state.candidates
    )
    assert result.candidate_accounting.retained_after_reranking == len(state.candidates)
    assert result.ordering_changed
    assert len(reranked.candidates) == len(state.candidates)


@pytest.mark.parametrize("resolve_binding", [True, False])
def test_existing_decomposition_adapter_executes_bound_v2_dependency(
    tmp_path, resolve_binding
):
    store, _, base_state = runtime(tmp_path)
    requirement = base_state.request.resolved_requirement_set.requirements[0]
    plan = DecompositionPlan(
        decomposition_needed=True,
        evidence_requirements=(requirement.requirement,),
        subquestions=(
            Subquestion(
                identity=SubquestionIdentity(subquestion_id="treatment", ordinal=1),
                query_template="alpha treatment",
                purpose="Find treatment information.",
                evidence_requirements=(
                    EvidenceRequirementReference(
                        requirement_id=requirement.requirement_id
                    ),
                ),
            ),
            Subquestion(
                identity=SubquestionIdentity(subquestion_id="outcome", ordinal=2),
                query_template="alpha {topic}",
                purpose="Find outcome information.",
                evidence_requirements=(
                    EvidenceRequirementReference(
                        requirement_id=requirement.requirement_id
                    ),
                ),
                dependencies=(
                    Dependency(
                        prerequisite_subquestion_id="treatment",
                        purpose="Resolve the topic from the prerequisite evidence.",
                    ),
                ),
                bindings=(
                    IntermediateBindingSpec(
                        binding_name="topic",
                        source_subquestion_id="treatment",
                        extraction_instruction="Identify the outcome topic.",
                        placeholder="{topic}",
                    ),
                ),
            ),
        ),
        rationale="Authored independent retrieval steps.",
    ).bind_to_query(base_state.request.original_query)
    decomposition_capability = CapabilityConfiguration(
        capability="decomposition",
        status="available",
        configuration_id="decomposition-fixture-v1",
    )
    request = AdaptiveRetrievalRequest.model_validate(
        base_state.request.model_dump(mode="json", exclude={"request_id"})
        | {
            "capabilities": (
                *base_state.request.capabilities,
                decomposition_capability,
            ),
            "permitted_corrective_capabilities": (
                "sparse",
                "context_selection",
                "context_expansion",
                "reranker",
                "decomposition",
            ),
            "supplied_decomposition": plan,
        }
    )
    state = make_initial_state(request, canonical_state_identity=STATE_ID)
    initial_executor = AdaptiveRetrievalExecutor(
        authenticator=CanonicalEvidenceAuthenticator(
            store=store,
            resolver=store,
            current_state_identity=lambda collection_id: STATE_ID,
        ),
        sparse_store=store,
        coverage_assessor=DeterministicStructuralAssessor(),
    )
    initial = decide_next_action(state).action
    assert initial is not None
    _, state = execute_and_apply(initial_executor, state, initial)
    reassessment = decide_next_action(state).action
    assert reassessment is not None
    _, state = execute_and_apply(initial_executor, state, reassessment)

    class Resolver:
        def resolve(self, spec, result):
            if resolve_binding and result.candidates:
                return IntermediateResolution(
                    status="resolved",
                    value="outcome",
                    supporting_candidate_ids=(result.candidates[0].identity,),
                    message="Authored deterministic fixture binding.",
                )
            return IntermediateResolution(
                status="insufficient_evidence",
                message="Authored unresolved dependency fixture.",
            )

    def request_factory(subquestion, resolved_query, depth):
        return MultiQueryRetrievalRequest(
            original_query=OriginalQuery(text=resolved_query),
            backend="sparse",
            granularity="passage",
            collection_id=request.collection_id,
            candidate_budget=EqualTotalCandidateBudget(total_budget=depth),
            final_result_depth=depth,
            sparse_configuration_id=INDEX_ID,
            sparse_expected_index_identity=request.capabilities[
                0
            ].expected_index_identity,
        )

    adapter = ExistingDecompositionActionAdapter(
        retriever=MultiQueryRetriever(sparse_store=store),
        request_factory=request_factory,
        resolver=Resolver(),
        canonical_resolver=store,
    )
    executor = AdaptiveRetrievalExecutor(
        authenticator=CanonicalEvidenceAuthenticator(
            store=store,
            resolver=store,
            current_state_identity=lambda collection_id: STATE_ID,
        ),
        mechanisms={"supplied_decomposition": adapter},
    )
    proposal = ActionProposal(
        action_type="supplied_decomposition",
        original_query_id=request.original_query.query_id,
        exact_input_id=request.original_query.exact_input_id,
        required_capability="decomposition",
        retrieval_configuration_id="decomposition-fixture-v1",
        decomposition_plan_id=plan.plan_id,
        evidence_scope_identity=state.current_scope_identity,
        requested_resources=ResourceAllocation(
            retrieval_operations=2, candidate_depth=10
        ),
        rationale="Execute the exact-input-bound dependent v2 plan through the existing engine.",
    )
    result, adapted = execute_and_apply(executor, state, proposal)
    assert result.status == ("succeeded" if resolve_binding else "partial"), (
        result.failure
    )
    assert result.execution_provenance["decomposition_result_id"]
    assert result.execution_provenance["retrieval_operations"] == (
        2 if resolve_binding else 1
    )
    assert result.candidate_accounting.returned_candidate_occurrences > 0
    assert result.candidate_accounting.newly_acquired_candidates == 0
    assert result.candidate_accounting.previously_seen_candidates > 0
    assert not adapted.reassessment_required
    outcomes = result.execution_provenance["outcomes"]
    assert outcomes[0]["status"] == "succeeded"
    assert outcomes[1]["status"] == ("succeeded" if resolve_binding else "skipped")
