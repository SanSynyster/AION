"""Offline AION-017D retrieval, reranking, context and synthesis example."""

from __future__ import annotations

import tempfile
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from aion.production_research import ProductionResearchRuntime
from aion.research_plans import (
    CorpusRetrievalInputs,
    ExecutableResearchPlan,
    ExecutableStep,
    OutputReference,
    RetrievalEvidenceInputs,
)
from aion.retrieval.context_configurations import (
    ContextExpansionConfig,
    ContextSelectionConfig,
)
from aion.retrieval.documents import ContentSection, SourceReference
from aion.retrieval.reranking.candidate_pool import CandidatePoolConfiguration
from aion.retrieval.reranking.contracts import (
    PairScore,
    RerankerConfiguration,
    RerankerModelIdentity,
    RerankingResult,
    RuntimeObservations,
    TruncationObservation,
)
from aion.retrieval.storage import SQLiteCorpusStore
from aion.synthesis import SynthesisProposal, synthesize


class FixtureReranker:
    def __init__(self):
        self.identity = RerankerModelIdentity(
            model_id="fixture/reranker",
            revision="offline-v1",
            architecture="deterministic fake scorer",
            license="test",
            config_sha256="d" * 64,
            tokenizer_identity="fixture-tokenizer",
        )
        self.configuration = RerankerConfiguration(
            model=self.identity,
            scoring_algorithm="sequence_classification_scalar_v1",
            formatting_id="fixture-query-text-v1",
            max_sequence_length=256,
            truncation_policy="reject_if_truncated_v1",
            output_semantics="raw_scalar_logit_v1",
        )

    def score(self, request):
        rows = tuple(
            PairScore(
                candidate=item,
                score=float(rank),
                score_semantics="raw_scalar_logit_v1",
                score_rank=rank,
                truncation=TruncationObservation(
                    original_input_tokens=8,
                    effective_input_tokens=8,
                    sequence_limit=256,
                    truncated=False,
                    query_tokens=2,
                    document_tokens_before=6,
                    document_tokens_after=6,
                    policy="fixture_no_truncation_v1",
                ),
            )
            for rank, item in enumerate(request.candidates, 1)
        )
        return RerankingResult(
            status="succeeded",
            query=request.query,
            model_identity=self.identity,
            configuration_identity=self.configuration.configuration_identity,
            scores=rows,
            runtime=RuntimeObservations(
                device="cpu",
                backend="fixture",
                precision="float32",
                batch_size=request.batch_size,
                pair_count=len(rows),
                input_formatting_seconds=0,
                tokenization_seconds=0,
                forward_seconds=0,
                output_conversion_seconds=0,
                total_seconds=0,
            ),
        )


class FixtureSynthesisModel:
    model = "fixture/synthesis"

    def __init__(self):
        self.input_text = ""

    def with_structured_output(self, _schema, **_kwargs):
        def invoke(prompt):
            self.input_text = prompt.to_messages()[-1].content
            return {
                "parsed": SynthesisProposal(),
                "parsing_error": None,
                "raw": AIMessage(
                    content="",
                    usage_metadata={
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                    },
                ),
            }

        return RunnableLambda(invoke)


def main():
    with tempfile.TemporaryDirectory(prefix="aion-017d-") as directory:
        store = SQLiteCorpusStore(Path(directory) / "corpus.sqlite")
        collection = store.create_collection("aion-017d-demo")
        store.ingest(
            collection.collection_id,
            SourceReference(
                provider="wikipedia",
                provider_source_id="fixture-017d",
                title="Muon detector fixture",
                canonical_url="https://fixture.invalid/muon-detector",
            ),
            (
                ContentSection(
                    section_id="abstract",
                    section_type="abstract",
                    text="The muon detector retained a stable signal in the fixture report.",
                ),
                ContentSection(
                    section_id="results",
                    section_type="article_section",
                    heading="Results",
                    text="The muon detector report describes a stable calibration result.",
                ),
            ),
        )
        store.build_lexical_index()
        inputs = CorpusRetrievalInputs(
            query="muon detector stable signal",
            collection_id=collection.collection_id,
            limit=5,
            retrieval_mode="sparse",
            query_policy_id="unicode_alnum_or_exact_dedup_v1",
            candidate_pool=CandidatePoolConfiguration(
                mode="sparse_only",
                level="passage",
                sparse_depth=5,
                dense_depth=5,
                candidate_cap=5,
                union_ordering_policy="component_rank_v1",
                tie_break_policy="component_order_then_canonical_identity_v1",
                text_representation_strategy="canonical_passage_v1",
            ),
            rerank_candidates=True,
            context_expansion=ContextExpansionConfig(strategy="child_only"),
            context_selection=ContextSelectionConfig(
                policy="child_preserving",
                budget=1000,
                budget_unit="serialized_characters",
                candidate_depth=5,
            ),
        )
        plan = ExecutableResearchPlan(
            plan_id="aion-017d-demo-plan",
            objective="Select and present bounded canonical evidence.",
            steps=(
                ExecutableStep(
                    step_id="retrieve",
                    action="retrieve_corpus",
                    description="Retrieve, rerank and select canonical context.",
                    inputs=inputs,
                    expected_output_type="corpus_retrieval_candidates",
                ),
                ExecutableStep(
                    step_id="register",
                    action="register_retrieval_evidence",
                    description="Explicitly register the selected context spans.",
                    inputs=RetrievalEvidenceInputs(
                        candidate_ids=(
                            OutputReference(
                                step_id="retrieve",
                                output_type="corpus_retrieval_candidates",
                                selection="selected_context",
                            ),
                        )
                    ),
                    dependencies=("retrieve",),
                    expected_output_type="registered_evidence_ids",
                ),
            ),
        )
        with ProductionResearchRuntime(
            run_id="aion-017d-demo",
            corpus_store=store,
            reranker_provider=FixtureReranker(),
        ) as runtime:
            result = runtime.execute(plan)
            retrieval = runtime.last_action_outputs["retrieve"]
            investigation = {
                "original_question": "What does the fixture report about the muon detector?",
                "evidence_ledger": result.evidence_ledger.model_dump(mode="json"),
                "source_workspace": {"sources": []},
                "limitations": (),
            }
            model = FixtureSynthesisModel()
            context, synthesis = synthesize(investigation, model)
            print("plan status:", result.execution.status)
            print(
                "retrieved chunk IDs:",
                [hit.chunk.chunk_id for hit in retrieval.result.hits],
            )
            print(
                "reranked candidate order:",
                [row.pool_candidate.identity for row in retrieval.reranking.ranked],
            )
            print(
                "selected evidence spans:",
                [row.canonical_evidence_id for row in retrieval.selected_context_spans],
            )
            print(
                "registered evidence IDs:",
                [row.evidence_id for row in result.evidence_ledger.evidence],
            )
            print("supplied evidence IDs:", list(synthesis.supplied_evidence_ids))
            print("context config:", retrieval.context_selection_configuration_identity)
            print(
                "context characters requested / serialized:",
                inputs.context_selection.budget,
                retrieval.resources.serialized_context_characters,
            )
            print(
                "synthesis payload characters:", synthesis.serialized_context_characters
            )
            print("captured synthesis input:", model.input_text)
            print(
                "reranking resource observations:",
                retrieval.resources.model_dump(mode="json"),
            )
            print("synthesis status:", synthesis.status)
            if not result.evidence_ledger.evidence:
                raise RuntimeError("demo expected selected evidence to register")
            if context.included_evidence_ids != synthesis.supplied_evidence_ids:
                raise RuntimeError(
                    "demo evidence presentation did not match the exact synthesis context"
                )
        store.close()


if __name__ == "__main__":
    main()
