"""Run ordinary progressive research against a temporary canonical corpus."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from aion.phase2_capabilities import (
    Phase2ResearchConfiguration,
    Phase2RetrievalProfile,
    Phase2RuntimeDependencies,
)
from aion.progressive_research import ProgressiveDecision, ProgressiveResearchRuntime
from aion.research_plans import CorpusRetrievalInputs, PrepareCorpusRetrievalInputs
from aion.research_run import ResearchDependencies, ResearchRunConfig, run_research
from aion.retrieval.context_configurations import (
    ContextExpansionConfig,
    ContextSelectionConfig,
)
from aion.retrieval.corpus import ChunkingConfig
from aion.retrieval.documents import ContentSection, SourceReference
from aion.retrieval.storage import SQLiteCorpusStore
from aion.schemas import QuestionAnalysis
from aion.synthesis import SynthesisProposal


class _SynthesisModel:
    model = "aion-017g3-deterministic-example"

    def with_structured_output(self, _schema, **_kwargs):
        def invoke(prompt):
            print("Actual synthesis prompt evidence payload:")
            print(prompt.to_messages()[-1].content)
            return {
                "parsed": SynthesisProposal(
                    findings=(
                        {
                            "text": "The selected canonical passage reports the measurement.",
                            "kind": "evidence",
                            "evidence_aliases": ("E1",),
                        },
                    )
                ),
                "parsing_error": None,
                "raw": AIMessage(content="deterministic synthesis example"),
            }

        return RunnableLambda(invoke)


def main() -> None:
    question = "What evidence describes a muon detector measurement?"
    with tempfile.TemporaryDirectory(prefix="aion-017g3-") as temporary:
        store = SQLiteCorpusStore(Path(temporary) / "corpus.sqlite")
        collection = store.create_collection("offline progressive research")
        store.ingest(
            collection.collection_id,
            SourceReference(
                provider="openalex",
                provider_source_id="muon-detector-report",
                title="Muon detector report",
                canonical_url="https://example.invalid/muon-detector-report",
            ),
            (
                ContentSection(
                    section_id="results",
                    section_type="article_section",
                    heading="Results",
                    text=(
                        "The detector recorded a stable muon tracer measurement. "
                        "The apparatus was calibrated before observation. " * 8
                    ),
                ),
            ),
        )
        chunking = ChunkingConfig(max_characters=800)
        lexical = store.index_configuration(chunking)
        store.materialize_chunks(chunking)
        index = store.build_index(lexical)
        profile = Phase2RetrievalProfile(
            name="lexical",
            profile_id="example-236-lexical",
            corpus_identity="example-236-corpus",
            retrieval_request=CorpusRetrievalInputs(
                query="replaced by progressive planner",
                collection_id=collection.collection_id,
                limit=5,
                retrieval_mode="sparse",
                retrieval_configuration_id=lexical.configuration_id,
                expected_index_identity=index.index_identity,
                query_policy_id="unicode_alnum_or_exact_dedup_v1",
                profile="lexical",
                context_expansion=ContextExpansionConfig(strategy="child_only"),
                context_selection=ContextSelectionConfig(
                    policy="child_preserving",
                    budget=1100,
                    candidate_depth=5,
                    budget_unit="serialized_characters",
                ),
            ),
            preparation=PrepareCorpusRetrievalInputs(
                collection_id=collection.collection_id,
                retrieval_mode="sparse",
                chunking=chunking,
            ),
        )
        phase2 = Phase2ResearchConfiguration(
            configuration_id="example-236-config",
            corpus_identity="example-236-corpus",
            profiles=(profile,),
        )
        analysis = QuestionAnalysis(
            topic="muon detector evidence",
            intent="investigation",
            complexity="low",
            requires_external_evidence=True,
            rationale="This example uses a deterministic evidence-seeking classification.",
        )

        def choose_decision(inputs):
            state = json.loads(inputs["state"])
            print("Planner-facing capability projection:")
            print(json.dumps(state["phase2_capabilities"], indent=2))
            print("Selected high-level intent: retrieve_corpus_evidence (lexical)")
            return {
                "parsed": ProgressiveDecision(
                    action="retrieve_corpus_evidence",
                    profile="lexical",
                    query=question,
                ),
                "raw": AIMessage(content="select configured lexical retrieval"),
            }

        def investigation_factory(**kwargs):
            runtime = ProgressiveResearchRuntime(
                run_id=kwargs["run_id"],
                classification_chain=RunnableLambda(lambda _: {"parsed": analysis}),
                decision_chain=RunnableLambda(choose_decision),
                phase2_runtime=kwargs["phase2_runtime"],
                max_action_dispatches=min(12, kwargs["budgets"].production_actions),
                model_execution_kind="simulated",
            )

            class Investigation:
                production = runtime.production

                def invoke(self):
                    return runtime.invoke(kwargs["question"])

                def close(self):
                    runtime.close()

            return Investigation()

        result = run_research(
            question,
            ResearchRunConfig(
                run_id="example-236-run",
                verification_mode="deterministic",
                phase2_configuration_id=phase2.configuration_id,
                phase2_profile_id=profile.profile_id,
            ),
            ResearchDependencies(
                model=_SynthesisModel(),
                investigation_factory=investigation_factory,
                classify_route=lambda _question: "research",
                model_execution_kind="simulated",
                synthesis_execution_kind="simulated",
                phase2_configuration=phase2,
                phase2_runtime_dependencies=Phase2RuntimeDependencies(
                    corpus_identity=phase2.corpus_identity,
                    corpus_store=store,
                ),
            ),
        )
        print("Phase 2 execution:")
        for execution in result.investigation_outcome["phase2_executions"]:
            print(
                json.dumps(
                    {
                        "intent": execution["intent"],
                        "requested_profile": execution["requested_profile"],
                        "effective_configuration_identity": execution[
                            "profile_configuration_identity"
                        ],
                        "plan_id": execution["plan_id"],
                        "status": execution["execution_status"],
                        "steps": [
                            {"action": row["action"], "status": row["status"]}
                            for row in execution["step_results"]
                        ],
                        "registered_evidence_ids": execution["evidence_ids"],
                        "resources": execution["resources"],
                    },
                    indent=2,
                )
            )
        print(
            "Parent attempted action steps:",
            result.resource_measurements.production_dispatches,
        )
        print(
            "Synthesis:",
            result.synthesis_outcome.status if result.synthesis_outcome else "fallback",
        )
        print("Limitations:", list(result.limitations))
        print(
            "Verification:",
            result.deterministic_finding_verification.status
            if result.deterministic_finding_verification
            else "not available",
        )
        if result.deterministic_finding_verification:
            print(
                "Verification diagnostics:",
                result.deterministic_finding_verification.diagnostics,
            )
        store.close()


if __name__ == "__main__":
    main()
