"""Run bounded AION-016 retrieval through the production research executor."""

from tempfile import TemporaryDirectory

from aion.adaptive_retrieval import (
    AdaptiveRetrievalRequest,
    CapabilityConfiguration,
    RetrievalResourceLimits,
)
from aion.evidence_coverage import EvidenceRequirementSet, RequirementEntry
from aion.production_research import ProductionResearchRuntime
from aion.query_understanding import EvidenceRequirement, OriginalQuery
from aion.research_plans import (
    AdaptiveCorpusRetrievalInputs,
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
from aion.retrieval.storage import INDEX_ID, SQLiteCorpusStore


def main():
    with TemporaryDirectory(prefix="aion-017e-") as temporary:
        store = SQLiteCorpusStore(f"{temporary}/corpus.sqlite")
        collection = store.create_collection("adaptive demo collection")
        store.ingest(
            collection.collection_id,
            SourceReference(
                provider="fixture",
                provider_source_id="adaptive-demo-1",
                title="Adaptive demo source",
                canonical_url="https://fixture.invalid/aion-017e",
            ),
            (
                ContentSection(
                    section_id="results",
                    section_type="article_section",
                    heading="Results",
                    text="The fixture reports a stable measured outcome in the study group.",
                ),
            ),
        )
        index_identity = store.build_lexical_index()
        query = OriginalQuery(text="What measured outcome does the fixture report?")
        requirements = EvidenceRequirementSet(
            original_query=query,
            requirements=(
                RequirementEntry(
                    requirement=EvidenceRequirement(
                        description="Reported measured outcome", basis="explicit"
                    ),
                    required=True,
                    requiredness_source="explicit_user",
                    provenance="explicitly_supplied",
                ),
            ),
            provenance="explicitly_supplied",
            completeness="declared_complete",
        )
        request = AdaptiveRetrievalRequest(
            original_query=query,
            requirement_set=requirements,
            collection_id=collection.collection_id,
            caller_initial_strategy="sparse",
            capabilities=(
                CapabilityConfiguration(
                    capability="sparse",
                    status="available",
                    configuration_id=INDEX_ID,
                    index_identity=index_identity,
                    expected_index_identity=index_identity,
                ),
                CapabilityConfiguration(
                    capability="context_selection",
                    status="available",
                    configuration_id="aion-017e-demo-context-v1",
                ),
            ),
            permitted_corrective_capabilities=("sparse", "context_selection"),
            resource_limits=RetrievalResourceLimits(
                retrieval_operations=2,
                corrective_iterations=1,
                cumulative_candidate_depth=100,
                context_characters=1000,
            ),
        )
        plan = ExecutableResearchPlan(
            plan_id="aion-017e-demo-plan",
            objective="Retrieve and register an authenticated selected passage.",
            steps=(
                ExecutableStep(
                    step_id="adaptive",
                    action="adaptive_retrieve",
                    description="Run the bounded controller and request selected context.",
                    inputs=AdaptiveCorpusRetrievalInputs(
                        request=request,
                        context_expansion=ContextExpansionConfig(strategy="child_only"),
                        context_selection=ContextSelectionConfig(
                            policy="child_preserving",
                            budget=1000,
                            candidate_depth=5,
                            budget_unit="serialized_characters",
                        ),
                        select_context_for_handoff=True,
                    ),
                    expected_output_type="adaptive_retrieval_result",
                ),
                ExecutableStep(
                    step_id="register",
                    action="register_retrieval_evidence",
                    description="Authenticate and register only selected context.",
                    inputs=RetrievalEvidenceInputs(
                        candidate_ids=(
                            OutputReference(
                                step_id="adaptive",
                                output_type="adaptive_retrieval_result",
                                selection="selected_context",
                            ),
                        )
                    ),
                    dependencies=("adaptive",),
                    expected_output_type="registered_evidence_ids",
                ),
            ),
        )
        try:
            with ProductionResearchRuntime(
                run_id="aion-017e-demo", corpus_store=store
            ) as runtime:
                result = runtime.execute(plan)
                output = runtime.last_action_outputs["adaptive"]
                print("plan status:", result.execution.status)
                print("adaptive terminal outcome:", output.terminal_outcome)
                print("requirement completeness:", output.requirement_completeness)
                print("sufficiency assessment:", output.sufficiency_decision)
                print(
                    "adaptive action statuses:",
                    [
                        item["status"]
                        for item in output.adaptive_action_trace
                        if "status" in item
                    ],
                )
                print(
                    "effective configuration:", output.effective_configuration_identity
                )
                print(
                    "resource observations:", output.resources.model_dump(mode="json")
                )
                print(
                    "registered evidence:",
                    tuple(item.evidence_id for item in result.evidence_ledger.evidence),
                )
                print(
                    "selected evidence presented_to_model:",
                    [
                        item.presented_to_model
                        for item in result.evidence_ledger.evidence
                    ],
                )
                print("limitations:", result.execution.limitations)
        finally:
            store.close()


if __name__ == "__main__":
    main()
