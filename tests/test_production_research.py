from datetime import UTC, datetime

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from aion.claim_generation import (
    ClaimProposal,
    EvidenceLinkProposal,
)
from aion.production_research import ProductionResearchRuntime
from aion.research_plans import (
    AccuracyInputs,
    ClaimInputs,
    ExecutableResearchPlan,
    ExecutableStep,
    ListSectionInputs,
    MeanInputs,
    OutputReference,
    ReadSectionInputs,
    SearchInputs,
    SourceInputs,
)
from aion.retrieval.document_extraction import DocumentExtractionResult
from aion.retrieval.document_fetch import DocumentPayload
from aion.retrieval.documents import (
    ContentSection,
    InspectedSource,
    SourceLocation,
    SourceReference,
)
from aion.retrieval.schemas import SearchRequest, SearchResponse, SearchResult


class FakeProvider:
    def __init__(self, provider):
        self.provider = provider
        self.requests = []

    def search(self, request: SearchRequest):
        self.requests.append(request)
        result = SearchResult(
            provider=self.provider,
            source_id="42" if self.provider == "wikipedia" else "W42",
            title="Synthetic source",
            source_url="https://example.org/source",
            excerpt="Synthetic finding for deterministic tests.",
            excerpt_type="search_snippet",
        )
        return SearchResponse(
            provider=self.provider,
            query=request.query,
            requested_limit=request.limit,
            results=(result,),
        )


class FakeInspector:
    def __init__(self, provider):
        self.provider = provider
        self.requests = 0

    def inspect(self, source):
        self.requests += 1
        return InspectedSource(
            source=source,
            retrieval_method="provider_metadata",
            content_availability="partial_document_content",
            sections=(
                ContentSection(
                    section_id="intro",
                    section_type="article_section",
                    heading="Introduction",
                    text="Synthetic process text supports a bounded passage.",
                ),
            ),
            provider_request_count=1,
            http_statuses=(200,),
            document_content_complete=False,
            limitations=("Synthetic fixture; no external source was contacted.",),
        )


class FakeFetch:
    def close(self):
        self.closed = True


class PdfInspector(FakeInspector):
    def inspect(self, source):
        self.requests += 1
        return InspectedSource(
            source=source,
            retrieval_method="provider_inspection",
            content_availability="abstract_available",
            sections=(
                ContentSection(
                    section_id="abstract",
                    section_type="abstract",
                    text="Synthetic abstract.",
                ),
            ),
            locations=(
                SourceLocation(
                    url="https://example.org/work.pdf",
                    location_type="repository_copy",
                    expected_format="pdf",
                    access_status="provider_reported_open",
                    version="submitted_manuscript",
                    provenance="test fixture",
                ),
            ),
            provider_request_count=1,
            http_statuses=(200,),
        )


class PdfFetch:
    last_request_count = 1
    last_request_http_statuses = (200,)

    def fetch(self, location):
        body = b"%PDF-1.4 fixture"
        return DocumentPayload(
            requested_url=location.url,
            final_url=location.url,
            observed_media_type="application/pdf",
            detected_format="pdf",
            body=body,
            byte_count=len(body),
            retrieved_at=datetime.now(UTC),
            response_status=200,
            redirect_count=0,
            request_http_statuses=(200,),
            request_latencies_ms=(0.1,),
            source_location=location,
        )


def pdf_extract(payload):
    section = ContentSection(
        section_id="document_text-0001",
        section_type="document_text",
        text="Synthetic PDF page states a proposed method.",
        page_start=1,
        page_end=1,
        source_location_url=payload.final_url,
    )
    return DocumentExtractionResult(
        document_format="pdf",
        sections=(section,),
        content_availability="partial_document_content",
        page_count=1,
        pages_processed=1,
        extracted_character_count=len(section.text),
        retained_character_count=len(section.text),
    )


def step(step_id, action, inputs, output, dependencies=()):
    return ExecutableStep(
        step_id=step_id,
        action=action,
        description=f"Run {action}",
        inputs=inputs,
        dependencies=dependencies,
        expected_output_type=output,
    )


def test_numeric_production_handler_uses_real_calculation_without_model():
    plan = ExecutableResearchPlan(
        plan_id="numeric",
        objective="Compute synthetic mean.",
        steps=(
            step(
                "mean",
                "calculate_mean",
                MeanInputs(values=(70, 80, 90)),
                "numerical_result",
            ),
        ),
    )
    with runtime() as rt:
        result = rt.execute(plan)
        assert result.execution.step_results[0].status == "completed"
        assert result.execution.output_summaries[0].numerical_value == 80
        assert result.execution.resources.model_invocations == 0
        assert rt.ledger.list_evidence() == ()


def test_accuracy_production_handler_uses_existing_validated_tool():
    plan = ExecutableResearchPlan(
        plan_id="accuracy",
        objective="Calculate synthetic accuracy.",
        steps=(
            step(
                "accuracy",
                "calculate_accuracy",
                AccuracyInputs(correct_predictions=92, total_predictions=100),
                "numerical_result",
            ),
        ),
    )
    with runtime() as rt:
        result = rt.execute(plan)
        assert result.execution.output_summaries[0].numerical_value == 92
        assert result.execution.resources.model_invocations == 0


def test_search_inspect_inventory_and_read_register_exact_application_evidence():
    plan = ExecutableResearchPlan(
        plan_id="read-plan",
        objective="Read a synthetic discovered source.",
        steps=(
            step(
                "search",
                "search_general_information",
                SearchInputs(query="process mining"),
                "candidate_sources",
            ),
            step(
                "inspect",
                "inspect_source",
                SourceInputs(
                    source_id=OutputReference(
                        step_id="search",
                        output_type="candidate_sources",
                        selection="first_result",
                    )
                ),
                "inspected_source",
                ("search",),
            ),
            step(
                "list",
                "list_source_sections",
                ListSectionInputs(
                    source_id=OutputReference(
                        step_id="inspect",
                        output_type="inspected_source",
                        selection="first_result",
                    )
                ),
                "section_inventory",
                ("inspect",),
            ),
            step(
                "read",
                "read_source_sections",
                ReadSectionInputs(
                    source_id=OutputReference(
                        step_id="inspect",
                        output_type="inspected_source",
                        selection="first_result",
                    ),
                    section_ids=OutputReference(
                        step_id="list",
                        output_type="section_inventory",
                        selection="first_result",
                    ),
                    max_characters=1000,
                ),
                "returned_passages",
                ("inspect", "list"),
            ),
        ),
    )
    with runtime() as rt:
        result = rt.execute(plan)
        assert result.execution.status == "completed"
        assert result.execution.dispatch_order == ("search", "inspect", "list", "read")
        assert len(rt.ledger.list_evidence()) == 1
        record = rt.ledger.list_evidence()[0]
        assert record.text == "Synthetic process text supports a bounded passage."
        observations = rt.ledger.acquisitions_for_evidence(record.evidence_id)
        assert len(observations) == 1
        assert observations[0].acquisition_method == "application_section"
        assert observations[0].delivery_status == "not_applicable"
        assert observations[0].tool_call_id is None
        assert result.workspace_summary["run_id"] == result.run_id
        assert result.evidence_ledger.run_id == result.run_id
        assert result.workspace_summary["counters"]["tool_calls"] == 0
        assert result.workspace_summary["counters"]["model_facing_tool_characters"] == 0


def test_separate_runtime_instances_have_independent_workspace_and_ledger():
    first, second = runtime("run-one"), runtime("run-two")
    try:
        assert first.workspace is not second.workspace
        assert first.ledger is not second.ledger
        assert first.workspace.run_id == first.ledger.run_id == "run-one"
        assert second.workspace.run_id == second.ledger.run_id == "run-two"
    finally:
        first.close()
        second.close()


def test_runtime_is_single_use_and_keeps_original_plan_unchanged():
    plan = ExecutableResearchPlan(
        plan_id="immutable",
        objective="One numerical action.",
        steps=(
            step(
                "mean",
                "calculate_mean",
                MeanInputs(values=(1, 2, 3)),
                "numerical_result",
            ),
        ),
    )
    original = plan.model_dump(mode="json")
    with runtime() as rt:
        rt.execute(plan)
        assert plan.model_dump(mode="json") == original
        try:
            rt.execute(plan)
        except RuntimeError as exc:
            assert "only one plan" in str(exc)
        else:
            raise AssertionError("runtime must reject a second plan execution")


class FakeClaimModel:
    def with_structured_output(self, schema, **kwargs):
        def output(inputs):
            import json

            prompt_text = inputs.messages[-1].content
            context = json.loads(prompt_text.split("\n", 1)[1])
            evidence_id = context["evidence_passages"][0]["evidence_id"]
            result = schema(
                claims=(
                    ClaimProposal(
                        statement="The registered synthetic passage is available.",
                        relationships=(
                            EvidenceLinkProposal(
                                evidence_id=evidence_id,
                                relationship="supports",
                                rationale="The fixture exposes this exact passage.",
                            ),
                        ),
                    ),
                ),
                insufficient_evidence=False,
            )
            return {
                "parsed": result,
                "parsing_error": None,
                "raw": AIMessage(content="structured fixture"),
            }

        return RunnableLambda(output)


def test_claim_handler_registers_structured_proposal_from_registered_read():
    plan = ExecutableResearchPlan(
        plan_id="claim-plan",
        objective="Claim about the fixture.",
        steps=(
            step(
                "search",
                "search_general_information",
                SearchInputs(query="process mining"),
                "candidate_sources",
            ),
            step(
                "inspect",
                "inspect_source",
                SourceInputs(
                    source_id=OutputReference(
                        step_id="search",
                        output_type="candidate_sources",
                        selection="first_result",
                    )
                ),
                "inspected_source",
                ("search",),
            ),
            step(
                "list",
                "list_source_sections",
                ListSectionInputs(
                    source_id=OutputReference(
                        step_id="inspect",
                        output_type="inspected_source",
                        selection="first_result",
                    )
                ),
                "section_inventory",
                ("inspect",),
            ),
            step(
                "read",
                "read_source_sections",
                ReadSectionInputs(
                    source_id=OutputReference(
                        step_id="inspect",
                        output_type="inspected_source",
                        selection="first_result",
                    ),
                    section_ids=OutputReference(
                        step_id="list",
                        output_type="section_inventory",
                        selection="first_result",
                    ),
                ),
                "returned_passages",
                ("inspect", "list"),
            ),
            step(
                "claims",
                "generate_structured_claims",
                ClaimInputs(
                    research_question="What fixture passage is present?",
                    evidence_ids=OutputReference(
                        step_id="read",
                        output_type="registered_evidence_ids",
                        selection="all",
                    ),
                ),
                "claim_generation_result",
                ("read",),
            ),
        ),
    )
    with runtime(claim_model=FakeClaimModel()) as rt:
        result = rt.execute(plan)
        assert result.execution.status == "completed"
        assert len(rt.ledger.list_claims()) == 1
        assert len(rt.ledger.list_relationships()) == 1
        assert rt.ledger.list_relationships()[0].assessment_status == "unassessed"
        assert result.claim_generation_outcomes[0]["status"] == "registered"


def test_document_extraction_is_not_evidence_until_page_read():
    source = SourceReference(
        provider="openalex",
        provider_source_id="W900",
        title="Synthetic work",
        canonical_url="https://openalex.org/W900",
    )
    seed = ((source, "explicit synthetic test seed"),)
    plan_without_read = ExecutableResearchPlan(
        plan_id="extract-only",
        objective="Extract but do not read.",
        steps=(
            step(
                "inspect",
                "inspect_source",
                SourceInputs(source_id="openalex:W900"),
                "inspected_source",
            ),
            step(
                "retrieve",
                "retrieve_document",
                SourceInputs(
                    source_id=OutputReference(
                        step_id="inspect",
                        output_type="inspected_source",
                        selection="first_result",
                    )
                ),
                "extracted_document",
                ("inspect",),
            ),
        ),
    )
    with ProductionResearchRuntime(
        run_id="pdf-extract",
        wikipedia_provider=FakeProvider("wikipedia"),
        scholarly_provider=FakeProvider("openalex"),
        wikipedia_inspector=FakeInspector("wikipedia"),
        openalex_inspector=PdfInspector("openalex"),
        document_fetcher=PdfFetch(),
        pdf_extractor=pdf_extract,
        seeded_sources=seed,
    ) as rt:
        extracted = rt.execute(plan_without_read)
        assert extracted.execution.status == "completed"
        assert extracted.execution.output_summaries[-1].page_count == 1
        assert rt.ledger.list_evidence() == ()

    plan_with_read = ExecutableResearchPlan(
        plan_id="page-read",
        objective="Read a PDF page.",
        steps=(
            step(
                "inspect",
                "inspect_source",
                SourceInputs(source_id="openalex:W900"),
                "inspected_source",
            ),
            step(
                "retrieve",
                "retrieve_document",
                SourceInputs(
                    source_id=OutputReference(
                        step_id="inspect",
                        output_type="inspected_source",
                        selection="first_result",
                    )
                ),
                "extracted_document",
                ("inspect",),
            ),
            step(
                "inventory",
                "list_source_sections",
                ListSectionInputs(
                    source_id=OutputReference(
                        step_id="retrieve",
                        output_type="extracted_document",
                        selection="first_result",
                    ),
                    offset=1,
                ),
                "section_inventory",
                ("retrieve",),
            ),
            step(
                "read",
                "read_source_sections",
                ReadSectionInputs(
                    source_id=OutputReference(
                        step_id="retrieve",
                        output_type="extracted_document",
                        selection="first_result",
                    ),
                    section_ids=OutputReference(
                        step_id="inventory",
                        output_type="section_inventory",
                        selection="first_result",
                    ),
                ),
                "returned_passages",
                ("retrieve", "inventory"),
            ),
        ),
    )
    with ProductionResearchRuntime(
        run_id="pdf-read",
        wikipedia_provider=FakeProvider("wikipedia"),
        scholarly_provider=FakeProvider("openalex"),
        wikipedia_inspector=PdfInspector("openalex"),
        openalex_inspector=PdfInspector("openalex"),
        document_fetcher=PdfFetch(),
        pdf_extractor=pdf_extract,
        seeded_sources=seed,
    ) as rt:
        result = rt.execute(plan_with_read)
        record = rt.ledger.list_evidence()[0]
        assert result.execution.status == "completed"
        assert record.passage.section_type == "document_text"
        assert record.passage.page_number == 1
        assert record.passage.content_version_kind == "reported_document_version"
        assert record.acquisition_method == "application_section"


def runtime(run_id="test-run", claim_model=None):
    return ProductionResearchRuntime(
        run_id=run_id,
        wikipedia_provider=FakeProvider("wikipedia"),
        scholarly_provider=FakeProvider("openalex"),
        wikipedia_inspector=FakeInspector("wikipedia"),
        openalex_inspector=FakeInspector("openalex"),
        document_fetcher=FakeFetch(),
        claim_model=claim_model,
    )
