import json
from datetime import UTC, datetime

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from aion.claim_generation import ClaimProposal, EvidenceLinkProposal
from aion.production_research import ProductionResearchRuntime
from aion.progressive_research import (
    ProgressiveDecision,
    ProgressiveResearchRuntime,
    _decision_tools,
    derive_requirements,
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
from aion.schemas import QuestionAnalysis


def test_progressive_classification_read_timeout_is_structured_and_uncertain():
    def fail(_):
        raise httpx.ReadTimeout("synthetic transport timeout")

    runtime = ProgressiveResearchRuntime(
        classification_chain=RunnableLambda(fail),
        decision_chain=RunnableLambda(lambda _: pytest.fail("decision must not run")),
        run_id="classification-read-timeout",
        model_execution_kind="simulated",
    )
    try:
        result = runtime.invoke("Synthetic question")
    finally:
        runtime.close()

    calls = [
        row for row in result.invocation_records if row["purpose"] == "classification"
    ]
    assert len(calls) == 1
    assert calls[0]["status"] == "transport_timeout"
    assert calls[0]["error_type"] == "ReadTimeout"
    assert calls[0]["server_execution_status"] == "unknown"
    assert calls[0]["input_tokens"] is None


def test_progressive_action_selection_read_timeout_is_structured():
    def fail(_):
        raise httpx.ReadTimeout("synthetic action-selection timeout")

    runtime = ProgressiveResearchRuntime(
        classification_chain=RunnableLambda(
            lambda _: {"parsed": make_analysis("Synthetic question", evidence=True)}
        ),
        decision_chain=RunnableLambda(fail),
        run_id="decision-read-timeout",
        model_execution_kind="simulated",
    )
    try:
        result = runtime.invoke("Synthetic question")
    finally:
        runtime.close()

    records = result.invocation_records
    assert [row["purpose"] for row in records] == [
        "classification",
        "initial_action_selection",
    ]
    assert records[-1]["status"] == "transport_timeout"
    assert records[-1]["error_type"] == "ReadTimeout"
    assert records[-1]["server_execution_status"] == "unknown"
    assert result.resources.model_invocations == 2


def test_action_tools_have_required_action_specific_arguments():
    tools = _decision_tools(["calculate_mean", "search_general_information"])
    schemas = {tool.name: tool.args_schema.model_json_schema() for tool in tools}
    assert set(schemas) == {"calculate_mean", "search_general_information"}
    assert schemas["calculate_mean"]["required"] == ["values"]
    assert schemas["search_general_information"]["required"] == ["query"]
    assert "query" not in schemas["calculate_mean"]["properties"]
    assert "values" not in schemas["search_general_information"]["properties"]


def test_action_tools_only_expose_currently_available_actions():
    tools = _decision_tools(["select_source"])
    assert [tool.name for tool in tools] == ["select_source"]
    assert tools[0].args_schema.model_json_schema()["required"] == ["alias"]


class Provider:
    def __init__(self, name):
        self.name = name
        self.provider = name
        self.requests = []

    def search(self, request: SearchRequest):
        self.requests.append(request)
        result = SearchResult(
            provider=self.name,
            source_id="W42" if self.name == "openalex" else "42",
            title="Synthetic topic source",
            source_url=(
                "https://openalex.org/W42"
                if self.name == "openalex"
                else "https://en.wikipedia.org/wiki/Synthetic_topic"
            ),
            excerpt="Synthetic summary.",
            excerpt_type="search_snippet",
        )
        return SearchResponse(
            provider=self.name,
            query=request.query,
            requested_limit=request.limit,
            results=(result,),
        )


class Inspector:
    def __init__(self, name):
        self.name = name
        self.provider = name

    def inspect(self, source):
        return InspectedSource(
            source=source,
            retrieval_method="provider_inspection",
            content_availability="partial_document_content",
            sections=(
                ContentSection(
                    section_id="intro",
                    section_type="article_section",
                    heading="Introduction",
                    text="Synthetic process mining passage for offline tests.",
                ),
            ),
            document_content_complete=False,
            limitations=("Synthetic fixture; no network request.",),
        )


class FakeClaimModel:
    def with_structured_output(self, schema, **kwargs):
        def output(inputs):
            import json

            message = inputs.messages[-1].content
            context = json.loads(message.split("\n", 1)[1])
            evidence_id = context["evidence_passages"][0]["evidence_id"]
            parsed = schema(
                claims=(
                    ClaimProposal(
                        statement="The synthetic passage describes process mining.",
                        relationships=(
                            EvidenceLinkProposal(
                                evidence_id=evidence_id,
                                relationship="supports",
                                rationale="The fixture passage states this directly.",
                            ),
                        ),
                    ),
                ),
                insufficient_evidence=False,
            )
            return {
                "parsed": parsed,
                "parsing_error": None,
                "raw": AIMessage(content="synthetic structured claim"),
            }

        return RunnableLambda(output)


class PdfInspector(Inspector):
    def inspect(self, source):
        return InspectedSource(
            source=source,
            retrieval_method="provider_inspection",
            content_availability="abstract_available",
            sections=(
                ContentSection(
                    section_id="abstract",
                    section_type="abstract",
                    text="Synthetic abstract; not the requested page evidence.",
                ),
            ),
            locations=(
                SourceLocation(
                    url="https://example.org/manuscript.pdf",
                    location_type="repository_copy",
                    expected_format="pdf",
                    access_status="provider_reported_open",
                    version="submitted_manuscript",
                    provenance="synthetic fixture",
                ),
            ),
        )


class PdfFetcher:
    def fetch(self, location):
        body = b"%PDF-1.4 synthetic fixture"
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


def pdf_extractor(payload):
    section = ContentSection(
        section_id="pdf-page-0001",
        section_type="document_text",
        text="Synthetic PDF page describes a proposed process model method.",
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


def make_analysis(question, *, evidence=False, intent="investigation"):
    return QuestionAnalysis(
        topic="process mining",
        intent=intent,
        complexity="high" if evidence else "low",
        requires_external_evidence=evidence,
        rationale="Scripted test classification.",
    )


def make_runtime(
    question,
    decisions,
    *,
    analysis=None,
    run_id="progress-test",
    claim_model=None,
):
    decision_iter = iter(decisions)
    seen_contexts = []

    def choose(inputs):
        context = json.loads(inputs["state"])
        seen_contexts.append(context)
        action, kwargs = next(decision_iter)
        parsed = ProgressiveDecision(action=action, **kwargs)
        return {"parsed": parsed, "raw": AIMessage(content=parsed.model_dump_json())}

    base = ProductionResearchRuntime(
        run_id=run_id,
        wikipedia_provider=Provider("wikipedia"),
        scholarly_provider=Provider("openalex"),
        wikipedia_inspector=Inspector("wikipedia"),
        openalex_inspector=Inspector("openalex"),
        claim_model=claim_model,
    )
    runtime = ProgressiveResearchRuntime(
        run_id=run_id,
        production_runtime=base,
        classification_chain=RunnableLambda(
            lambda _: {"parsed": analysis or make_analysis(question, evidence=True)}
        ),
        decision_chain=RunnableLambda(choose),
    )
    runtime.seen_contexts = seen_contexts
    return runtime


def test_pdf_extraction_does_not_satisfy_page_read_until_alias_is_read():
    source = SourceReference(
        provider="openalex",
        provider_source_id="W900",
        title="Synthetic page-reading work",
        canonical_url="https://openalex.org/W900",
    )
    question = "Inspect the supplied publication, retrieve its PDF, list page sections and read one actual PDF page."
    decisions = iter(
        [("select_source", {"alias": "S1"}), ("select_section", {"alias": "P2"})]
    )
    base = ProductionResearchRuntime(
        run_id="pdf-progress",
        scholarly_provider=Provider("openalex"),
        wikipedia_provider=Provider("wikipedia"),
        openalex_inspector=PdfInspector("openalex"),
        wikipedia_inspector=Inspector("wikipedia"),
        document_fetcher=PdfFetcher(),
        pdf_extractor=pdf_extractor,
        seeded_sources=((source, "synthetic test seed"),),
    )
    runtime = ProgressiveResearchRuntime(
        run_id="pdf-progress",
        production_runtime=base,
        classification_chain=RunnableLambda(
            lambda _: {"parsed": make_analysis(question, evidence=True)}
        ),
        decision_chain=RunnableLambda(
            lambda _: {
                "parsed": ProgressiveDecision(
                    action=(choice := next(decisions))[0], **choice[1]
                )
            }
        ),
    )
    with runtime:
        result = runtime.invoke(question)
    assert result.resources.action_dispatches == 4, result.model_dump_json(indent=2)
    assert result.evidence_ledger.evidence[0].passage.page_number == 1
    assert result.evidence_ledger.evidence[0].passage.section_type == "document_text"
    assert any(event.stage == "section_read" for event in result.events)
    assert next(r for r in result.requirements if r.operation == "read_page").satisfied


def test_direct_conceptual_route_uses_no_research_actions():
    question = "What is overfitting?"
    base = ProductionResearchRuntime(
        run_id="direct-progress",
        wikipedia_provider=Provider("wikipedia"),
        scholarly_provider=Provider("openalex"),
        wikipedia_inspector=Inspector("wikipedia"),
        openalex_inspector=Inspector("openalex"),
    )
    runtime = ProgressiveResearchRuntime(
        run_id="direct-progress",
        production_runtime=base,
        classification_chain=RunnableLambda(
            lambda _: {
                "parsed": make_analysis(question, evidence=False, intent="explanation")
            }
        ),
        decision_chain=RunnableLambda(lambda _: pytest.fail("no decision expected")),
        direct_chain=RunnableLambda(lambda _: AIMessage(content="A concise answer.")),
    )
    with runtime:
        result = runtime.invoke(question)
    assert result.status == "direct_completed"
    assert result.direct_answer == "A concise answer."
    assert result.resources.action_dispatches == 0
    assert result.resources.decision_invocations == 0


def test_independent_branches_share_workspace_and_register_both_passages():
    question = "Search Wikipedia and scholarly literature, inspect one source from each, and read content from both branches."
    runtime = make_runtime(
        question,
        [
            ("search_general_information", {"query": "process mining"}),
            ("search_scholarly_literature", {"query": "process mining"}),
            ("select_source", {"alias": "S1"}),
            ("select_section", {"alias": "P1"}),
            ("select_source", {"alias": "S2"}),
            ("select_section", {"alias": "P2"}),
        ],
    )
    with runtime:
        result = runtime.invoke(question)
    assert result.status == "requirements_completed"
    assert len(result.evidence_ledger.evidence) == 2
    assert {item.passage.source_id for item in result.evidence_ledger.evidence} == {
        "wikipedia:42",
        "openalex:W42",
    }
    assert result.source_workspace_summary["run_id"] == result.run_id


def test_structured_claim_generation_uses_registered_evidence_aliases():
    question = "Search Wikipedia for process mining, read an introductory section and generate structured claims from the registered evidence."
    runtime = make_runtime(
        question,
        [
            ("search_general_information", {"query": "process mining"}),
            ("select_source", {"alias": "S1"}),
            ("select_section", {"alias": "P1"}),
            ("generate_structured_claims", {"evidence_aliases": ["E1"]}),
        ],
        claim_model=FakeClaimModel(),
    )
    with runtime:
        result = runtime.invoke(question)
    assert len(result.evidence_ledger.evidence) == 1
    assert len(result.evidence_ledger.claims) == 1
    assert len(result.evidence_ledger.relationships) == 1
    assert result.evidence_ledger.relationships[0].assessment_status == "unassessed"
    assert result.resources.model_invocations == 6


def test_model_and_action_budgets_stop_without_over_dispatch():
    question = "Calculate the mean of 1, 2 and 3."
    runtime = make_runtime(
        question,
        [],
        analysis=make_analysis(question, evidence=False, intent="calculation"),
    )
    runtime.max_model_invocations = 1
    with runtime:
        result = runtime.invoke(question)
    assert result.status == "budget_exhausted"
    assert result.resources.model_invocations == 1
    assert result.resources.action_dispatches == 0


def test_requirement_derivation_keeps_unsupported_work_explicit():
    question = "Conduct a statistically valid meta-analysis with independently verified results."
    requirements = derive_requirements(question, make_analysis(question, evidence=True))
    unsupported = [item.operation for item in requirements if not item.supported]
    assert unsupported == ["statistical_meta_analysis", "independent_verification"]
    assert all(
        item.origin == "unsupported" for item in requirements if not item.supported
    )


def test_dependent_numerical_actions_consume_previous_result_alias():
    question = "Calculate the mean of 70, 80 and 90, then calculate percentage change from that returned mean to 92%."
    runtime = make_runtime(
        question,
        [
            ("calculate_mean", {"values": [70, 80, 90]}),
            ("calculate_percentage_change", {"alias": "N1", "new_value": 92}),
        ],
        analysis=make_analysis(question, evidence=False, intent="calculation"),
    )
    with runtime:
        result = runtime.invoke(question)
    numerical = [event for event in result.events if event.stage == "numeric_result"]
    assert [event.detail.split(";")[0] for event in numerical] == [
        "Deterministic result 80.0",
        "Deterministic result 15.0",
    ]
    assert "N1" in numerical[1].detail
    assert result.resources.action_dispatches == 2
    assert result.resources.model_invocations == 3  # classification + two choices
    assert result.status == "requirements_completed"


def test_wikipedia_search_inspection_inventory_and_read_register_evidence():
    question = "Investigate what process mining is using Wikipedia. Search for a relevant article, inspect it, and read an introductory section."
    runtime = make_runtime(
        question,
        [
            ("search_general_information", {"query": "process mining"}),
            ("select_source", {"alias": "S1"}),
            ("select_section", {"alias": "P1"}),
        ],
    )
    with runtime:
        result = runtime.invoke(question)
    assert result.status == "requirements_completed"
    assert result.resources.action_dispatches == 4  # search, inspect, inventory, read
    assert len(result.evidence_ledger.evidence) == 1
    passage = result.evidence_ledger.evidence[0].passage
    assert passage.source_id == "wikipedia:42"
    assert passage.section_id == "intro"
    assert (
        result.evidence_ledger.evidence[0].acquisition_method == "application_section"
    )
    assert result.evidence_ledger.acquisitions[0].delivery_status == "not_applicable"
    model_source_view = runtime.seen_contexts[1]["sources"]
    assert "wikipedia:42" not in json.dumps(model_source_view)
    assert result.scientific_validity == "not_assessed"


def test_unknown_source_alias_is_rejected_without_action_dispatch():
    question = "Search Wikipedia and inspect the source."
    runtime = make_runtime(
        question,
        [
            ("search_general_information", {"query": "test"}),
            ("select_source", {"alias": "S999"}),
        ],
    )
    with runtime:
        result = runtime.invoke(question)
    assert result.status == "invalid_decision"
    assert result.resources.action_dispatches == 1
    assert any("Unknown or stale source alias" in item for item in result.limitations)


def test_premature_complete_is_rejected_and_never_reported_completed():
    question = "Search Wikipedia for process mining and read an introductory section."
    runtime = make_runtime(
        question,
        [("complete", {})],
    )
    with runtime:
        result = runtime.invoke(question)
    assert result.status == "partial"
    assert result.resources.action_dispatches == 0
    assert any("Premature completion" in item for item in result.limitations)


def test_empty_search_terminates_as_content_unavailable():
    question = "Search Wikipedia and read an introductory section about process mining."
    base = ProductionResearchRuntime(
        run_id="empty-search",
        wikipedia_provider=type(
            "EmptyProvider",
            (),
            {
                "provider": "wikipedia",
                "search": lambda self, request: SearchResponse(
                    provider="wikipedia",
                    query=request.query,
                    requested_limit=request.limit,
                    results=(),
                ),
            },
        )(),
        scholarly_provider=Provider("openalex"),
        wikipedia_inspector=Inspector("wikipedia"),
        openalex_inspector=Inspector("openalex"),
    )
    decisions = iter([("search_general_information", {"query": "process mining"})])
    runtime = ProgressiveResearchRuntime(
        run_id="empty-search",
        production_runtime=base,
        classification_chain=RunnableLambda(
            lambda _: {"parsed": make_analysis(question, evidence=True)}
        ),
        decision_chain=RunnableLambda(
            lambda _: {
                "parsed": ProgressiveDecision(
                    action=next(decisions)[0], query="process mining"
                )
            }
        ),
    )
    with runtime:
        result = runtime.invoke(question)
    assert result.status == "content_unavailable"
    assert not result.evidence_ledger.evidence
    assert result.resources.action_dispatches == 1


def test_seeded_pdf_requirement_does_not_invent_search_or_page_ids():
    from aion.retrieval.documents import SourceReference

    source = SourceReference(
        provider="openalex",
        provider_source_id="W900",
        title="Synthetic seeded publication",
        canonical_url="https://openalex.org/W900",
    )
    question = "Inspect the supplied publication, retrieve its PDF, list page sections and read one actual PDF page."
    result = derive_requirements(
        question,
        make_analysis(question, evidence=True),
        has_seeded_source=True,
    )
    assert [item.operation for item in result].count("search") == 0
    assert any(item.operation == "read_page" for item in result)
    assert source.provider_source_id == "W900"
