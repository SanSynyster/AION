from datetime import UTC, datetime

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from aion.claim_generation import (
    ClaimGenerationResult,
    ClaimProposal,
    EvidenceLinkProposal,
)
from aion.evidence import make_evidence_record
from aion.evidence_agent import assess_ledger_structure, build_evidence_agent
from aion.evidence_ledger import EvidenceLedger
from aion.research_agent import SeededSource
from aion.retrieval import (
    ContentSection,
    InspectedSource,
    SearchResponse,
    SearchResult,
    SourceLocation,
    SourceReference,
)
from aion.retrieval.document_extraction import DocumentExtractionResult, extract_pdf
from aion.retrieval.document_fetch import DocumentPayload
from aion.retrieval.workspace import SourceWorkspace


def ref(provider="wikipedia", source_id="42"):
    return SourceReference(
        provider=provider,
        provider_source_id=source_id,
        title="Synthetic source",
        canonical_url=f"https://example.invalid/{provider}/{source_id}",
        source_type="article",
        peer_review_status="unknown",
    )


def source(reference=None, sections=(), availability=None, locations=()):
    reference = reference or ref()
    if availability is None:
        availability = (
            "partial_document_content"
            if any(
                s.section_type in {"article_section", "document_text"} for s in sections
            )
            else "abstract_available"
            if any(s.section_type == "abstract" for s in sections)
            else "metadata_only"
        )
    return InspectedSource(
        source=reference,
        retrieval_method="provider_inspection",
        content_availability=availability,
        sections=tuple(sections),
        locations=tuple(locations),
        document_content_complete=False
        if availability == "partial_document_content"
        else None,
    )


def result(reference):
    return SearchResult(
        provider=reference.provider,
        source_id=reference.provider_source_id,
        title=reference.title,
        source_url=reference.canonical_url,
        source_type=reference.source_type,
        excerpt="Synthetic candidate excerpt.",
        excerpt_type="search_snippet",
    )


class Provider:
    def __init__(self, name, results=()):
        self.provider = name
        self.results = tuple(results)
        self.calls = []

    def search(self, request):
        self.calls.append(request)
        return SearchResponse(
            provider=self.provider,
            query=request.query,
            requested_limit=request.limit,
            results=self.results,
        )


class Inspector:
    def __init__(self, name, records=()):
        self.provider = name
        self.records = {r.source.provider_source_id: r for r in records}
        self.calls = []

    def inspect(self, reference):
        self.calls.append(reference)
        return self.records[reference.provider_source_id]


class ScriptedModel:
    def __init__(self, acquisition, proposal=None):
        self.acquisition = iter(acquisition)
        self.proposal = proposal
        self.calls = 0
        self.claim_calls = 0

    def bind_tools(self, _tools):
        def respond(_context):
            self.calls += 1
            return next(self.acquisition)

        return RunnableLambda(respond)

    def with_structured_output(self, schema, *, method, include_raw):
        assert schema is ClaimGenerationResult
        assert method == "json_schema" and include_raw is True

        def respond(_prompt):
            self.claim_calls += 1
            return {
                "raw": AIMessage(content="proposal"),
                "parsed": self.proposal.model_dump(),
                "parsing_error": None,
            }

        return RunnableLambda(respond)


def call(name, args, call_id):
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def runtime(
    model, *, inspected=None, wiki_results=(), fetcher=None, pdf_extractor=None
):
    reference = inspected.source if inspected else None
    return build_evidence_agent(
        model,
        wikipedia_provider=Provider("wikipedia", wiki_results),
        scholarly_provider=Provider("openalex"),
        wikipedia_inspector=Inspector(
            "wikipedia",
            [inspected] if inspected and reference.provider == "wikipedia" else [],
        ),
        openalex_inspector=Inspector(
            "openalex",
            [inspected] if inspected and reference.provider == "openalex" else [],
        ),
        document_fetcher=fetcher,
        pdf_extractor=pdf_extractor or extract_pdf,
    )


def seeded(ref_value, inspected):
    return SeededSource(ref_value, "synthetic deterministic test fixture")


def test_direct_answer_and_numerical_workflows_skip_claim_generation():
    direct_model = ScriptedModel([AIMessage(content="A direct answer.")])
    direct_runtime = runtime(direct_model)
    direct = direct_runtime.invoke("Explain a concept")
    assert direct.claim_generation_status == "skipped_no_evidence"
    assert direct.resources["claim_generation_invocations"] == 0
    assert direct.overall_status == "completed"

    measured_model = ScriptedModel(
        [
            AIMessage(
                content="Measured direct answer.",
                usage_metadata={
                    "input_tokens": 7,
                    "output_tokens": 3,
                    "total_tokens": 10,
                },
            )
        ]
    )
    measured = runtime(measured_model).invoke("Measured direct question")
    assert measured.resources["claim_generation_invocations"] == 0
    assert measured.resources["claim_generation_input_tokens"] == 0
    assert measured.resources["claim_generation_output_tokens"] == 0
    assert measured.resources["total_tokens"] == 10

    numeric_model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    call("calculate_mean", {"values": [12, 18, 24, 30]}, "mean-1")
                ],
            ),
            AIMessage(content="The mean is 21."),
        ]
    )
    numeric_runtime = runtime(numeric_model)
    numeric = numeric_runtime.invoke("Calculate the mean")
    assert numeric.acquisition_answer == "The mean is 21."
    assert numeric.claim_generation_status == "skipped_no_evidence"
    assert numeric_model.claim_calls == 0
    assert numeric.resources["acquisition_model_invocations"] == 2


def test_seeded_inspection_read_is_registered_and_claimed_with_delivery_provenance():
    reference = ref()
    section = ContentSection(
        section_id="intro",
        section_type="article_section",
        heading="Introduction",
        text="Synthetic article text describes the studied process.",
    )
    inspected = source(reference, [section])
    workspace = SourceWorkspace(run_id="expected-run")
    source_id = workspace.seed(reference, "fixture")
    record = make_evidence_record(inspected, section, 0, len(section.text))
    evidence_id = record.evidence_id
    proposal = ClaimGenerationResult(
        claims=(
            ClaimProposal(
                statement="The synthetic article describes the studied process.",
                relationships=(
                    EvidenceLinkProposal(
                        evidence_id=evidence_id,
                        relationship="supports",
                        rationale="The passage states this.",
                    ),
                ),
            ),
        ),
        insufficient_evidence=False,
    )
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    call("inspect_source", {"source_id": source_id}, "inspect-1")
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    call(
                        "read_source_sections",
                        {"source_id": source_id, "section_ids": ["intro"]},
                        "read-1",
                    )
                ],
            ),
            AIMessage(content="Read the intro."),
        ],
        proposal,
    )
    agent = runtime(model, inspected=inspected)
    outcome = agent.invoke(
        "Research the topic", seeded_sources=[seeded(reference, inspected)]
    )
    assert outcome.run_id == outcome.evidence_ledger.run_id
    assert outcome.claim_generation_status == "generated"
    assert len(outcome.evidence_ledger.evidence) == 1
    assert len(outcome.evidence_ledger.relationships) == 1
    assert outcome.evidence_ledger.relationships[0].assessment_status == "unassessed"
    assert {item.delivery_status for item in outcome.evidence_ledger.acquisitions} == {
        "unknown",
        "delivered",
    }
    read_trace = next(
        item
        for item in outcome.acquisition_trace
        if item.get("role") == "tool" and item.get("name") == "read_source_sections"
    )
    assert read_trace["artifact"]["registered_evidence_ids"] == [evidence_id]
    assert (
        read_trace["artifact"]["delivery_status"]
        == "included_in_successful_acquisition_invocation"
    )
    assert outcome.resources["acquisition_model_invocations"] == 3
    assert outcome.resources["claim_generation_invocations"] == 1
    assert model.claim_calls == 1
    assert type(outcome).model_validate_json(outcome.model_dump_json()) == outcome


def test_search_discovered_multi_section_and_repeated_reads_register_exact_spans():
    reference = ref("wikipedia", "77")
    sections = (
        ContentSection(
            section_id="intro",
            section_type="article_section",
            heading="Introduction",
            text="Synthetic introduction passage.",
        ),
        ContentSection(
            section_id="methods",
            section_type="article_section",
            heading="Methods",
            text="Synthetic methods passage.",
        ),
    )
    inspected = source(reference, sections)
    evidence_ids = tuple(
        make_evidence_record(inspected, section, 0, len(section.text)).evidence_id
        for section in sections
    )
    proposal = ClaimGenerationResult(
        claims=(
            ClaimProposal(
                statement="A synthetic statement from two passages.",
                relationships=tuple(
                    EvidenceLinkProposal(
                        evidence_id=evidence_id,
                        relationship="supports",
                        rationale="The respective synthetic passage states this.",
                    )
                    for evidence_id in evidence_ids
                ),
            ),
        ),
        insufficient_evidence=False,
    )
    candidate = result(reference)
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[call("search_wikipedia", {"query": "synthetic"}, "s")],
            ),
            AIMessage(
                content="",
                tool_calls=[call("inspect_source", {"source_id": "wikipedia:77"}, "i")],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    call(
                        "read_source_sections",
                        {
                            "source_id": "wikipedia:77",
                            "section_ids": ["intro", "methods"],
                        },
                        "r1",
                    )
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    call(
                        "read_source_sections",
                        {"source_id": "wikipedia:77", "section_ids": ["intro"]},
                        "r2",
                    )
                ],
            ),
            AIMessage(content="Both synthetic passages were read."),
        ],
        proposal,
    )
    outcome = runtime(model, inspected=inspected, wiki_results=(candidate,)).invoke(
        "Research the synthetic topic"
    )
    assert outcome.source_workspace_summary["sources"][0]["origin"] == "discovered"
    assert len(outcome.evidence_ledger.evidence) == 2
    assert len(outcome.evidence_ledger.relationships) == 2
    first_evidence_observations = outcome.evidence_ledger.acquisitions
    assert len(first_evidence_observations) == 6
    assert outcome.resources["admitted_tool_requests"] == 4


def test_tool_budget_exhaustion_after_read_leaves_delivery_unknown():
    reference = ref()
    section = ContentSection(
        section_id="abstract", section_type="abstract", text="Synthetic abstract."
    )
    inspected = source(reference, [section])
    seeded_source = seeded(reference, inspected)
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[call("inspect_source", {"source_id": "wikipedia:42"}, "i")],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    call(
                        "read_source_sections",
                        {"source_id": "wikipedia:42", "section_ids": ["abstract"]},
                        "r",
                    )
                ],
            ),
        ]
    )
    agent = runtime(model, inspected=inspected)
    result_value = agent.invoke(
        "Read it", seeded_sources=[seeded_source], max_acquisition_model_calls=2
    )
    assert result_value.acquisition_status == "model_limit"
    assert result_value.claim_generation_status == "skipped_acquisition_incomplete"
    assert result_value.resources["claim_generation_invocations"] == 0
    assert result_value.evidence_ledger.evidence
    assert {
        item.delivery_status for item in result_value.evidence_ledger.acquisitions
    } == {"unknown"}
    assert result_value.overall_status == "partial_acquisition"


def test_document_retrieval_without_read_and_section_inventory_do_not_register_evidence():
    reference = ref("openalex", "W1")
    section = ContentSection(
        section_id="page-1",
        section_type="document_text",
        text="Synthetic PDF text.",
        page_start=1,
        page_end=1,
    )
    inspected = source(reference, [section])
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[call("inspect_source", {"source_id": "openalex:W1"}, "i")],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    call("list_source_sections", {"source_id": "openalex:W1"}, "l")
                ],
            ),
            AIMessage(content="The section inventory lists a page."),
        ]
    )
    result_value = runtime(model, inspected=inspected).invoke(
        "List only", seeded_sources=[seeded(reference, inspected)]
    )
    assert result_value.evidence_ledger.evidence == ()
    assert result_value.claim_generation_status == "skipped_no_evidence"
    assert result_value.evidence_gaps


def test_document_acquisition_without_page_read_does_not_register_document_evidence():
    reference = ref("openalex", "W2")
    location = SourceLocation(
        url="https://example.invalid/paper.pdf",
        location_type="repository_copy",
        expected_format="pdf",
        access_status="provider_reported_open",
        version="submitted_manuscript",
        provenance="synthetic fixture",
    )
    inspected = source(reference, locations=[location])

    class Fetcher:
        def fetch(self, selected):
            body = b"%PDF-synthetic"
            return DocumentPayload(
                requested_url=selected.url,
                final_url=selected.url,
                observed_media_type="application/pdf",
                detected_format="pdf",
                body=body,
                byte_count=len(body),
                retrieved_at=datetime.now(UTC),
                response_status=200,
                redirect_count=0,
                request_http_statuses=(200,),
                request_latencies_ms=(1.0,),
                source_location=selected,
            )

    extracted = DocumentExtractionResult(
        document_format="pdf",
        sections=(
            ContentSection(
                section_id="page-1",
                section_type="document_text",
                text="Synthetic page text.",
                page_start=1,
                page_end=1,
            ),
        ),
        content_availability="partial_document_content",
        page_count=1,
        pages_processed=1,
        extracted_character_count=20,
        retained_character_count=20,
    )
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[call("inspect_source", {"source_id": "openalex:W2"}, "i")],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    call("retrieve_document", {"source_id": "openalex:W2"}, "d")
                ],
            ),
            AIMessage(content="A document was acquired but not read."),
        ]
    )
    result_value = runtime(
        model,
        inspected=inspected,
        fetcher=Fetcher(),
        pdf_extractor=lambda _payload: extracted,
    ).invoke("Acquire only", seeded_sources=[seeded(reference, inspected)])
    assert result_value.source_workspace_summary["counters"]["extracted_documents"] == 1
    assert result_value.evidence_ledger.evidence == ()
    assert result_value.resources["canonical_evidence_records"] == 0
    assert result_value.claim_generation_status == "skipped_no_evidence"


def test_independent_runs_have_isolated_ledgers_and_consistent_run_ids():
    model = ScriptedModel([AIMessage(content="First."), AIMessage(content="Second.")])
    agent = runtime(model)
    first = agent.invoke("one")
    second = agent.invoke("two")
    assert first.run_id != second.run_id
    assert first.source_workspace_summary["run_id"] == first.evidence_ledger.run_id
    assert second.source_workspace_summary["run_id"] == second.evidence_ledger.run_id
    assert not first.evidence_ledger.evidence and not second.evidence_ledger.evidence


def test_structural_assessment_reports_overlapping_categories_without_verification():
    reference = ref()
    section = ContentSection(
        section_id="s", section_type="abstract", text="Synthetic evidence."
    )
    inspected = source(reference, [section])
    ledger = EvidenceLedger("assessment")
    evidence = ledger.register_evidence(
        make_evidence_record(inspected, section, 0, len(section.text)),
        source=inspected,
        section=section,
    )
    from aion.evidence import EvidenceLink, ResearchClaim

    ledger.register_claim(
        ResearchClaim(
            claim_id="c-linked", statement="Synthetic claim", proposed_by="test"
        )
    )
    ledger.register_claim(
        ResearchClaim(claim_id="c-empty", statement="Unlinked", proposed_by="test")
    )
    ledger.register_relationship(
        EvidenceLink(
            claim_id="c-linked", evidence_id=evidence, relationship="contradicts"
        )
    )
    ledger.register_relationship(
        EvidenceLink(
            claim_id="c-linked", evidence_id=evidence, relationship="insufficient"
        )
    )
    report = assess_ledger_structure(ledger.snapshot())
    assert report.unlinked_claim_ids == ("c-empty",)
    assert report.claims_with_contradictory_relationship_ids == ("c-linked",)
    assert report.claims_only_insufficient_relationship_ids == ()
    assert report.unreferenced_evidence_ids == ()


def test_wrong_claim_generation_limit_is_rejected():
    agent = runtime(ScriptedModel([AIMessage(content="done")]))
    with pytest.raises(ValueError, match="exactly one"):
        agent.invoke("question", max_claim_generation_calls=2)


def test_invalid_claim_proposal_is_preserved_without_mutating_evidence_ledger():
    reference = ref()
    section = ContentSection(
        section_id="intro",
        section_type="article_section",
        text="Synthetic evidence passage.",
    )
    inspected = source(reference, [section])
    fabricated = ClaimGenerationResult(
        claims=(
            ClaimProposal(
                statement="A structurally proposed synthetic claim.",
                relationships=(
                    EvidenceLinkProposal(
                        evidence_id="wikipedia:invented",
                        relationship="supports",
                        rationale="This invalid reference must be retained for diagnosis.",
                    ),
                ),
            ),
        ),
        insufficient_evidence=False,
    )
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[call("inspect_source", {"source_id": "wikipedia:42"}, "i")],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    call(
                        "read_source_sections",
                        {"source_id": "wikipedia:42", "section_ids": ["intro"]},
                        "r",
                    )
                ],
            ),
            AIMessage(content="The source passage was read."),
        ],
        fabricated,
    )
    outcome = runtime(model, inspected=inspected).invoke(
        "Research the synthetic source", seeded_sources=[seeded(reference, inspected)]
    )
    assert outcome.claim_generation_status == "validation_failed"
    assert outcome.claim_proposal == fabricated
    assert outcome.structural_assessment.proposed_claim_count == 1
    assert outcome.structural_assessment.registered_claim_count == 0
    assert len(outcome.evidence_ledger.evidence) == 1
    assert outcome.evidence_ledger.claims == ()
    assert outcome.acquisition_answer == "The source passage was read."
