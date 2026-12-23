from datetime import UTC, datetime
from unittest.mock import Mock

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from aion.research_agent import (
    INSPECTION_AGENT_POLICY,
    RESEARCH_AGENT_POLICY,
    SeededSource,
    build_inspection_agent,
    build_research_agent,
)
from aion.retrieval import (
    ContentSection,
    InspectedSource,
    RetrievalAccessError,
    SearchResponse,
    SearchResult,
    SourceLocation,
    SourceReference,
)
from aion.retrieval.document_extraction import DocumentExtractionResult
from aion.retrieval.document_fetch import DocumentPayload


def call(name, args, call_id):
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def scripted(*responses):
    seen = {"contexts": [], "tools": []}
    items = iter(responses)
    model = Mock(spec=BaseChatModel)

    def bind(tools):
        seen["tools"] = list(tools)

        def respond(context):
            seen["contexts"].append(list(context))
            return next(items)

        return RunnableLambda(respond)

    model.bind_tools.side_effect = bind
    return model, seen


class FakeProvider:
    def __init__(self, provider, results=(), error=None):
        self.provider = provider
        self.results = tuple(results)
        self.error = error
        self.calls = []

    def search(self, request):
        self.calls.append(request)
        if self.error:
            raise self.error
        return SearchResponse(
            provider=self.provider,
            query=request.query,
            requested_limit=request.limit,
            results=self.results,
        )


class FakeInspector:
    def __init__(self, provider, sources):
        self.provider = provider
        self.sources = sources
        self.calls = []

    def inspect(self, reference):
        self.calls.append(reference)
        return self.sources[reference.provider_source_id]


class FakeFetcher:
    def __init__(self, payload=None, error=None):
        self.payload = payload
        self.error = error
        self.calls = []
        self.last_request_count = 0
        self.closed = False

    def fetch(self, location):
        self.calls.append(location)
        self.last_request_count = 1
        if self.error:
            raise self.error
        return self.payload

    def close(self):
        self.closed = True


def reference(provider="wikipedia", source_id="6465089", title="Process mining"):
    return SourceReference(
        provider=provider,
        provider_source_id=source_id,
        title=title,
        canonical_url=(
            f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
            if provider == "wikipedia"
            else f"https://openalex.org/{source_id}"
        ),
        source_type="article",
        publication_year=2020 if provider == "openalex" else None,
    )


def section(
    section_id="intro",
    text="Process mining discovers process models from event data.",
    kind="article_section",
    **kwargs,
):
    return ContentSection(
        section_id=section_id,
        section_type=kind,
        text=text,
        **kwargs,
    )


def inspected(ref, sections=(), *, availability=None, locations=(), limitation=()):
    if availability is None:
        if any(
            item.section_type in {"article_section", "document_text"}
            for item in sections
        ):
            availability = "partial_document_content"
        elif any(item.section_type == "abstract" for item in sections):
            availability = "abstract_available"
        elif any(item.section_type == "search_snippet" for item in sections):
            availability = "search_excerpt_only"
        else:
            availability = "metadata_only"
    kwargs = (
        {"document_content_complete": False}
        if availability == "partial_document_content"
        else {}
    )
    return InspectedSource(
        source=ref,
        retrieval_method="provider_inspection",
        content_availability=availability,
        sections=tuple(sections),
        locations=tuple(locations),
        limitations=tuple(limitation),
        **kwargs,
    )


def search_result(ref, excerpt="candidate excerpt", excerpt_type="search_snippet"):
    return SearchResult(
        provider=ref.provider,
        source_id=ref.provider_source_id,
        title=ref.title,
        source_url=ref.canonical_url,
        source_type=ref.source_type,
        doi=ref.doi,
        publication_year=ref.publication_year,
        excerpt=excerpt,
        excerpt_type=excerpt_type,
    )


def build_runtime(
    model,
    wiki_results=(),
    oa_results=(),
    wiki_sources=None,
    oa_sources=None,
    fetcher=None,
    html_extractor=None,
    pdf_extractor=None,
):
    return build_inspection_agent(
        model,
        wikipedia_provider=FakeProvider("wikipedia", wiki_results),
        scholarly_provider=FakeProvider("openalex", oa_results),
        wikipedia_inspector=FakeInspector("wikipedia", wiki_sources or {}),
        openalex_inspector=FakeInspector("openalex", oa_sources or {}),
        document_fetcher=fetcher,
        html_extractor=html_extractor,
        pdf_extractor=pdf_extractor,
    )


def test_distinct_policy_and_old_search_only_factory_remain_compatible():
    assert INSPECTION_AGENT_POLICY.startswith(RESEARCH_AGENT_POLICY)
    assert "page references" in INSPECTION_AGENT_POLICY
    direct_model, _ = scripted(AIMessage(content="answer"))
    runtime = build_runtime(direct_model)
    result = runtime.invoke("simple question")
    assert result.state["status"] == "completed"
    assert result.state["messages"][0].content == INSPECTION_AGENT_POLICY
    assert result.workspace.summary()["counters"]["tool_calls"] == 0
    runtime.close()

    old_model, _ = scripted(AIMessage(content="answer"))
    old = build_research_agent(
        old_model,
        wikipedia_provider=FakeProvider("wikipedia"),
        scholarly_provider=FakeProvider("openalex"),
    )
    assert [tool.name for tool in old.tools] == [
        "calculate_mean",
        "calculate_percentage_change",
        "calculate_accuracy",
        "search_wikipedia",
        "search_scholarly_literature",
    ]
    old.close()


def test_workspace_is_run_scoped_and_seeded_identity_is_provider_scoped():
    model, _ = scripted(AIMessage(content="one"), AIMessage(content="two"))
    runtime = build_runtime(model)
    seeded = SeededSource(
        reference("openalex", "W9", "Seeded work"), "frozen test source"
    )
    first = runtime.invoke("first", seeded_sources=[seeded])
    second = runtime.invoke("second")
    assert first.workspace.run_id != second.workspace.run_id
    assert first.workspace.resolve("openalex:W9").origin == "seeded"
    assert second.workspace.entries == {}
    runtime.close()


def test_search_inspect_and_read_wikipedia_with_artifacts_and_chatollama_content():
    ref = reference()
    result = search_result(ref)
    inspected_source = inspected(
        ref,
        [
            section(
                "article-section-1",
                "Process mining discovers processes from event logs.",
                heading="Introduction",
            )
        ],
    )
    model, _seen = scripted(
        AIMessage(
            content="",
            tool_calls=[call("search_wikipedia", {"query": "process mining"}, "s1")],
        ),
        AIMessage(
            content="",
            tool_calls=[
                call("inspect_source", {"source_id": "wikipedia:6465089"}, "i1")
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                call(
                    "read_source_sections",
                    {
                        "source_id": "wikipedia:6465089",
                        "section_ids": ["article-section-1"],
                    },
                    "r1",
                )
            ],
        ),
        AIMessage(
            content="Process mining discovers processes from event logs [wikipedia:6465089, article-section-1]."
        ),
    )
    runtime = build_runtime(
        model, wiki_results=[result], wiki_sources={"6465089": inspected_source}
    )
    outcome = runtime.invoke("Search, inspect and read the source.")
    tool_messages = [
        message
        for message in outcome.state["messages"]
        if isinstance(message, ToolMessage)
    ]
    assert [message.tool_call_id for message in tool_messages] == ["s1", "i1", "r1"]
    assert tool_messages[0].artifact["results"][0]["source_id"] == "6465089"
    assert tool_messages[1].artifact["run_id"] == outcome.workspace.run_id
    assert "Process mining discovers processes" in tool_messages[2].content
    assert outcome.workspace.summary()["counters"]["sections_read"] == 1
    assert outcome.workspace.summary()["counters"]["search_requests"] == 1
    assert len(tool_messages[2].content) <= 6000
    from langchain_ollama import ChatOllama

    converted = ChatOllama(model="qwen3:4b")._convert_messages_to_ollama_messages(
        tool_messages
    )
    assert converted[-1]["content"] == tool_messages[-1].content
    assert outcome.state["status"] == "completed" and outcome.state["tool_calls"] == 3
    runtime.close()


def test_search_inspect_and_read_openalex_abstract_without_document_download():
    ref = reference("openalex", "W77", "Abstract work")
    result = search_result(ref, "Abstract words", "abstract")
    abstract_record = inspected(
        ref,
        [
            section(
                "abstract-1",
                "The abstract describes a process discovery approach.",
                "abstract",
            )
        ],
    )
    model, _ = scripted(
        AIMessage(
            content="",
            tool_calls=[
                call("search_scholarly_literature", {"query": "process discovery"}, "s")
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[call("inspect_source", {"source_id": "openalex:W77"}, "i")],
        ),
        AIMessage(
            content="",
            tool_calls=[
                call(
                    "read_source_sections",
                    {"source_id": "openalex:W77", "section_ids": ["abstract-1"]},
                    "r",
                )
            ],
        ),
        AIMessage(
            content="The abstract says the work proposes a process discovery approach."
        ),
    )
    fetcher = FakeFetcher()
    runtime = build_runtime(
        model, oa_results=[result], oa_sources={"W77": abstract_record}, fetcher=fetcher
    )
    outcome = runtime.invoke("Search, inspect and read an abstract.")
    assert outcome.state["tool_calls"] == 3
    assert not fetcher.calls
    assert (
        outcome.workspace.resolve("openalex:W77").inspected.content_availability
        == "abstract_available"
    )
    runtime.close()


def test_seeded_pdf_inspection_retrieval_listing_and_page_reading():
    ref = reference(
        "openalex",
        "W3013550390",
        "Automated discovery of business process simulation models from event logs",
    )
    location = SourceLocation(
        url="https://repository.example/work.pdf",
        location_type="repository_copy",
        expected_format="pdf",
        access_status="provider_reported_open",
        version="submitted_manuscript",
        provenance="synthetic provider record",
    )
    base = inspected(
        ref,
        locations=[location],
        limitation=["OpenAlex access information is provider-reported."],
    )
    payload = DocumentPayload(
        requested_url=location.url,
        final_url=location.url,
        observed_media_type="application/pdf",
        detected_format="pdf",
        body=b"%PDF-synthetic",
        byte_count=14,
        retrieved_at=datetime.now(UTC),
        response_status=200,
        redirect_count=0,
        request_http_statuses=(200,),
        request_latencies_ms=(2.0,),
        source_location=location,
    )
    extraction = DocumentExtractionResult(
        document_format="pdf",
        sections=(
            section(
                "pdf-page-0001",
                "The authors propose a model discovery approach.",
                "document_text",
                page_start=1,
                page_end=1,
                source_location_url=location.url,
            ),
        ),
        content_availability="partial_document_content",
        page_count=3,
        pages_processed=3,
        extracted_character_count=46,
        retained_character_count=46,
        limitations=("Synthetic text fixture; extraction may omit layout.",),
    )
    fetcher = FakeFetcher(payload)
    model, _ = scripted(
        AIMessage(
            content="",
            tool_calls=[
                call("inspect_source", {"source_id": "openalex:W3013550390"}, "i")
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                call("retrieve_document", {"source_id": "openalex:W3013550390"}, "d")
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                call("list_source_sections", {"source_id": "openalex:W3013550390"}, "l")
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                call(
                    "read_source_sections",
                    {
                        "source_id": "openalex:W3013550390",
                        "section_ids": ["pdf-page-0001"],
                    },
                    "r",
                )
            ],
        ),
        AIMessage(
            content="The submitted manuscript proposes a model discovery approach (p. 1)."
        ),
    )
    runtime = build_runtime(
        model,
        oa_sources={"W3013550390": base},
        fetcher=fetcher,
        pdf_extractor=lambda _payload: extraction,
    )
    seed = SeededSource(ref, "Experiment 44C OpenAlex inspection W3013550390")
    outcome = runtime.invoke("Inspect, retrieve and read pages.", seeded_sources=[seed])
    tools = [
        message
        for message in outcome.state["messages"]
        if isinstance(message, ToolMessage)
    ]
    assert [message.name for message in tools] == [
        "inspect_source",
        "retrieve_document",
        "list_source_sections",
        "read_source_sections",
    ]
    assert "submitted_manuscript" in tools[1].content
    assert "pages 1–1" in tools[2].content
    assert (
        "pages 1–1" in tools[3].content
        and "model discovery approach" in tools[3].content
    )
    assert outcome.workspace.document_attempts == 1
    assert len(fetcher.calls) == 1
    assert (
        outcome.workspace.resolve(
            "openalex:W3013550390"
        ).inspected.source.provider_source_id
        == "W3013550390"
    )
    assert (
        outcome.workspace.resolve(
            "openalex:W3013550390"
        ).inspected.document_content_complete
        is False
    )
    runtime.close()


def test_metadata_only_inspection_preserves_unknown_peer_review():
    ref = reference("openalex", "W2101786389", "Reinforcement Learning")
    current = inspected(
        ref,
        availability="metadata_only",
        locations=(),
        limitation=["No abstract or accessible full text reported."],
    )
    model, _ = scripted(
        AIMessage(
            content="",
            tool_calls=[
                call("inspect_source", {"source_id": "openalex:W2101786389"}, "i")
            ],
        ),
        AIMessage(
            content="This is a book; no abstract/content is available and peer review is unknown."
        ),
    )
    runtime = build_runtime(model, oa_sources={"W2101786389": current})
    outcome = runtime.invoke(
        "Inspect the work.",
        seeded_sources=[
            SeededSource(ref, "Experiment 42C C07 / 44B B04 preserved source identity")
        ],
    )
    message = next(m for m in outcome.state["messages"] if isinstance(m, ToolMessage))
    assert "Peer-review status: unknown" in message.content
    assert "Abstract available: False" in message.content
    assert (
        outcome.workspace.resolve("openalex:W2101786389").inspected.source.source_type
        == "article"
    )
    runtime.close()


def test_unknown_source_is_associated_expected_error_without_external_request():
    model, _ = scripted(
        AIMessage(
            content="",
            tool_calls=[
                call("inspect_source", {"source_id": "wikipedia:999999"}, "unknown")
            ],
        ),
        AIMessage(
            content="That source is not in this run's workspace, so I cannot inspect it."
        ),
    )
    runtime = build_runtime(model)
    outcome = runtime.invoke("Inspect an unknown source")
    error = next(m for m in outcome.state["messages"] if isinstance(m, ToolMessage))
    assert error.status == "error" and error.tool_call_id == "unknown"
    assert "UnknownSourceError" in error.content
    assert not runtime.inspectors[0].calls
    runtime.close()


def test_unexpected_inspector_programming_error_propagates():
    class BrokenInspector(FakeInspector):
        def inspect(self, _reference):
            raise RuntimeError("synthetic programming defect")

    ref = reference()
    model, _ = scripted(
        AIMessage(
            content="",
            tool_calls=[
                call("inspect_source", {"source_id": "wikipedia:6465089"}, "broken")
            ],
        )
    )
    runtime = build_inspection_agent(
        model,
        wikipedia_provider=FakeProvider("wikipedia"),
        scholarly_provider=FakeProvider("openalex"),
        wikipedia_inspector=BrokenInspector("wikipedia", {}),
        openalex_inspector=FakeInspector("openalex", {}),
        document_fetcher=FakeFetcher(),
    )
    with __import__("pytest").raises(
        RuntimeError, match="synthetic programming defect"
    ):
        runtime.invoke("Inspect", seeded_sources=[SeededSource(ref, "test seed")])
    runtime.close()


def test_expected_document_failure_keeps_abstract_and_is_not_retried():
    ref = reference("openalex", "W77", "Abstract work")
    location = SourceLocation(
        url="https://repository.example/closed.pdf",
        location_type="repository_copy",
        expected_format="pdf",
        access_status="provider_reported_open",
        provenance="synthetic provider location",
    )
    base = inspected(
        ref,
        [section("abstract-1", "Known abstract retained.", "abstract")],
        locations=[location],
    )
    fetcher = FakeFetcher(
        error=RetrievalAccessError(
            "document", "authentication or access denied", status_code=403
        )
    )
    model, _ = scripted(
        AIMessage(
            content="",
            tool_calls=[call("inspect_source", {"source_id": "openalex:W77"}, "i")],
        ),
        AIMessage(
            content="",
            tool_calls=[call("retrieve_document", {"source_id": "openalex:W77"}, "d")],
        ),
        AIMessage(
            content="The document could not be retrieved; the abstract remains available."
        ),
    )
    runtime = build_runtime(model, oa_sources={"W77": base}, fetcher=fetcher)
    outcome = runtime.invoke(
        "Retrieve the document", seeded_sources=[SeededSource(ref, "test seed")]
    )
    errors = [
        message
        for message in outcome.state["messages"]
        if isinstance(message, ToolMessage) and message.status == "error"
    ]
    assert len(errors) == 1 and errors[0].tool_call_id == "d"
    retained = outcome.workspace.resolve("openalex:W77").inspected
    assert retained.content_availability == "abstract_available"
    assert retained.sections[0].text == "Known abstract retained."
    assert outcome.workspace.document_attempts == 1 and len(fetcher.calls) == 1
    runtime.close()


def test_repeated_successful_document_retrieval_reuses_workspace():
    ref = reference("openalex", "W3013550390", "Simulation models")
    location = SourceLocation(
        url="https://repository.example/work.pdf",
        location_type="repository_copy",
        expected_format="pdf",
        access_status="provider_reported_open",
        provenance="test location",
    )
    base = inspected(ref, locations=[location])
    payload = DocumentPayload(
        requested_url=location.url,
        final_url=location.url,
        observed_media_type="application/pdf",
        detected_format="pdf",
        body=b"%PDF-fixture",
        byte_count=12,
        retrieved_at=datetime.now(UTC),
        response_status=200,
        redirect_count=0,
        request_http_statuses=(200,),
        request_latencies_ms=(1.0,),
        source_location=location,
    )
    extraction = DocumentExtractionResult(
        document_format="pdf",
        sections=(
            section(
                "p1", "One page of text", "document_text", page_start=1, page_end=1
            ),
        ),
        content_availability="partial_document_content",
        page_count=1,
        pages_processed=1,
        extracted_character_count=16,
        retained_character_count=16,
    )
    fetcher = FakeFetcher(payload)
    model, _ = scripted(
        AIMessage(
            content="",
            tool_calls=[
                call("inspect_source", {"source_id": "openalex:W3013550390"}, "i")
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                call("retrieve_document", {"source_id": "openalex:W3013550390"}, "d1")
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                call("retrieve_document", {"source_id": "openalex:W3013550390"}, "d2")
            ],
        ),
        AIMessage(content="Document text reused."),
    )
    runtime = build_runtime(
        model,
        oa_sources={"W3013550390": base},
        fetcher=fetcher,
        pdf_extractor=lambda _payload: extraction,
    )
    outcome = runtime.invoke(
        "Retrieve twice", seeded_sources=[SeededSource(ref, "test seed")]
    )
    tool_messages = [m for m in outcome.state["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_messages] == ["i", "d1", "d2"]
    assert "Workspace reuse: True" in tool_messages[-1].content
    counters = outcome.workspace.summary()["counters"]
    assert counters["document_acquisition_attempts"] == 1
    assert counters["document_reuses"] == 1
    assert len(fetcher.calls) == 1
    runtime.close()


def test_section_reader_continuation_and_invalid_ids_are_explicit():
    ref = reference("wikipedia", "6465089", "Process mining")
    long = "0123456789" * 1000
    base = inspected(ref, [section("long", long)])
    model, _ = scripted(
        AIMessage(
            content="",
            tool_calls=[
                call("inspect_source", {"source_id": "wikipedia:6465089"}, "i")
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                call(
                    "read_source_sections",
                    {
                        "source_id": "wikipedia:6465089",
                        "section_ids": ["long"],
                        "max_chars": 6000,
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
                    {
                        "source_id": "wikipedia:6465089",
                        "section_ids": ["long"],
                        "offsets": {"long": 5500},
                        "max_chars": 6000,
                    },
                    "r2",
                )
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                call(
                    "read_source_sections",
                    {"source_id": "wikipedia:6465089", "section_ids": ["missing"]},
                    "bad",
                )
            ],
        ),
        AIMessage(
            content="The content has a valid continuation; another section was unavailable."
        ),
    )
    runtime = build_runtime(model, wiki_sources={"6465089": base})
    outcome = runtime.invoke(
        "Read bounded content", seeded_sources=[SeededSource(ref, "test fixture")]
    )
    msgs = [m for m in outcome.state["messages"] if isinstance(m, ToolMessage)]
    assert len(msgs[1].content) <= 6000 and "continue at offset" in msgs[1].content
    assert "characters 5500–" in msgs[2].content
    assert msgs[3].status == "error" and msgs[3].tool_call_id == "bad"
    runtime.close()


def test_inspection_reuse_does_not_repeat_provider_request():
    ref = reference()
    base = inspected(ref, [section()])
    inspector = FakeInspector("wikipedia", {"6465089": base})
    model, _ = scripted(
        AIMessage(
            content="",
            tool_calls=[
                call("inspect_source", {"source_id": "wikipedia:6465089"}, "i1")
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                call("inspect_source", {"source_id": "wikipedia:6465089"}, "i2")
            ],
        ),
        AIMessage(content="Inspection reused."),
    )
    runtime = build_inspection_agent(
        model,
        wikipedia_provider=FakeProvider("wikipedia"),
        scholarly_provider=FakeProvider("openalex"),
        wikipedia_inspector=inspector,
        openalex_inspector=FakeInspector("openalex", {}),
        document_fetcher=FakeFetcher(),
    )
    outcome = runtime.invoke(
        "Inspect twice", seeded_sources=[SeededSource(ref, "seed")]
    )
    assert len(inspector.calls) == 1
    assert outcome.workspace.inspections_requested == 2
    assert outcome.workspace.inspections_reused == 1
    runtime.close()


def test_two_external_document_attempt_budget_is_separate_from_tool_budget():
    references = [
        reference("openalex", "W101", "First"),
        reference("openalex", "W102", "Second"),
        reference("openalex", "W103", "Third"),
    ]
    sources = {}
    for ref in references:
        loc = SourceLocation(
            url=f"https://repo.example/{ref.provider_source_id}.pdf",
            location_type="repository_copy",
            expected_format="pdf",
            access_status="provider_reported_open",
            provenance="fixture",
        )
        sources[ref.provider_source_id] = inspected(ref, locations=[loc])
    payload = DocumentPayload(
        requested_url="https://repo.example/W101.pdf",
        final_url="https://repo.example/W101.pdf",
        observed_media_type="application/pdf",
        detected_format="pdf",
        body=b"%PDF-fixture",
        byte_count=12,
        retrieved_at=datetime.now(UTC),
        response_status=200,
        redirect_count=0,
        request_http_statuses=(200,),
        request_latencies_ms=(1.0,),
        source_location=next(iter(sources.values())).locations[0],
    )
    extracted = DocumentExtractionResult(
        document_format="pdf",
        sections=(
            section(
                "page-1",
                "A small extracted passage",
                "document_text",
                page_start=1,
                page_end=1,
            ),
        ),
        content_availability="partial_document_content",
        page_count=1,
        pages_processed=1,
        extracted_character_count=26,
        retained_character_count=26,
    )
    fetcher = FakeFetcher(payload)
    model, _ = scripted(
        *[
            AIMessage(
                content="",
                tool_calls=[
                    call(
                        "inspect_source",
                        {"source_id": f"openalex:{ref.provider_source_id}"},
                        f"i{index}",
                    )
                ],
            )
            for index, ref in enumerate(references, 1)
        ],
        *[
            AIMessage(
                content="",
                tool_calls=[
                    call(
                        "retrieve_document",
                        {"source_id": f"openalex:{ref.provider_source_id}"},
                        f"d{index}",
                    )
                ],
            )
            for index, ref in enumerate(references, 1)
        ],
        AIMessage(
            content="Two documents were acquired; the third exceeded the per-run acquisition budget."
        ),
    )
    runtime = build_runtime(
        model,
        oa_sources=sources,
        fetcher=fetcher,
        pdf_extractor=lambda _payload: extracted,
    )
    outcome = runtime.invoke(
        "Retrieve three sources",
        seeded_sources=[SeededSource(ref, "budget fixture") for ref in references],
    )
    messages = [
        message
        for message in outcome.state["messages"]
        if isinstance(message, ToolMessage)
    ]
    assert outcome.state["tool_calls"] == 6
    assert outcome.workspace.document_attempts == 2
    assert outcome.workspace.document_http_requests == 2
    assert len(fetcher.calls) == 2
    assert messages[-1].status == "error" and messages[-1].tool_call_id == "d3"
    assert "DocumentAttemptBudgetError" in messages[-1].content
    runtime.close()


def test_inspection_graph_preserves_atomic_tool_request_budget():
    model, _ = scripted(
        AIMessage(
            content="",
            tool_calls=[
                call("search_wikipedia", {"query": "process mining"}, "batch-w"),
                call(
                    "search_scholarly_literature",
                    {"query": "process mining"},
                    "batch-o",
                ),
            ],
        ),
        AIMessage(content="Both searches were rejected by the one-call budget."),
    )
    wiki = FakeProvider("wikipedia")
    oa = FakeProvider("openalex")
    runtime = build_inspection_agent(
        model,
        wikipedia_provider=wiki,
        scholarly_provider=oa,
        wikipedia_inspector=FakeInspector("wikipedia", {}),
        openalex_inspector=FakeInspector("openalex", {}),
        document_fetcher=FakeFetcher(),
    )
    outcome = runtime.invoke({"question": "search both", "max_tool_calls": 1})
    assert outcome.state["status"] == "tool_limit"
    assert outcome.state["tool_calls"] == 0
    assert outcome.state["rejected_tool_calls"] == 2
    assert not wiki.calls and not oa.calls
    runtime.close()
