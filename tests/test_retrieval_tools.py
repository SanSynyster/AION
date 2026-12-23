from decimal import Decimal

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool

from aion.retrieval import (
    RetrievalAccessError,
    RetrievalRateLimitError,
    SearchResponse,
    SearchResult,
)
from aion.retrieval.tools import (
    MAX_EXCERPT_CHARS,
    MAX_TOOL_CONTENT_CHARS,
    create_scholarly_search_tool,
    create_wikipedia_search_tool,
)
from aion.tool_execution import execute_tool_call


class FakeProvider:
    def __init__(self, provider="wikipedia", *, error=None, results=None):
        self.provider = provider
        self.error = error
        self.results = results
        self.requests = []

    def search(self, request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return SearchResponse(
            provider=self.provider,
            query=request.query,
            requested_limit=request.limit,
            results=tuple(self.results or ()),
            total_available=0 if self.results == [] else None,
            usage_value=Decimal("0.001") if self.provider == "openalex" else None,
            usage_unit="USD" if self.provider == "openalex" else None,
        )


def result(provider="wikipedia", **overrides):
    values = {
        "provider": provider,
        "source_id": "id-1",
        "title": "A title",
        "source_url": "https://example.org/source",
        "source_type": "article",
        "excerpt": "brief text",
        "excerpt_type": "search_snippet" if provider == "wikipedia" else "abstract",
        "publication_year": 2024 if provider == "openalex" else None,
        "publication_source": "Journal" if provider == "openalex" else None,
    }
    values.update(overrides)
    return SearchResult(**values)


def call(tool: BaseTool, args, call_id="test-call"):
    return {"name": tool.name, "args": args, "id": call_id, "type": "tool_call"}


def test_factories_expose_expected_names_descriptions_and_default_limit():
    wiki_provider = FakeProvider(results=[result()])
    oa_provider = FakeProvider("openalex", results=[result("openalex")])
    wiki = create_wikipedia_search_tool(wiki_provider)
    oa = create_scholarly_search_tool(oa_provider)
    assert wiki.name == "search_wikipedia"
    assert oa.name == "search_scholarly_literature"
    assert "general knowledge" in wiki.description
    assert "scholarly" in oa.description
    assert wiki.response_format == oa.response_format == "content_and_artifact"
    wiki.invoke({"query": "  topic "})
    oa.invoke({"query": "paper", "limit": 2})
    assert wiki_provider.requests[0].query == "topic"
    assert wiki_provider.requests[0].limit == 3
    assert oa_provider.requests[0].limit == 2


def test_output_is_bounded_truncated_abstract_marked_and_artifact_preserved():
    provider = FakeProvider(
        "openalex", results=[result("openalex", excerpt="x" * (MAX_EXCERPT_CHARS + 10))]
    )
    tool = create_scholarly_search_tool(provider)
    msg = execute_tool_call(call(tool, {"query": "q"}), {tool.name: tool})
    assert isinstance(msg, ToolMessage)
    assert msg.tool_call_id == "test-call" and msg.status == "success"
    assert len(msg.content) <= MAX_TOOL_CONTENT_CHARS
    assert "truncated" in msg.content
    assert "not a complete abstract/source" in msg.content
    assert msg.artifact["results"][0]["excerpt"] == "x" * (MAX_EXCERPT_CHARS + 10)
    assert msg.artifact["results"][0]["source_id"] == "id-1"
    assert msg.artifact["results"][0]["source_url"] == "https://example.org/source"
    assert "usage_value" in msg.artifact
    assert "usage_value" not in msg.content


def test_empty_search_is_success_with_zero_total():
    provider = FakeProvider(results=[])
    tool = create_wikipedia_search_tool(provider)
    msg = execute_tool_call(call(tool, {"query": "none"}), {tool.name: tool})
    assert msg.status == "success"
    assert "Returned results: 0" in msg.content
    assert msg.artifact["total_available"] == 0


def test_expected_retrieval_failures_become_associated_tool_errors_without_secrets():
    provider = FakeProvider(
        error=RetrievalRateLimitError("wikipedia", "limited", retry_after="8")
    )
    tool = create_wikipedia_search_tool(provider)
    result_message = execute_tool_call(
        call(tool, {"query": "q", "limit": 2}), {tool.name: tool}
    )
    assert result_message.status == "error"
    assert result_message.tool_call_id == "test-call"
    assert "wikipedia" in result_message.content
    assert "RetrievalRateLimitError" in result_message.content
    assert "Retry-After: 8" in result_message.content
    assert "secret" not in result_message.content


def test_access_error_preserves_status_and_unexpected_errors_propagate():
    provider = FakeProvider(
        error=RetrievalAccessError("openalex", "access", status_code=403)
    )
    tool = create_scholarly_search_tool(provider)
    msg = execute_tool_call(call(tool, {"query": "q"}), {tool.name: tool})
    assert msg.status == "error" and "HTTP status: 403" in msg.content
    broken = FakeProvider(error=RuntimeError("bug"))
    tool = create_wikipedia_search_tool(broken)
    with pytest.raises(RuntimeError, match="bug"):
        execute_tool_call(call(tool, {"query": "q"}), {tool.name: tool})


def test_invalid_tool_args_fail_validation_before_provider_call():
    provider = FakeProvider()
    tool = create_wikipedia_search_tool(provider)
    message = execute_tool_call(
        call(tool, {"query": " ", "limit": True}), {tool.name: tool}
    )
    assert message.status == "error" and message.tool_call_id == "test-call"
    assert provider.requests == []
