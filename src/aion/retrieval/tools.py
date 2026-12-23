"""LangChain tool adapters for injected provider-independent search providers."""

from typing import Annotated

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from aion.retrieval.protocols import SearchProvider
from aion.retrieval.schemas import SearchRequest, SearchResponse

MAX_TOOL_CONTENT_CHARS = 6000
MAX_EXCERPT_CHARS = 420
DEFAULT_TOOL_LIMIT = 3


class _SearchToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    limit: int = Field(default=DEFAULT_TOOL_LIMIT, ge=1, le=100)


def _format_response(response: SearchResponse) -> str:
    """Render bounded, model-facing candidate-source summaries."""
    lines = [
        f"Provider: {response.provider}",
        f"Query: {response.query}",
        "These are candidate sources, not independently verified evidence.",
        f"Returned results: {len(response.results)}",
    ]
    for index, result in enumerate(response.results, 1):
        lines.extend(
            [
                f"{index}. {result.title}",
                f"   Source ID: {result.source_id}",
                f"   URL: {result.source_url}",
            ]
        )
        metadata = []
        if result.publication_year is not None:
            metadata.append(f"Year: {result.publication_year}")
        if result.publication_source:
            metadata.append(f"Publication source: {result.publication_source}")
        if result.doi:
            metadata.append(f"DOI: {result.doi}")
        if result.source_type:
            metadata.append(f"Source type: {result.source_type}")
        if metadata:
            lines.append("   " + " | ".join(metadata))
        if result.excerpt is not None:
            excerpt = result.excerpt
            truncated = len(excerpt) > MAX_EXCERPT_CHARS
            excerpt = excerpt[:MAX_EXCERPT_CHARS]
            lines.append(f"   Excerpt type: {result.excerpt_type}")
            if truncated:
                lines.append(
                    f"   Excerpt (truncated at {MAX_EXCERPT_CHARS} characters; not a complete abstract/source): {excerpt}…"
                )
            else:
                lines.append(f"   Excerpt: {excerpt}")
    content = "\n".join(lines)
    if len(content) > MAX_TOOL_CONTENT_CHARS:
        marker = "\n[Tool summary truncated; remaining candidates omitted.]"
        content = content[: MAX_TOOL_CONTENT_CHARS - len(marker)] + marker
    return content


def create_wikipedia_search_tool(provider: SearchProvider) -> BaseTool:
    """Create Wikipedia general-knowledge/topic discovery tool for a provider."""

    @tool(
        "search_wikipedia",
        args_schema=_SearchToolInput,
        response_format="content_and_artifact",
        description=(
            "Search Wikipedia for general knowledge and topic discovery. Returns "
            "candidate pages with search snippets; it does not inspect full articles "
            "or independently verify claims."
        ),
    )
    def search_wikipedia(query: str, limit: int = DEFAULT_TOOL_LIMIT):
        request = SearchRequest(query=query, limit=limit)
        response = provider.search(request)
        return _format_response(response), response.model_dump(mode="json")

    return search_wikipedia


def create_scholarly_search_tool(provider: SearchProvider) -> BaseTool:
    """Create scholarly-publication discovery tool for an injected provider."""

    @tool(
        "search_scholarly_literature",
        args_schema=_SearchToolInput,
        response_format="content_and_artifact",
        description=(
            "Search OpenAlex for scholarly publication candidates. Returns available "
            "publication metadata and sometimes an abstract; it does not establish "
            "peer review, inspect full publications, or independently verify claims."
        ),
    )
    def search_scholarly_literature(query: str, limit: int = DEFAULT_TOOL_LIMIT):
        request = SearchRequest(query=query, limit=limit)
        response = provider.search(request)
        return _format_response(response), response.model_dump(mode="json")

    return search_scholarly_literature
