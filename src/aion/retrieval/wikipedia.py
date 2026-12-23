from html.parser import HTMLParser
from urllib.parse import quote

import httpx

from aion.retrieval.errors import RetrievalResponseError
from aion.retrieval.http import (
    DEFAULT_TIMEOUT,
    DEFAULT_USER_AGENT,
    get_json,
    make_client,
)
from aion.retrieval.schemas import SearchRequest, SearchResponse, SearchResult


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def excerpt_to_text(value: str) -> str:
    parser = _TextExtractor()
    parser.feed(value)
    parser.close()
    return " ".join(" ".join(parser.parts).split())


class WikipediaSearchProvider:
    provider = "wikipedia"
    endpoint = "https://en.wikipedia.org/w/rest.php/v1/search/page"

    def __init__(
        self, client: httpx.Client | None = None, *, timeout: float = DEFAULT_TIMEOUT
    ):
        self._owns_client = client is None
        self._client = client or make_client(
            timeout=timeout,
            headers={"User-Agent": DEFAULT_USER_AGENT, "Accept": "application/json"},
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def search(self, request: SearchRequest) -> SearchResponse:
        request = SearchRequest.model_validate(request.model_dump())
        data = get_json(
            self._client,
            self.provider,
            self.endpoint,
            params={"q": request.query, "limit": request.limit},
        )
        if not isinstance(data, dict) or not isinstance(data.get("pages"), list):
            raise RetrievalResponseError(
                self.provider, "response must contain a pages array"
            )
        results = []
        for page in data["pages"]:
            if (
                not isinstance(page, dict)
                or not isinstance(page.get("id"), (int, str))
                or not isinstance(page.get("title"), str)
            ):
                raise RetrievalResponseError(
                    self.provider, "page result is missing a valid id or title"
                )
            key = page.get("key")
            title = page["title"]
            if isinstance(key, str) and key:
                url = f"https://en.wikipedia.org/wiki/{quote(key, safe='()_,-')}"
            else:
                url = f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'), safe='()_,-')}"
            excerpt = page.get("excerpt")
            description = page.get("description")
            cleaned_excerpt = (
                excerpt_to_text(excerpt) if isinstance(excerpt, str) else None
            )
            cleaned_description = (
                excerpt_to_text(description) if isinstance(description, str) else None
            )
            results.append(
                SearchResult(
                    provider=self.provider,
                    source_id=str(page["id"]),
                    title=title,
                    source_url=url,
                    source_type="encyclopedia_page",
                    excerpt=cleaned_excerpt,
                    excerpt_type="search_snippet" if cleaned_excerpt else None,
                    provider_metadata={
                        "page_key": key,
                        "description": cleaned_description,
                        "matched_title": page.get("matched_title"),
                        "anchor": page.get("anchor"),
                    },
                )
            )
        return SearchResponse(
            provider=self.provider,
            query=request.query,
            requested_limit=request.limit,
            results=tuple(results),
        )
