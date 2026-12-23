import os
from datetime import date
from decimal import Decimal, InvalidOperation

import httpx

from aion.retrieval.errors import RetrievalResponseError
from aion.retrieval.http import (
    DEFAULT_TIMEOUT,
    DEFAULT_USER_AGENT,
    get_json,
    make_client,
)
from aion.retrieval.schemas import SearchRequest, SearchResponse, SearchResult


def reconstruct_abstract(index: object) -> str | None:
    """Rebuild OpenAlex token-position index; return None when missing/malformed."""
    if index is None:
        return None
    if not isinstance(index, dict):
        return None
    positions: dict[int, str] = {}
    try:
        for token, offsets in index.items():
            if not isinstance(token, str) or not token or not isinstance(offsets, list):
                return None
            for offset in offsets:
                if (
                    isinstance(offset, bool)
                    or not isinstance(offset, int)
                    or offset < 0
                    or offset in positions
                ):
                    return None
                positions[offset] = token
        if not positions:
            return None
        if set(positions) != set(range(max(positions) + 1)):
            return None
    except (TypeError, ValueError):
        return None
    return " ".join(positions[i] for i in range(len(positions)))


def _decimal(value: object) -> Decimal | None:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return result if result.is_finite() and result >= 0 else None


class OpenAlexSearchProvider:
    provider = "openalex"
    endpoint = "https://api.openalex.org/works"

    def __init__(
        self,
        client: httpx.Client | None = None,
        *,
        api_key: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ):
        self._owns_client = client is None
        self._client = client or make_client(
            timeout=timeout,
            headers={"User-Agent": DEFAULT_USER_AGENT, "Accept": "application/json"},
        )
        self._api_key = (
            api_key if api_key is not None else os.getenv("OPENALEX_API_KEY")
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
        params: dict[str, object] = {"search": request.query, "per_page": request.limit}
        if self._api_key:
            params["api_key"] = self._api_key
        data = get_json(self._client, self.provider, self.endpoint, params=params)
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            raise RetrievalResponseError(
                self.provider, "response must contain a results array"
            )
        meta = data.get("meta")
        if meta is not None and not isinstance(meta, dict):
            raise RetrievalResponseError(self.provider, "meta must be an object")
        results = []
        for work in data["results"]:
            if (
                not isinstance(work, dict)
                or not isinstance(work.get("id"), str)
                or not isinstance(work.get("title") or work.get("display_name"), str)
            ):
                raise RetrievalResponseError(
                    self.provider, "work result is missing a valid id or title"
                )
            location = work.get("primary_location")
            source = location.get("source") if isinstance(location, dict) else None
            source_name = (
                source.get("display_name") if isinstance(source, dict) else None
            )
            authorships = work.get("authorships")
            authors: tuple[str, ...] | None = None
            if isinstance(authorships, list):
                names = [
                    a.get("author", {}).get("display_name")
                    for a in authorships
                    if isinstance(a, dict)
                    and isinstance(a.get("author"), dict)
                    and isinstance(a["author"].get("display_name"), str)
                ]
                authors = tuple(names) or None
            abstract_index = work.get("abstract_inverted_index")
            abstract = reconstruct_abstract(abstract_index)
            if "abstract_inverted_index" not in work or abstract_index is None:
                abstract_status = "unavailable"
            elif abstract is None:
                abstract_status = "malformed"
            else:
                abstract_status = "available"
            pub_date = None
            if isinstance(work.get("publication_date"), str):
                try:
                    pub_date = date.fromisoformat(work["publication_date"])
                except ValueError:
                    pass
            doi = work.get("doi")
            oa = work.get("open_access")
            results.append(
                SearchResult(
                    provider=self.provider,
                    source_id=work["id"],
                    title=work.get("title") or work["display_name"],
                    source_url=work["id"],
                    source_type=work.get("type"),
                    excerpt=abstract,
                    excerpt_type="abstract" if abstract is not None else None,
                    doi=doi.removeprefix("https://doi.org/")
                    if isinstance(doi, str)
                    else None,
                    publication_year=work.get("publication_year")
                    if isinstance(work.get("publication_year"), int)
                    and not isinstance(work.get("publication_year"), bool)
                    else None,
                    publication_date=pub_date,
                    authors=authors,
                    publication_source=source_name,
                    open_access=oa if isinstance(oa, dict) else None,
                    is_retracted=work.get("is_retracted")
                    if isinstance(work.get("is_retracted"), bool)
                    else None,
                    provider_metadata={
                        "relevance_score": work.get("relevance_score"),
                        "has_fulltext": work.get("has_fulltext"),
                        "is_pulled": work.get("is_pulled"),
                        "abstract_status": abstract_status,
                    },
                )
            )
        total = (
            meta.get("count")
            if isinstance(meta, dict)
            and isinstance(meta.get("count"), int)
            and not isinstance(meta.get("count"), bool)
            else None
        )
        cost = (
            _decimal(meta.get("cost_usd"))
            if isinstance(meta, dict) and "cost_usd" in meta
            else None
        )
        return SearchResponse(
            provider=self.provider,
            query=request.query,
            requested_limit=request.limit,
            results=tuple(results),
            total_available=total,
            usage_value=cost,
            usage_unit="USD" if cost is not None else None,
            usage_description="provider-reported API request cost"
            if cost is not None
            else None,
        )
