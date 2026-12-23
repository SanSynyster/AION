from decimal import Decimal

import httpx
import pytest
from pydantic import ValidationError

from aion.retrieval import (
    OpenAlexSearchProvider,
    RetrievalAccessError,
    RetrievalHTTPError,
    RetrievalNetworkError,
    RetrievalRateLimitError,
    RetrievalResponseError,
    RetrievalTimeoutError,
    SearchRequest,
    WikipediaSearchProvider,
    reconstruct_abstract,
)


def client_for(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def wiki_payload():
    return {
        "pages": [
            {
                "id": 7,
                "key": "Process_mining",
                "title": "Process mining",
                "excerpt": '<span class="searchmatch">Process</span> &amp; mining',
                "description": "Data mining",
            },
            {"id": 8, "title": "Second page"},
        ]
    }


def openalex_payload(*, cost="0.001", abstract=None):
    work = {
        "id": "https://openalex.org/W1",
        "title": "A paper",
        "doi": "https://doi.org/10.x/y",
        "publication_year": 2024,
        "publication_date": "2024-02-03",
        "type": "article",
        "authorships": [{"author": {"display_name": "A. Author"}}],
        "primary_location": {"source": {"display_name": "Journal"}},
        "open_access": {"is_oa": True},
        "is_retracted": False,
    }
    if abstract is not None:
        work["abstract_inverted_index"] = abstract
    meta = {"count": 1}
    if cost is not ...:
        meta["cost_usd"] = cost
    return {"meta": meta, "results": [work], "group_by": []}


def test_search_request_validation_is_strict():
    for limit in (0, 101, True, 1.5, "3"):
        with pytest.raises(ValidationError):
            SearchRequest(query="q", limit=limit)
    with pytest.raises(ValidationError):
        SearchRequest(query="   ")
    assert SearchRequest(query="  q  ").query == "q"


def test_wikipedia_maps_order_params_html_and_canonical_url():
    seen = {}

    def handler(request):
        seen.update(dict(request.url.params))
        assert request.headers["user-agent"].startswith("AION/")
        return httpx.Response(200, json=wiki_payload())

    provider = WikipediaSearchProvider(client_for(handler))
    response = provider.search(SearchRequest(query="process & mining", limit=2))
    assert seen == {"q": "process & mining", "limit": "2"}
    assert [r.source_id for r in response.results] == ["7", "8"]
    assert (
        response.results[0].source_url == "https://en.wikipedia.org/wiki/Process_mining"
    )
    assert response.results[0].excerpt == "Process & mining"
    assert response.results[0].excerpt_type == "search_snippet"
    assert response.results[1].excerpt is None
    assert response.results[1].provider_metadata["description"] is None
    assert response.retrieved_at.utcoffset().total_seconds() == 0


def test_wikipedia_empty_success_and_derived_url():
    p = WikipediaSearchProvider(
        client_for(lambda _: httpx.Response(200, json={"pages": []}))
    )
    assert p.search(SearchRequest(query="no match")).results == ()
    p2 = WikipediaSearchProvider(
        client_for(
            lambda _: httpx.Response(200, json={"pages": [{"id": 1, "title": "A & B"}]})
        )
    )
    assert p2.search(SearchRequest(query="q")).results[0].source_url.endswith("A_%26_B")


def test_openalex_maps_metadata_cost_and_keyless_params():
    seen = {}
    payload = openalex_payload(abstract={"alpha": [0, 2], "beta": [1]})

    def handler(request):
        seen.update(dict(request.url.params))
        return httpx.Response(200, json=payload)

    p = OpenAlexSearchProvider(client_for(handler), api_key="")
    result = p.search(SearchRequest(query="business process", limit=3))
    assert seen == {"search": "business process", "per_page": "3"}
    assert result.total_available == 1 and result.usage_value == Decimal("0.001")
    assert result.usage_unit == "USD"
    assert result.results[0].excerpt == "alpha beta alpha"
    assert result.results[0].publication_year == 2024
    assert result.results[0].publication_source == "Journal"
    assert result.results[0].authors == ("A. Author",)
    assert result.results[0].doi == "10.x/y"
    assert result.results[0].is_retracted is False


def test_openalex_optional_auth_key_not_in_response_or_repr():
    seen = {}
    secret = "synthetic-test-secret"

    def handler(request):
        seen.update(dict(request.url.params))
        return httpx.Response(200, json=openalex_payload(cost=...))

    response = OpenAlexSearchProvider(client_for(handler), api_key=secret).search(
        SearchRequest(query="q")
    )
    assert seen["api_key"] == secret
    assert secret not in repr(response)
    assert response.usage_value is None and response.usage_unit is None
    assert response.total_available == 1
    assert response.results[0].excerpt is None
    assert response.results[0].publication_date.isoformat() == "2024-02-03"


def test_openalex_unknown_usage_and_known_zero_are_distinct():
    def handler(_):
        return httpx.Response(
            200, json={"meta": {"count": 0, "cost_usd": 0}, "results": []}
        )

    response = OpenAlexSearchProvider(client_for(handler), api_key="").search(
        SearchRequest(query="none")
    )
    assert response.results == () and response.total_available == 0
    assert response.usage_value == Decimal(0)


@pytest.mark.parametrize(
    "provider_factory",
    [
        lambda c: WikipediaSearchProvider(c),
        lambda c: OpenAlexSearchProvider(c, api_key=""),
    ],
)
def test_invalid_request_does_not_access_network(provider_factory):
    def fail(_):
        raise AssertionError("network was accessed")

    provider = provider_factory(client_for(fail))
    with pytest.raises(ValidationError):
        provider.search(SearchRequest.model_construct(query="bad", limit=True))


@pytest.mark.parametrize(
    "status,exc",
    [
        (401, RetrievalAccessError),
        (403, RetrievalAccessError),
        (429, RetrievalRateLimitError),
        (503, RetrievalHTTPError),
    ],
)
@pytest.mark.parametrize("kind", ["wiki", "openalex"])
def test_http_errors_are_typed_and_safe(status, exc, kind):
    def handler(_):
        return httpx.Response(
            status,
            headers={"Retry-After": "7", "Set-Cookie": "secret"},
            text="body api_key=secret",
        )

    provider = (
        WikipediaSearchProvider(client_for(handler))
        if kind == "wiki"
        else OpenAlexSearchProvider(client_for(handler), api_key="secret")
    )
    error_type = RetrievalRateLimitError if status == 429 else exc
    with pytest.raises(error_type) as caught:
        provider.search(SearchRequest(query="q"))
    assert "secret" not in str(caught.value)
    if status == 429:
        assert caught.value.retry_after == "7"


@pytest.mark.parametrize("kind", ["wiki", "openalex"])
def test_network_errors(kind):
    def handler(_):
        raise httpx.ConnectError("internal details")

    provider = (
        WikipediaSearchProvider(client_for(handler))
        if kind == "wiki"
        else OpenAlexSearchProvider(client_for(handler), api_key="")
    )
    with pytest.raises(RetrievalNetworkError) as caught:
        provider.search(SearchRequest(query="q"))
    assert "internal details" not in str(caught.value)


@pytest.mark.parametrize("kind", ["wiki", "openalex"])
def test_timeout_errors(kind):
    def handler(_):
        raise httpx.ReadTimeout("secret detail")

    provider = (
        WikipediaSearchProvider(client_for(handler))
        if kind == "wiki"
        else OpenAlexSearchProvider(client_for(handler), api_key="")
    )
    with pytest.raises(RetrievalTimeoutError) as caught:
        provider.search(SearchRequest(query="q"))
    assert "secret detail" not in str(caught.value)


@pytest.mark.parametrize("kind", ["wiki", "openalex"])
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"unexpected": True}),
    ],
)
def test_invalid_json_and_response_shape(kind, response):
    provider = (
        WikipediaSearchProvider(client_for(lambda _: response))
        if kind == "wiki"
        else OpenAlexSearchProvider(client_for(lambda _: response), api_key="")
    )
    with pytest.raises(RetrievalResponseError):
        provider.search(SearchRequest(query="q"))


def test_unexpected_programming_error_propagates():
    def handler(_):
        raise RuntimeError("bug")

    with pytest.raises(RuntimeError, match="bug"):
        WikipediaSearchProvider(client_for(handler)).search(SearchRequest(query="q"))


def test_abstract_reconstruction_order_repeats_and_bad_indexes():
    assert (
        reconstruct_abstract({"again": [2], "word": [0, 3], "word2": [1]})
        == "word word2 again word"
    )
    assert reconstruct_abstract(None) is None
    assert reconstruct_abstract({"a": [0], "b": [2]}) is None
    assert reconstruct_abstract({"a": [0, 0]}) is None
    assert reconstruct_abstract({"a": [True]}) is None
    assert reconstruct_abstract(["bad"]) is None


def test_injected_clients_remain_open_after_provider_use():
    client = client_for(lambda _: httpx.Response(200, json={"pages": []}))
    provider = WikipediaSearchProvider(client)
    provider.close()
    assert not client.is_closed
    client.close()
    owned = WikipediaSearchProvider()
    owned.close()
    assert owned._client.is_closed
