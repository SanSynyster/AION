"""Offline tests for provider-native source inspection."""

import httpx
import pytest

from aion.retrieval import (
    InspectedSource,
    OpenAlexInspector,
    RetrievalAccessError,
    RetrievalHTTPError,
    RetrievalNetworkError,
    RetrievalRateLimitError,
    RetrievalResponseError,
    RetrievalTimeoutError,
    SourceReference,
    WikipediaInspector,
)

WIKI_REFERENCE = SourceReference(
    provider="wikipedia",
    provider_source_id="6465089",
    title="Process mining",
    canonical_url="https://en.wikipedia.org/wiki/Process_mining",
)
OPENALEX_REFERENCE = SourceReference(
    provider="openalex",
    provider_source_id="https://openalex.org/W3013550390",
    title="Automated discovery of business process simulation models from event logs",
    canonical_url="https://openalex.org/W3013550390",
)


def wiki_resolver(pageid=6465089, title="Process mining", **extra):
    return {"query": {"pages": [{"pageid": pageid, "title": title, **extra}]}}


def wiki_page(**overrides):
    payload = {
        "id": 6465089,
        "key": "Process_mining",
        "title": "Process mining",
        "latest": {"id": 123456789, "timestamp": "2026-12-15T10:20:30Z"},
        "license": {
            "url": "//creativecommons.org/licenses/by-sa/4.0/",
            "title": "CC BY-SA 4.0",
        },
        "html": (
            '<section><p>Intro &amp; readable <a href="/wiki/Event_log">event logs</a>.</p>'
            "<script>badScript()</script><style>.bad{}</style>"
            "<h2>Methods</h2><p>First method paragraph.</p><ul><li>Ordered item</li></ul>"
            "<h3>Discovery</h3><p>Discovery details.</p><table><tr><td>omitted table</td></tr></table>"
            "</section>"
        ),
    }
    payload.update(overrides)
    return payload


def openalex_work(**overrides):
    payload = {
        "id": "https://openalex.org/W3013550390",
        "title": "Automated discovery of business process simulation models from event logs",
        "doi": "https://doi.org/10.1016/j.dss.2020.113284",
        "publication_year": 2020,
        "publication_date": "2020-06-01",
        "type": "article",
        "authorships": [
            {"author": {"display_name": "Ada Example"}},
            {"author": {"display_name": "Lin Example"}},
        ],
        "primary_location": {
            "landing_page_url": "https://publisher.invalid/article/one",
            "pdf_url": "https://publisher.invalid/article/one.pdf",
            "source": {"display_name": "Example Journal", "type": "publisher"},
            "is_oa": False,
            "version": "publishedVersion",
            "license": None,
        },
        "locations": [
            {
                "landing_page_url": "https://repository.invalid/work/one",
                "pdf_url": "https://repository.invalid/work/one.pdf",
                "source": {"display_name": "Example Repository", "type": "repository"},
                "is_oa": True,
                "version": "acceptedVersion",
                "license": "cc-by",
            }
        ],
        "open_access": {"is_oa": True, "oa_status": "green"},
        "is_retracted": False,
        "abstract_inverted_index": {
            "Process": [0],
            "models": [1],
            "from": [2],
            "logs": [3],
        },
    }
    payload.update(overrides)
    return payload


def json_response(request, value, *, status=200, headers=None):
    return httpx.Response(
        status,
        json=value,
        headers={"Content-Type": "application/json", **(headers or {})},
        request=request,
    )


def wiki_client(*, resolver=None, page=None, status=200, headers=None, capture=None):
    def handler(request):
        if capture is not None:
            capture.append(request)
        if request.url.host == "en.wikipedia.org" and request.url.path.endswith(
            "api.php"
        ):
            return json_response(
                request, resolver if resolver is not None else wiki_resolver()
            )
        if status != 200:
            return json_response(
                request, {"error": "failure"}, status=status, headers=headers
            )
        return json_response(
            request, page if page is not None else wiki_page(), headers=headers
        )

    return httpx.Client(transport=httpx.MockTransport(handler))


def openalex_client(*, work=None, status=200, headers=None, capture=None):
    def handler(request):
        if capture is not None:
            capture.append(request)
        if status != 200:
            return json_response(
                request, {"error": "failure"}, status=status, headers=headers
            )
        return json_response(
            request, work if work is not None else openalex_work(), headers=headers
        )

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_wikipedia_resolves_id_fetches_html_and_preserves_revision_and_license():
    requests = []
    client = wiki_client(capture=requests)
    with WikipediaInspector(client) as inspector:
        inspected = inspector.inspect(WIKI_REFERENCE)
    assert len(requests) == 2
    assert requests[0].url.params["pageids"] == "6465089"
    assert requests[1].url.path.endswith("/page/Process_mining/with_html")
    assert requests[0].headers["User-Agent"].startswith("AION/")
    assert (
        inspected.source.provider_scoped_identity
        == WIKI_REFERENCE.provider_scoped_identity
    )
    assert inspected.source.source_type == "encyclopedia_page"
    assert inspected.resolved_source is None
    assert inspected.revision_id == "123456789"
    assert inspected.revision_timestamp.isoformat() == "2026-12-15T10:20:30+00:00"
    assert inspected.content_availability == "partial_document_content"
    assert inspected.document_content_complete is False
    assert inspected.provider_request_count == 2
    assert inspected.inspected_at.utcoffset().total_seconds() == 0
    assert inspected.response_bytes > 0
    assert inspected.locations[0].license == "//creativecommons.org/licenses/by-sa/4.0/"
    assert [section.heading for section in inspected.sections] == [
        None,
        "Methods",
        "Methods › Discovery",
    ]
    text = " ".join(section.text for section in inspected.sections)
    assert "Intro & readable event logs." in text
    assert "Ordered item" in text
    assert "badScript" not in text and "omitted table" not in text
    assert any("tables" in item for item in inspected.limitations)
    client.close()


def test_wikipedia_explicit_redirect_is_recorded_as_resolved_identity():
    resolver = {
        "query": {
            "redirects": [{"from": "Old title", "to": "Process mining"}],
            "pages": [{"pageid": 6465089, "title": "Process mining"}],
        }
    }
    source = WIKI_REFERENCE.model_copy(
        update={
            "provider_source_id": "17",
            "title": "Old title",
            "canonical_url": "https://en.wikipedia.org/wiki/Old_title",
        }
    )
    client = wiki_client(resolver=resolver)
    inspected = WikipediaInspector(client).inspect(source)
    assert inspected.source.provider_source_id == "17"
    assert inspected.resolved_source.provider_source_id == "6465089"
    assert inspected.resolved_source.title == "Process mining"
    client.close()


@pytest.mark.parametrize(
    ("source", "inspector_type"),
    [
        (OPENALEX_REFERENCE, WikipediaInspector),
        (WIKI_REFERENCE, OpenAlexInspector),
    ],
)
def test_provider_mismatch_rejected_before_network(source, inspector_type):
    calls = []
    transport = httpx.MockTransport(lambda request: calls.append(request))
    client = httpx.Client(transport=transport)
    with pytest.raises(ValueError, match="requires"):
        inspector_type(client).inspect(source)
    assert calls == []
    client.close()


def test_wikipedia_rejects_bad_id_or_identity_before_fetching_html():
    calls = []
    client = wiki_client(capture=calls)
    inspector = WikipediaInspector(client)
    with pytest.raises(ValueError, match="numeric page ID"):
        inspector.inspect(
            WIKI_REFERENCE.model_copy(update={"provider_source_id": "W123"})
        )
    with pytest.raises(RetrievalResponseError, match="did not match"):
        inspector.inspect(
            WIKI_REFERENCE.model_copy(
                update={"canonical_url": "https://en.wikipedia.org/wiki/Other"}
            )
        )
    assert len(calls) == 1
    client.close()


def test_wikipedia_missing_html_and_response_size_are_explicit_errors():
    client = wiki_client(page={"id": 6465089, "title": "Process mining"})
    with pytest.raises(RetrievalResponseError, match="omitted HTML"):
        WikipediaInspector(client).inspect(WIKI_REFERENCE)
    client.close()

    def large(request):
        if request.url.path.endswith("api.php"):
            return json_response(request, wiki_resolver())
        return httpx.Response(
            200, content=b"x" * (2 * 1024 * 1024 + 1), request=request
        )

    client = httpx.Client(transport=httpx.MockTransport(large))
    with pytest.raises(RetrievalResponseError, match="byte limit"):
        WikipediaInspector(client).inspect(WIKI_REFERENCE)
    client.close()


def test_wikipedia_content_and_section_bounds_mark_truncation():
    long_html = "<p>" + ("text " * 50_000) + "</p><h2>Later</h2><p>later</p>"
    client = wiki_client(page=wiki_page(html=long_html))
    inspected = WikipediaInspector(client).inspect(WIKI_REFERENCE)
    assert inspected.content_availability == "partial_document_content"
    assert sum(len(section.text) for section in inspected.sections) <= 200_000
    assert inspected.sections[-1].truncated is True
    assert any("bounded to 200000" in item for item in inspected.limitations)
    client.close()


def test_openalex_work_mapping_abstract_locations_and_unknown_peer_review():
    requests = []
    client = openalex_client(
        headers={"X-RateLimit-Cost-USD": "0.0001"}, capture=requests
    )
    inspected = OpenAlexInspector(client).inspect(OPENALEX_REFERENCE)
    assert len(requests) == 1
    assert requests[0].url.path == "/works/W3013550390"
    assert inspected.resolved_source is None
    assert inspected.source.provider_scoped_identity == (
        "openalex",
        "https://openalex.org/W3013550390",
    )
    assert inspected.source.source_type == "article"
    assert inspected.source.publication_year == 2020
    assert inspected.source.publication_date.isoformat() == "2020-06-01"
    assert inspected.source.doi == "10.1016/j.dss.2020.113284"
    assert inspected.source.authors == ("Ada Example", "Lin Example")
    assert inspected.source.publication_source == "Example Journal"
    assert inspected.source.peer_review_status == "unknown"
    assert inspected.source.is_retracted is False
    assert inspected.content_availability == "abstract_available"
    assert inspected.sections[0].text == "Process models from logs"
    assert len(inspected.locations) == 5  # canonical + landing/PDF for two copies
    assert inspected.locations[1].access_status == "provider_reported_closed"
    assert inspected.locations[1].license is None
    assert inspected.locations[3].access_status == "provider_reported_open"
    assert inspected.locations[3].version == "accepted_manuscript"
    assert inspected.locations[3].license == "cc-by"
    assert str(inspected.provider_usage_value) == "0.0001"
    assert inspected.provider_usage_unit == "USD"
    assert inspected.provider_request_count == 1
    assert inspected.response_bytes > 0
    # Provider-native inspection does not follow publisher or PDF URLs.
    assert all(request.url.host == "api.openalex.org" for request in requests)
    client.close()


@pytest.mark.parametrize(
    ("work", "state", "has_abstract", "limitation"),
    [
        ({"abstract_inverted_index": None}, "metadata_only", False, "did not provide"),
        (
            {"abstract_inverted_index": {"hello": [1]}},
            "metadata_only",
            False,
            "malformed",
        ),
        ({"abstract_inverted_index": {"hello": [0]}}, "abstract_available", True, None),
    ],
)
def test_openalex_abstract_availability_and_malformed_representation(
    work, state, has_abstract, limitation
):
    payload = openalex_work(**work)
    client = openalex_client(work=payload)
    inspected = OpenAlexInspector(client).inspect(OPENALEX_REFERENCE)
    assert inspected.content_availability == state
    assert bool(inspected.sections) is has_abstract
    if limitation:
        assert any(limitation in item for item in inspected.limitations)
    client.close()


def test_openalex_keyless_keyed_and_credentials_are_not_retained():
    requests = []
    client = openalex_client(capture=requests)
    OpenAlexInspector(client, api_key=None).inspect(OPENALEX_REFERENCE)
    assert "api_key" not in requests[0].url.params
    client.close()

    requests = []
    client = openalex_client(capture=requests)
    inspector = OpenAlexInspector(client, api_key="synthetic-secret-key")
    inspected = inspector.inspect(OPENALEX_REFERENCE)
    assert requests[0].url.params["api_key"] == "synthetic-secret-key"
    assert "synthetic-secret-key" not in inspected.model_dump_json()
    client.close()

    requests = []
    client = openalex_client(status=403, capture=requests)
    with pytest.raises(RetrievalAccessError) as captured:
        OpenAlexInspector(client, api_key="synthetic-secret-key").inspect(
            OPENALEX_REFERENCE
        )
    assert "synthetic-secret-key" not in str(captured.value)
    assert "api_key" not in str(captured.value)
    assert requests[0].url.params["api_key"] == "synthetic-secret-key"
    client.close()


@pytest.mark.parametrize(
    ("status", "headers", "error_type"),
    [
        (401, None, RetrievalAccessError),
        (429, {"Retry-After": "8"}, RetrievalRateLimitError),
        (503, None, RetrievalHTTPError),
    ],
)
@pytest.mark.parametrize("provider", ["wikipedia", "openalex"])
def test_http_failures_are_typed(provider, status, headers, error_type):
    def handler(request):
        return httpx.Response(status, headers=headers, request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    inspector = (
        WikipediaInspector(client)
        if provider == "wikipedia"
        else OpenAlexInspector(client)
    )
    source = WIKI_REFERENCE if provider == "wikipedia" else OPENALEX_REFERENCE
    with pytest.raises(error_type) as caught:
        inspector.inspect(source)
    if isinstance(caught.value, RetrievalRateLimitError):
        assert caught.value.retry_after == "8"
    client.close()


@pytest.mark.parametrize("provider", ["wikipedia", "openalex"])
@pytest.mark.parametrize("error_type", [RetrievalNetworkError, RetrievalTimeoutError])
def test_network_and_timeout_failures_are_safe(provider, error_type):
    def handler(request):
        if error_type is RetrievalTimeoutError:
            raise httpx.ReadTimeout("request URL includes no credentials")
        raise httpx.ConnectError("failure", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    inspector = (
        WikipediaInspector(client)
        if provider == "wikipedia"
        else OpenAlexInspector(client)
    )
    source = WIKI_REFERENCE if provider == "wikipedia" else OPENALEX_REFERENCE
    expected = error_type
    with pytest.raises(expected):
        inspector.inspect(source)
    client.close()


@pytest.mark.parametrize("provider", ["wikipedia", "openalex"])
def test_invalid_json_and_identity_mismatch_are_response_errors(provider):
    def bad_json(request):
        if provider == "wikipedia" and request.url.path.endswith("api.php"):
            return json_response(request, wiki_resolver())
        return httpx.Response(200, content=b"not-json", request=request)

    client = httpx.Client(transport=httpx.MockTransport(bad_json))
    inspector = (
        WikipediaInspector(client)
        if provider == "wikipedia"
        else OpenAlexInspector(client)
    )
    source = WIKI_REFERENCE if provider == "wikipedia" else OPENALEX_REFERENCE
    with pytest.raises(RetrievalResponseError, match="valid JSON"):
        inspector.inspect(source)
    client.close()

    if provider == "openalex":
        client = openalex_client(work=openalex_work(id="https://openalex.org/W999"))
        with pytest.raises(RetrievalResponseError, match="identity"):
            OpenAlexInspector(client).inspect(OPENALEX_REFERENCE)
        client.close()


def test_client_ownership_and_inspected_record_roundtrip():
    injected = wiki_client()
    WikipediaInspector(injected).close()
    assert not injected.is_closed
    inspected = WikipediaInspector(injected).inspect(WIKI_REFERENCE)
    restored = InspectedSource.model_validate_json(inspected.model_dump_json())
    assert restored == inspected
    injected.close()

    for inspector_type in (WikipediaInspector, OpenAlexInspector):
        owned = inspector_type()
        owned_client = owned._client
        owned.close()
        assert owned_client.is_closed


def test_openalex_missing_optional_metadata_and_unknown_vs_known_zero_usage():
    missing = openalex_work(
        doi=None,
        publication_year=None,
        publication_date=None,
        authorships=None,
        primary_location=None,
        open_access=None,
        is_retracted=None,
        abstract_inverted_index=None,
        locations=[],
    )
    client = openalex_client(work=missing)
    unknown = OpenAlexInspector(client).inspect(OPENALEX_REFERENCE)
    assert unknown.source.doi is None
    assert unknown.source.publication_year is None
    assert unknown.source.publication_date is None
    assert unknown.source.authors is None
    assert unknown.source.publication_source is None
    assert unknown.source.open_access is None
    assert unknown.source.is_retracted is None
    assert unknown.source.peer_review_status == "unknown"
    assert unknown.provider_usage_value is None
    assert unknown.provider_usage_unit is None
    client.close()

    client = openalex_client(headers={"X-RateLimit-Cost-USD": "0"})
    known_zero = OpenAlexInspector(client).inspect(OPENALEX_REFERENCE)
    assert str(known_zero.provider_usage_value) == "0"
    assert known_zero.provider_usage_unit == "USD"
    client.close()


def test_unexpected_programming_errors_propagate():
    def bug(request):
        raise RuntimeError("implementation bug")

    client = httpx.Client(transport=httpx.MockTransport(bug))
    with pytest.raises(RuntimeError, match="implementation bug"):
        OpenAlexInspector(client).inspect(OPENALEX_REFERENCE)
    client.close()

    client = httpx.Client(transport=httpx.MockTransport(bug))
    with pytest.raises(RuntimeError, match="implementation bug"):
        WikipediaInspector(client).inspect(WIKI_REFERENCE)
    client.close()
