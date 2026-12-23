"""Offline retrieval, HTML/PDF extraction, and assembly tests."""

from io import BytesIO

import httpx
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from aion.retrieval import (
    ContentSection,
    DocumentExtractionError,
    DocumentFetcher,
    DocumentPayload,
    DocumentRetrievalConfig,
    DocumentSizeLimitError,
    InspectedSource,
    LocationSelection,
    RetrievalAccessError,
    RetrievalHTTPError,
    RetrievalNetworkError,
    RetrievalRateLimitError,
    RetrievalTimeoutError,
    SourceLocation,
    SourceReference,
    UnsafeDocumentLocationError,
    UnsupportedDocumentError,
    assemble_document_inspection,
    extract_html,
    extract_pdf,
    preserve_document_failure,
    sanitize_url,
    select_document_location,
    validate_public_url,
)

PUBLIC_RESOLVER = lambda _host: ["93.184.216.34"]


def location(
    url="https://docs.example/article",
    *,
    fmt="html",
    access="provider_reported_open",
    kind="repository_copy",
    license="cc-by",
    version="published_version",
):
    return SourceLocation(
        url=url,
        location_type=kind,
        expected_format=fmt,
        access_status=access,
        license=license,
        version=version,
        provenance="Synthetic fixture location",
    )


def document_payload(
    body,
    *,
    fmt="html",
    media="text/html",
    url="https://docs.example/article",
    headers=None,
):
    source_location = location(url, fmt=fmt)
    return DocumentPayload(
        requested_url=url,
        final_url=url,
        observed_media_type=media,
        detected_format=fmt,
        body=body,
        byte_count=len(body),
        retrieved_at="2026-12-16T12:00:00Z",
        response_status=200,
        redirect_count=0,
        request_http_statuses=(200,),
        request_latencies_ms=(1.0,),
        response_metadata=headers or {},
        source_location=source_location,
    )


def pdf_bytes(pages: list[str | None], *, password: str | None = None) -> bytes:
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=300, height=300)
        if text:
            font = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            font_ref = writer._add_object(font)
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
            )
            stream = DecodedStreamObject()
            safe_text = text.replace("(", "\\(").replace(")", "\\)")
            stream.set_data(f"BT /F1 12 Tf 40 240 Td ({safe_text}) Tj ET".encode())
            page[NameObject("/Contents")] = writer._add_object(stream)
    if password:
        writer.encrypt(password)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def http_client(handler, *, events=None):
    kwargs = {"transport": httpx.MockTransport(handler)}
    if events:
        kwargs["event_hooks"] = events
    return httpx.Client(**kwargs)


def test_fetch_html_with_redirect_sanitizes_urls_and_keeps_safe_metadata():
    calls = []

    def handler(request):
        calls.append(request)
        if request.url.path == "/start":
            return httpx.Response(
                302,
                headers={"Location": "https://repo.example/final?token=secret"},
                request=request,
            )
        return httpx.Response(
            200,
            content=b"<html><main><p>Document text</p></main></html>",
            headers={
                "Content-Type": "text/html; charset=utf-8",
                "Content-Length": "1",
                "ETag": "fixture-tag",
                "Set-Cookie": "secret=session",
            },
            request=request,
        )

    client = http_client(handler)
    fetcher = DocumentFetcher(client, resolver=PUBLIC_RESOLVER)
    payload = fetcher.fetch(location("https://docs.example/start?api_key=secret"))
    assert len(calls) == 2
    assert payload.detected_format == "html"
    assert payload.byte_count == len(payload.body)
    assert payload.redirect_count == 1
    assert payload.request_http_statuses == (302, 200)
    assert len(payload.request_latencies_ms) == 2
    assert payload.requested_url.endswith("api_key=%5BREDACTED%5D")
    assert payload.final_url.endswith("token=%5BREDACTED%5D")
    assert payload.response_metadata == {"etag": "fixture-tag"}
    assert "secret" not in payload.model_dump_json()
    assert "Set-Cookie" not in payload.model_dump_json()
    assert payload.retrieved_at.utcoffset().total_seconds() == 0
    client.close()


def test_fetch_pdf_with_wrong_media_type_and_pdf_signature():
    pdf = pdf_bytes(["A small PDF"])
    client = http_client(
        lambda request: httpx.Response(
            200,
            content=pdf,
            headers={"Content-Type": "application/octet-stream"},
            request=request,
        )
    )
    payload = DocumentFetcher(client, resolver=PUBLIC_RESOLVER).fetch(
        location("https://docs.example/file", fmt="unknown")
    )
    assert payload.detected_format == "pdf"
    assert payload.observed_media_type == "application/octet-stream"
    client.close()


@pytest.mark.parametrize("content_length", ["1", None])
def test_fetch_enforces_html_byte_cap_with_or_without_content_length(content_length):
    html = b"<html><main>" + b"x" * 200 + b"</main></html>"

    def handler(request):
        headers = {"Content-Type": "text/html"}
        if content_length is not None:
            headers["Content-Length"] = content_length
        return httpx.Response(200, content=html, headers=headers, request=request)

    client = http_client(handler)
    config = DocumentRetrievalConfig(html_max_bytes=64, pdf_max_bytes=1024)
    with pytest.raises(DocumentSizeLimitError, match="64-byte"):
        DocumentFetcher(client, config=config, resolver=PUBLIC_RESOLVER).fetch(
            location()
        )
    client.close()


def test_fetch_rejects_unsupported_format_and_mislabelled_pdf_login_html():
    client = http_client(
        lambda request: httpx.Response(
            200,
            content=b"\x89PNG\r\n",
            headers={"Content-Type": "image/png"},
            request=request,
        )
    )
    with pytest.raises(UnsupportedDocumentError):
        DocumentFetcher(client, resolver=PUBLIC_RESOLVER).fetch(location())
    client.close()

    html = b"<!doctype html><html><title>Sign in</title><body>Sign in to continue</body></html>"
    client = http_client(
        lambda request: httpx.Response(
            200,
            content=html,
            headers={"Content-Type": "application/pdf"},
            request=request,
        )
    )
    payload = DocumentFetcher(client, resolver=PUBLIC_RESOLVER).fetch(
        location(fmt="pdf")
    )
    assert payload.detected_format == "html"
    result = extract_html(payload)
    assert result.content_availability == "content_unavailable"
    client.close()


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://docs.example/a",
        "https://user:pass@docs.example/a",
        "http://localhost/a",
        "http://127.0.0.1/a",
        "http://[::1]/a",
    ],
)
def test_public_url_validation_rejects_local_and_credentialed_destinations(url):
    with pytest.raises(UnsafeDocumentLocationError):
        validate_public_url(url, PUBLIC_RESOLVER)


@pytest.mark.parametrize(
    "address",
    ["10.0.0.2", "169.254.10.2", "192.168.1.10", "::1", "fc00::1", "fe80::1"],
)
def test_public_url_validation_rejects_nonpublic_dns_answers(address):
    with pytest.raises(UnsafeDocumentLocationError):
        validate_public_url("https://docs.example/page", lambda _host: [address])


def test_private_redirect_is_rejected_before_following():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            302, headers={"Location": "http://127.0.0.1/admin"}, request=request
        )

    client = http_client(handler)
    with pytest.raises(UnsafeDocumentLocationError):
        DocumentFetcher(client, resolver=PUBLIC_RESOLVER).fetch(location())
    assert len(calls) == 1
    client.close()


def test_redirect_limit_is_enforced():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            302, headers={"Location": f"/r{len(calls)}"}, request=request
        )

    client = http_client(handler)
    fetcher = DocumentFetcher(
        client,
        config=DocumentRetrievalConfig(max_redirects=1),
        resolver=PUBLIC_RESOLVER,
    )
    with pytest.raises(RetrievalHTTPError, match="redirect limit"):
        fetcher.fetch(location())
    assert len(calls) == 2
    client.close()


@pytest.mark.parametrize(
    ("status", "headers", "error"),
    [
        (403, {}, RetrievalAccessError),
        (429, {"Retry-After": "4"}, RetrievalRateLimitError),
        (503, {}, RetrievalHTTPError),
    ],
)
def test_http_access_rate_limit_and_server_failures(status, headers, error):
    client = http_client(
        lambda request: httpx.Response(status, headers=headers, request=request)
    )
    with pytest.raises(error) as caught:
        DocumentFetcher(client, resolver=PUBLIC_RESOLVER).fetch(location())
    if isinstance(caught.value, RetrievalRateLimitError):
        assert caught.value.retry_after == "4"
    client.close()


@pytest.mark.parametrize("error", [RetrievalNetworkError, RetrievalTimeoutError])
def test_network_and_timeout_errors(error):
    def handler(request):
        if error is RetrievalTimeoutError:
            raise httpx.ReadTimeout("hidden request details", request=request)
        raise httpx.ConnectError("offline", request=request)

    client = http_client(handler)
    with pytest.raises(error):
        DocumentFetcher(client, resolver=PUBLIC_RESOLVER).fetch(location())
    client.close()


def test_fetch_explicit_timeout_and_injected_client_ownership():
    client = http_client(
        lambda request: httpx.Response(
            200,
            content=b"<p>ok</p>",
            headers={"Content-Type": "text/html"},
            request=request,
        )
    )
    DocumentFetcher(
        client,
        config=DocumentRetrievalConfig(timeout_seconds=4.0),
        resolver=PUBLIC_RESOLVER,
    ).close()
    assert not client.is_closed
    client_with_auth = httpx.Client(
        transport=httpx.MockTransport(lambda request: pytest.fail("must not request")),
        headers={"Authorization": "Bearer hidden"},
    )
    with pytest.raises(UnsafeDocumentLocationError, match="credentials"):
        DocumentFetcher(client_with_auth, resolver=PUBLIC_RESOLVER)
    client_with_auth.close()
    owned = DocumentFetcher()
    internal_client = owned._client
    owned.close()
    assert internal_client.is_closed
    client.close()


def test_invalid_config_fails_before_network_and_unexpected_errors_propagate():
    with pytest.raises(ValueError):
        DocumentRetrievalConfig(html_max_bytes=True)
    requests = []
    client = http_client(lambda request: requests.append(request))
    with pytest.raises(UnsafeDocumentLocationError):
        DocumentFetcher(client, resolver=PUBLIC_RESOLVER).fetch(
            location("http://127.0.0.1/internal")
        )
    assert not requests
    client.close()

    def implementation_bug(request):
        raise RuntimeError("programming error")

    client = http_client(implementation_bug)
    with pytest.raises(RuntimeError, match="programming error"):
        DocumentFetcher(client, resolver=PUBLIC_RESOLVER).fetch(location())
    client.close()


def test_html_extraction_prefers_main_preserves_order_and_marks_omissions():
    html = b"""<!doctype html><html><head><title>Example science article</title>
      <script>runSecret()</script><style>.hidden{display:none}</style></head><body>
      <nav>Site navigation</nav><p>Landing teaser outside main.</p>
      <main><article><h1>Example science article</h1><p>Intro &amp; <a href='/x'>visible link</a>.</p>
      <h2>Methods</h2><p>First paragraph.</p><ul><li>First item</li><li>Second item</li></ul>
      <h3>Analysis</h3><blockquote>Observed quote.</blockquote><table><tr><td>Omitted table</td></tr></table>
      <math>omitted math</math><figure><img src='x'><figcaption>Omitted image caption</figcaption></figure>
      </article></main></body></html>"""
    result = extract_html(document_payload(html))
    assert result.document_title == "Example science article"
    assert result.content_availability == "partial_document_content"
    assert [item.heading for item in result.sections] == [
        "Example science article",
        "Example science article › Methods",
        "Example science article › Methods › Analysis",
    ]
    text = " ".join(item.text for item in result.sections)
    assert "Intro & visible link." in text
    assert (
        text.index("First paragraph")
        < text.index("First item")
        < text.index("Second item")
    )
    for omitted in (
        "runSecret",
        "Site navigation",
        "Landing teaser",
        "Omitted table",
        "omitted math",
        "Omitted image",
    ):
        assert omitted not in text
    assert any("table" in item for item in result.limitations)
    assert any("mathematical" in item for item in result.limitations)
    assert any("Image/figure" in item for item in result.limitations)


def test_html_without_headings_empty_page_and_access_gate():
    no_headings = extract_html(
        document_payload(
            b"<main><p>Simple &copy; paragraph.</p><ul><li>Point</li></ul></main>"
        )
    )
    assert no_headings.sections[0].heading is None
    assert "©" in no_headings.sections[0].text
    assert no_headings.document_title is None
    empty = extract_html(
        document_payload(b"<html><body><nav>Links</nav></body></html>")
    )
    assert empty.content_availability == "content_unavailable"
    gate = extract_html(
        document_payload(
            b"<html><title>Access denied</title><main>Access denied</main></html>"
        )
    )
    assert gate.content_availability == "content_unavailable"
    assert gate.sections == ()


def test_html_character_and_section_bounds_are_explicit():
    html = b"<main><h2>A</h2><p>12345678</p><h2>B</h2><p>abcdefgh</p></main>"
    config = DocumentRetrievalConfig(max_extracted_characters=6, max_sections=1)
    result = extract_html(document_payload(html), config=config)
    assert result.retained_character_count == 6
    assert result.sections[0].text == "123456"
    assert result.sections[0].truncated
    assert result.truncated
    assert result.content_availability == "partial_document_content"


def test_pdf_page_text_and_physical_page_references():
    payload = document_payload(
        pdf_bytes(["First page words", None, "Third page words"]),
        fmt="pdf",
        media="application/pdf",
        url="https://repo.example/paper.pdf",
    )
    result = extract_pdf(payload)
    assert result.page_count == 3
    assert result.pages_processed == 3
    assert [section.page_start for section in result.sections] == [1, 3]
    assert [section.page_end for section in result.sections] == [1, 3]
    assert [section.text for section in result.sections] == [
        "First page words",
        "Third page words",
    ]
    assert all(section.section_type == "document_text" for section in result.sections)
    assert any(
        "Pages with no extracted text: [2]" in item for item in result.limitations
    )
    assert result.content_availability == "partial_document_content"


def test_pdf_page_and_character_bounds_and_truncation():
    pdf = pdf_bytes(["one two three", "four five six", "seven eight"])
    payload = document_payload(pdf, fmt="pdf", media="application/pdf")
    pages = extract_pdf(payload, config=DocumentRetrievalConfig(max_pdf_pages=2))
    assert pages.page_count == 3
    assert pages.pages_processed == 2
    assert pages.truncated
    assert pages.sections[-1].truncated
    assert any("2 of 3 pages" in item for item in pages.limitations)
    chars = extract_pdf(
        payload, config=DocumentRetrievalConfig(max_extracted_characters=5)
    )
    assert chars.sections[0].text == "one t"
    assert chars.sections[0].truncated
    assert chars.retained_character_count == 5
    assert chars.extracted_character_count == len("one two three")


def test_pdf_textless_encrypted_and_malformed_are_explicit():
    blank_payload = document_payload(
        pdf_bytes([None, None]), fmt="pdf", media="application/pdf"
    )
    blank = extract_pdf(blank_payload)
    assert blank.content_availability == "content_unavailable"
    assert blank.sections == ()
    assert any("Scanned pages may require OCR" in item for item in blank.limitations)
    encrypted = extract_pdf(
        document_payload(
            pdf_bytes(["secret"], password="pw"), fmt="pdf", media="application/pdf"
        )
    )
    assert encrypted.content_availability == "content_unavailable"
    assert any("encrypted" in item for item in encrypted.limitations)
    with pytest.raises(DocumentExtractionError):
        extract_pdf(
            document_payload(b"%PDF-1.7 malformed", fmt="pdf", media="application/pdf")
        )


def test_location_selection_prefers_open_pdf_and_rejects_closed_or_unknown_format():
    source = InspectedSource(
        source=SourceReference(
            provider="openalex",
            provider_source_id="W123",
            title="Synthetic paper",
            canonical_url="https://openalex.org/W123",
        ),
        retrieval_method="provider_inspection",
        content_availability="metadata_only",
        locations=(
            location(
                "https://publisher.example/closed.pdf",
                fmt="pdf",
                access="provider_reported_closed",
                kind="publisher_page",
            ),
            location("https://repo.example/unknown", fmt="unknown", access="unknown"),
            location(
                "https://repo.example/open.pdf",
                fmt="pdf",
                access="provider_reported_open",
                kind="repository_copy",
                version="accepted_manuscript",
            ),
        ),
    )
    selection = select_document_location(source)
    assert selection.location.url.endswith("open.pdf")
    assert "not a successful access check" in selection.rationale
    assert (
        select_document_location(
            source.model_copy(
                update={
                    "locations": (
                        location(
                            "https://host.example/unknown",
                            fmt="unknown",
                            access="unknown",
                        ),
                    )
                }
            )
        )
        is None
    )


def test_assembly_preserves_identity_and_abstract_and_failure_preserves_content():
    source = SourceReference(
        provider="openalex",
        provider_source_id="https://openalex.org/W3013550390",
        title="Synthetic work",
        canonical_url="https://openalex.org/W3013550390",
        source_type="article",
        peer_review_status="unknown",
    )
    base = InspectedSource(
        source=source,
        retrieval_method="provider_inspection",
        content_availability="abstract_available",
        sections=(
            ContentSection(
                section_id="abstract", section_type="abstract", text="Previous abstract"
            ),
        ),
        locations=(location("https://repo.example/paper.pdf", fmt="pdf"),),
    )
    failure = preserve_document_failure(
        base, RetrievalAccessError("document", "denied", status_code=403)
    )
    assert failure.content_availability == "abstract_available"
    assert failure.sections[0].text == "Previous abstract"
    assert "HTTP status: 403" in failure.limitations[-1]
    assert "https://" not in failure.limitations[-1]

    payload = document_payload(
        b"<html><main><h1>Different title</h1><p>Text.</p></main></html>"
    )
    extraction = extract_html(payload)
    selection = LocationSelection(
        location=base.locations[0], rationale="synthetic selection"
    )
    combined = assemble_document_inspection(base, selection, payload, extraction)
    assert combined.source.provider_scoped_identity == source.provider_scoped_identity
    assert combined.source.peer_review_status == "unknown"
    assert combined.sections[0].section_type == "abstract"
    assert combined.sections[-1].source_location_url == payload.final_url
    assert combined.content_availability == "partial_document_content"
    assert combined.document_title_matches_source is False
    assert any("not independently verified" in item for item in combined.limitations)
    assert InspectedSource.model_validate_json(combined.model_dump_json()) == combined


def test_signed_location_credentials_are_redacted_from_payload_and_combined_source():
    original = location(
        "https://repo.example/paper.pdf?token=private&download=1", fmt="pdf"
    )
    assert "private" not in sanitize_url(original.url)
    client = http_client(
        lambda request: httpx.Response(
            200,
            content=pdf_bytes(["Public content"]),
            headers={"Content-Type": "application/pdf"},
            request=request,
        )
    )
    payload = DocumentFetcher(client, resolver=PUBLIC_RESOLVER).fetch(original)
    assert "private" not in payload.model_dump_json()
    assert "download=1" in payload.final_url
    client.close()
