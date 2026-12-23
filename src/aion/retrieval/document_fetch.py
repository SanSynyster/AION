"""Bounded retrieval for public HTML and PDF source locations."""

import socket
from collections.abc import Callable
from datetime import UTC, datetime
from ipaddress import IPv4Address, IPv6Address, ip_address
from math import isfinite
from re import compile as compile_regex
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from aion.retrieval.documents import SourceLocation
from aion.retrieval.errors import (
    DocumentSizeLimitError,
    RetrievalError,
    RetrievalHTTPError,
    UnsafeDocumentLocationError,
    UnsupportedDocumentError,
)
from aion.retrieval.http import DEFAULT_USER_AGENT, get_bounded, make_client

IPAddress = IPv4Address | IPv6Address
AddressResolver = Callable[[str], list[str | IPAddress]]
_HTML_SIGNATURE = compile_regex(
    r"^<(?:!doctype\s+html|html\b|head\b|body\b|main\b|article\b|div\b|p\b|section\b|meta\b|title\b|a\b|h[1-6]\b)",
    flags=2,
)
_REDIRECT_CODES = {301, 302, 303, 307, 308}
_SAFE_RESPONSE_HEADERS = {
    "etag",
    "last-modified",
    "content-language",
}
_SENSITIVE_QUERY_NAMES = {
    "api_key",
    "access_token",
    "auth",
    "authorization",
    "credential",
    "key",
    "password",
    "signature",
    "sig",
    "token",
    "x-amz-credential",
    "x-amz-signature",
    "x-amz-security-token",
}


class DocumentRetrievalConfig(BaseModel):
    """Small validated limits for one public document request/extraction."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    html_max_bytes: int = Field(default=5 * 1024 * 1024, ge=1, le=50 * 1024 * 1024)
    pdf_max_bytes: int = Field(default=20 * 1024 * 1024, ge=1, le=100 * 1024 * 1024)
    max_redirects: int = Field(default=5, ge=0, le=10)
    timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    max_pdf_pages: int = Field(default=100, ge=1, le=1000)
    max_extracted_characters: int = Field(default=250_000, ge=1, le=1_000_000)
    max_sections: int = Field(default=200, ge=1, le=1000)


class DocumentPayload(BaseModel):
    """In-memory bytes plus sanitized retrieval provenance; never auto-archived."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    requested_url: str = Field(min_length=1)
    final_url: str = Field(min_length=1)
    observed_media_type: str | None = None
    detected_format: Literal["html", "pdf"]
    body: bytes = Field(exclude=True)
    byte_count: int = Field(ge=0)
    retrieved_at: datetime
    response_status: int = Field(ge=200, le=299)
    redirect_count: int = Field(ge=0)
    request_http_statuses: tuple[int, ...]
    request_latencies_ms: tuple[float, ...]
    response_metadata: dict[str, str] = Field(default_factory=dict)
    source_location: SourceLocation

    @field_validator("retrieved_at")
    @classmethod
    def retrieval_time_is_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("retrieved_at must be timezone-aware")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def byte_count_matches_content(self):
        if self.byte_count != len(self.body):
            raise ValueError("byte_count must match decoded body length")
        expected_count = self.redirect_count + 1
        if len(self.request_http_statuses) != expected_count:
            raise ValueError(
                "request status count must match redirects plus final response"
            )
        if len(self.request_latencies_ms) != expected_count:
            raise ValueError(
                "request latency count must match redirects plus final response"
            )
        if any(status < 100 or status > 599 for status in self.request_http_statuses):
            raise ValueError("request statuses must be valid HTTP status codes")
        if self.request_http_statuses[-1] != self.response_status:
            raise ValueError("final request status must match response_status")
        if any(not isfinite(value) or value < 0 for value in self.request_latencies_ms):
            raise ValueError("request latencies must be finite and nonnegative")
        return self


def _default_resolver(host: str) -> list[IPAddress]:
    try:
        records = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror as error:
        raise UnsafeDocumentLocationError(
            "document", "document hostname did not resolve"
        ) from error
    return list({ip_address(row[4][0]) for row in records})


def validate_public_url(
    url: str, resolver: AddressResolver = _default_resolver
) -> None:
    """Reject malformed, credentialed, non-HTTP, or non-public destinations."""
    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as error:
        raise UnsafeDocumentLocationError(
            "document", "document URL is malformed"
        ) from error
    if parsed.scheme.lower() not in {"http", "https"}:
        raise UnsafeDocumentLocationError(
            "document", "only public HTTP and HTTPS document URLs are supported"
        )
    if not hostname or parsed.username is not None or parsed.password is not None:
        raise UnsafeDocumentLocationError(
            "document", "document URL must not contain credentials"
        )
    host = hostname.rstrip(".").lower()
    if host == "localhost" or host.endswith((".localhost", ".local")):
        raise UnsafeDocumentLocationError(
            "document", "local hostnames are not valid document destinations"
        )
    try:
        literal = ip_address(host)
    except ValueError:
        literal = None
    addresses = [literal] if literal is not None else resolver(host)
    if not addresses:
        raise UnsafeDocumentLocationError(
            "document", "document hostname did not resolve to a public address"
        )
    if any(not ip_address(str(address)).is_global for address in addresses):
        raise UnsafeDocumentLocationError(
            "document", "document destination resolves to a non-public address"
        )
    if port is not None and not 1 <= port <= 65535:
        raise UnsafeDocumentLocationError("document", "document URL port is invalid")


def sanitize_url(url: str) -> str:
    """Redact common credential/signature query values before retaining a URL."""
    parsed = urlsplit(url)
    safe_query = [
        (name, "[REDACTED]" if name.lower() in _SENSITIVE_QUERY_NAMES else value)
        for name, value in parse_qsl(parsed.query, keep_blank_values=True)
    ]
    return urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urlencode(safe_query), "")
    )


def detect_document_format(
    media_type: str | None, body: bytes
) -> Literal["html", "pdf"]:
    prefix = body[:8192].lstrip(b"\xef\xbb\xbf\x00\t\r\n ").lower()
    if prefix.startswith(b"%pdf-"):
        return "pdf"
    media = (media_type or "").split(";", maxsplit=1)[0].strip().lower()
    if media in {"text/html", "application/xhtml+xml"}:
        return "html"
    if _HTML_SIGNATURE.match(prefix.decode("ascii", errors="ignore")):
        return "html"
    raise UnsupportedDocumentError(
        "document", "response is not a supported HTML or PDF document"
    )


def _stream_limit(
    config: DocumentRetrievalConfig,
    headers,
    prefix: bytes,
) -> int:
    media = headers.get("Content-Type", "").split(";", maxsplit=1)[0].strip().lower()
    initial = prefix.lstrip(b"\xef\xbb\xbf\x00\t\r\n ").lower()
    if initial.startswith(b"%pdf-"):
        return config.pdf_max_bytes
    if _HTML_SIGNATURE.match(initial.decode("ascii", errors="ignore")):
        return config.html_max_bytes
    if media == "application/pdf":
        return config.pdf_max_bytes
    if media in {"text/html", "application/xhtml+xml"}:
        return config.html_max_bytes
    # Unknown signatures are bounded by the larger supported type until detected.
    return max(config.html_max_bytes, config.pdf_max_bytes)


class DocumentFetcher:
    """Fetch one validated public source location with bounded bytes and redirects."""

    provider = "document"

    def __init__(
        self,
        client: httpx.Client | None = None,
        *,
        config: DocumentRetrievalConfig | None = None,
        resolver: AddressResolver = _default_resolver,
    ) -> None:
        self.config = config or DocumentRetrievalConfig()
        if client is not None:
            credential_headers = {
                "authorization",
                "proxy-authorization",
                "cookie",
                "x-api-key",
                "api-key",
                "x-auth-token",
            }
            if (
                client.auth is not None
                or any(name.lower() in credential_headers for name in client.headers)
                or bool(client.cookies)
            ):
                raise UnsafeDocumentLocationError(
                    "document",
                    "document client must not carry default credentials or cookies",
                )
        self._owns_client = client is None
        self._client = client or make_client(
            timeout=self.config.timeout_seconds,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        )
        self._resolver = resolver
        self.last_request_count = 0
        self.last_request_http_statuses: tuple[int, ...] = ()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def fetch(self, location: SourceLocation) -> DocumentPayload:
        # Validate every destination, including each redirect, before any request.
        current_url = location.url
        requested_url = current_url
        redirects = 0
        request_statuses: list[int] = []
        request_latencies: list[float] = []
        self.last_request_count = 0
        self.last_request_http_statuses = ()
        while True:
            validate_public_url(current_url, self._resolver)
            self.last_request_count += 1
            try:
                response = get_bounded(
                    self._client,
                    self.provider,
                    current_url,
                    params=None,
                    max_bytes=lambda headers, prefix: _stream_limit(
                        self.config, headers, prefix
                    ),
                    accept="text/html, application/xhtml+xml, application/pdf;q=0.9, */*;q=0.1",
                    timeout=self.config.timeout_seconds,
                    follow_redirects=False,
                    size_limit_error=DocumentSizeLimitError,
                )
            except RetrievalError as error:
                if error.status_code is not None:
                    request_statuses.append(error.status_code)
                    self.last_request_http_statuses = tuple(request_statuses)
                raise
            request_statuses.append(response.status_code)
            request_latencies.append(response.elapsed_ms)
            self.last_request_http_statuses = tuple(request_statuses)
            if response.status_code in _REDIRECT_CODES:
                destination = response.headers.get("Location")
                if not destination:
                    raise RetrievalHTTPError(
                        self.provider,
                        "document redirect omitted a location",
                        status_code=response.status_code,
                    )
                if redirects >= self.config.max_redirects:
                    raise RetrievalHTTPError(
                        self.provider,
                        "document exceeded the configured redirect limit",
                        status_code=response.status_code,
                    )
                current_url = urljoin(current_url, destination)
                redirects += 1
                continue
            media_type = response.headers.get("Content-Type")
            detected_format = detect_document_format(media_type, response.body)
            selected_cap = (
                self.config.pdf_max_bytes
                if detected_format == "pdf"
                else self.config.html_max_bytes
            )
            if len(response.body) > selected_cap:
                raise DocumentSizeLimitError(
                    self.provider,
                    f"document exceeded configured {selected_format_limit(detected_format, self.config)}-byte limit",
                )
            now = datetime.now(UTC)
            safe_final_url = sanitize_url(current_url)
            safe_requested_url = sanitize_url(requested_url)
            safe_location = location.model_copy(update={"url": safe_requested_url})
            metadata = {
                key: value
                for key, value in response.headers.items()
                if key.lower() in _SAFE_RESPONSE_HEADERS
            }
            return DocumentPayload(
                requested_url=safe_requested_url,
                final_url=safe_final_url,
                observed_media_type=media_type,
                detected_format=detected_format,
                body=response.body,
                byte_count=len(response.body),
                retrieved_at=now,
                response_status=response.status_code,
                redirect_count=redirects,
                request_http_statuses=tuple(request_statuses),
                request_latencies_ms=tuple(request_latencies),
                response_metadata=metadata,
                source_location=safe_location,
            )


def selected_format_limit(detected_format: str, config: DocumentRetrievalConfig) -> int:
    return config.pdf_max_bytes if detected_format == "pdf" else config.html_max_bytes
