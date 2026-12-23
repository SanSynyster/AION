from collections.abc import Callable, Mapping
from dataclasses import dataclass
from time import perf_counter

import httpx

from aion.retrieval.errors import (
    RetrievalAccessError,
    RetrievalError,
    RetrievalHTTPError,
    RetrievalNetworkError,
    RetrievalRateLimitError,
    RetrievalResponseError,
    RetrievalTimeoutError,
)

DEFAULT_TIMEOUT = 15.0
# The project contact is configured by the caller; do not invent one here.
DEFAULT_USER_AGENT = "AION/0.1"


@dataclass(frozen=True)
class BoundedResponse:
    status_code: int
    headers: Mapping[str, str]
    body: bytes
    elapsed_ms: float


def make_client(
    *, timeout: float = DEFAULT_TIMEOUT, headers: Mapping[str, str] | None = None
) -> httpx.Client:
    """Create an internally owned client; providers close only clients they create."""
    return httpx.Client(timeout=timeout, headers=dict(headers or {}))


def raise_for_provider_status(provider: str, response: httpx.Response) -> None:
    status = response.status_code
    if status < 400:
        return
    if status == 429:
        raise RetrievalRateLimitError(
            provider,
            "provider rate or usage limit reached",
            retry_after=response.headers.get("Retry-After"),
        )
    if status in (401, 403):
        raise RetrievalAccessError(
            provider, "authentication or access denied", status_code=status
        )
    raise RetrievalHTTPError(
        provider, f"provider returned HTTP {status}", status_code=status
    )


def get_json(
    client: httpx.Client, provider: str, url: str, *, params: dict[str, object]
):
    """GET JSON while translating only known transport/format errors."""
    try:
        response = client.get(
            url,
            params=params,
            headers={"User-Agent": DEFAULT_USER_AGENT, "Accept": "application/json"},
        )
    except httpx.TimeoutException as error:
        raise RetrievalTimeoutError(provider, "request timed out") from error
    except httpx.RequestError as error:
        raise RetrievalNetworkError(provider, "network request failed") from error
    raise_for_provider_status(provider, response)
    try:
        return response.json()
    except (ValueError, UnicodeDecodeError) as error:
        raise RetrievalResponseError(
            provider, "response was not valid JSON", status_code=response.status_code
        ) from error


def get_bounded(
    client: httpx.Client,
    provider: str,
    url: str,
    *,
    params: dict[str, object] | None = None,
    max_bytes: int | Callable[[Mapping[str, str], bytes], int],
    accept: str = "application/json",
    timeout: float | None = None,
    follow_redirects: bool | None = None,
    size_limit_error: type[RetrievalError] = RetrievalResponseError,
) -> BoundedResponse:
    """Stream a response with a hard decoded-byte cap and safe transport errors."""
    started = perf_counter()
    try:
        request_options: dict[str, object] = {
            "params": params,
            "headers": {"User-Agent": DEFAULT_USER_AGENT, "Accept": accept},
        }
        if timeout is not None:
            request_options["timeout"] = timeout
        if follow_redirects is not None:
            request_options["follow_redirects"] = follow_redirects
        with client.stream("GET", url, **request_options) as response:
            raise_for_provider_status(provider, response)
            body = bytearray()
            for chunk in response.iter_bytes(chunk_size=64 * 1024):
                prefix = bytes(body[:8192])
                limit = (
                    max_bytes(response.headers, prefix)
                    if callable(max_bytes)
                    else max_bytes
                )
                if len(body) + len(chunk) > limit:
                    raise size_limit_error(
                        provider,
                        f"response exceeded configured {limit}-byte limit",
                        status_code=response.status_code,
                    )
                body.extend(chunk)
            return BoundedResponse(
                response.status_code,
                response.headers,
                bytes(body),
                (perf_counter() - started) * 1000,
            )
    except httpx.TimeoutException as error:
        raise RetrievalTimeoutError(provider, "request timed out") from error
    except httpx.RequestError as error:
        raise RetrievalNetworkError(provider, "network request failed") from error
