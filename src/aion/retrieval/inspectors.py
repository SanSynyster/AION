"""Provider-native Wikipedia and OpenAlex source inspectors."""

import json
import os
import re
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from html.parser import HTMLParser
from typing import ClassVar
from urllib.parse import quote, unquote, urlparse

import httpx

from aion.retrieval.documents import (
    ContentSection,
    InspectedSource,
    SourceLocation,
    SourceReference,
)
from aion.retrieval.errors import RetrievalHTTPError, RetrievalResponseError
from aion.retrieval.http import (
    DEFAULT_TIMEOUT,
    DEFAULT_USER_AGENT,
    get_bounded,
    make_client,
)
from aion.retrieval.inspection import SourceInspector
from aion.retrieval.openalex import reconstruct_abstract

WIKIPEDIA_JSON_LIMIT = 2 * 1024 * 1024
WIKIPEDIA_TEXT_LIMIT = 200_000
WIKIPEDIA_SECTION_LIMIT = 100
OPENALEX_JSON_LIMIT = 2 * 1024 * 1024


def _json_body(provider: str, body: bytes) -> object:
    try:
        return json.loads(body)
    except (ValueError, UnicodeDecodeError) as error:
        raise RetrievalResponseError(provider, "response was not valid JSON") from error


def _aware_date(value: object):
    if not isinstance(value, str):
        return None
    try:
        from datetime import date

        return date.fromisoformat(value)
    except ValueError:
        return None


def _aware_datetime(value: object):
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(UTC)


class _ArticleParser(HTMLParser):
    """Extract prose and observed headings; skip clearly non-prose markup."""

    ignored_tags: ClassVar[set[str]] = {
        "script",
        "style",
        "table",
        "math",
        "figure",
        "img",
        "sup",
    }
    void_tags: ClassVar[set[str]] = {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
    block_tags: ClassVar[set[str]] = {
        "p",
        "li",
        "div",
        "blockquote",
        "pre",
        "dd",
        "dt",
        "br",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._ignored_depth = 0
        self._current: list[str] = []
        self._heading_parts: list[str] | None = None
        self._heading_stack: list[str] = []
        self._active_heading: str | None = None
        self.sections: list[tuple[str | None, str]] = []

    def _flush(self) -> None:
        text = " ".join("".join(self._current).split())
        if text:
            self.sections.append((self._active_heading, text))
        self._current = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        classes = set(dict(attrs).get("class", "").split())
        if self._ignored_depth:
            if tag not in self.void_tags:
                self._ignored_depth += 1
            return
        if tag in self.ignored_tags or classes.intersection(
            {"mw-editsection", "reference", "reflist", "navbox", "metadata"}
        ):
            if tag not in self.void_tags:
                self._ignored_depth = 1
            return
        if (
            len(tag) == 2
            and tag[0] == "h"
            and tag[1].isdigit()
            and 1 <= int(tag[1]) <= 6
        ):
            self._flush()
            self._heading_parts = []
            self._heading_level = int(tag[1])
        elif tag in self.block_tags:
            self._current.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if self._ignored_depth:
            self._ignored_depth -= 1
            return
        if (
            self._heading_parts is not None
            and len(tag) == 2
            and tag[0] == "h"
            and tag[1].isdigit()
        ):
            title = " ".join("".join(self._heading_parts).split())
            level = self._heading_level
            if title:
                self._heading_stack = self._heading_stack[: max(0, level - 2)]
                self._heading_stack.append(title)
                self._active_heading = " › ".join(self._heading_stack)
            self._heading_parts = None
            self._current.append(" ")
        elif tag in self.block_tags:
            self._current.append(" ")

    def handle_data(self, data: str) -> None:
        if self._ignored_depth:
            return
        if self._heading_parts is not None:
            self._heading_parts.append(data)
        else:
            self._current.append(data)


def _article_sections(
    html: str, canonical_url: str
) -> tuple[tuple[ContentSection, ...], bool, int]:
    parser = _ArticleParser()
    parser.feed(html)
    parser.close()
    parser._flush()
    full_sections = parser.sections
    emitted: list[ContentSection] = []
    remaining = WIKIPEDIA_TEXT_LIMIT
    truncated = False
    for index, (heading, text) in enumerate(full_sections):
        if len(emitted) >= WIKIPEDIA_SECTION_LIMIT or remaining <= 0:
            truncated = True
            break
        piece = text[:remaining]
        is_truncated = len(piece) < len(text)
        emitted.append(
            ContentSection(
                section_id=f"article-section-{index + 1}",
                section_type="article_section",
                heading=heading,
                text=piece,
                source_location_url=canonical_url,
                truncated=is_truncated,
            )
        )
        remaining -= len(piece)
        if is_truncated:
            truncated = True
            break
    if len(full_sections) > len(emitted):
        truncated = True
    if truncated and emitted and not emitted[-1].truncated:
        emitted[-1] = emitted[-1].model_copy(update={"truncated": True})
    return tuple(emitted), truncated, sum(len(section.text) for section in emitted)


def _source_title_key(source: SourceReference) -> str | None:
    parsed = urlparse(source.canonical_url)
    if parsed.scheme != "https" or parsed.netloc.lower() != "en.wikipedia.org":
        return None
    prefix = "/wiki/"
    if not parsed.path.startswith(prefix):
        return None
    return unquote(parsed.path[len(prefix) :]).replace("_", " ") or None


class WikipediaInspector(SourceInspector):
    """Resolve a Wikipedia page ID, then inspect its REST-rendered HTML."""

    provider = "wikipedia"
    resolver_endpoint = "https://en.wikipedia.org/w/api.php"
    endpoint = "https://en.wikipedia.org/w/rest.php/v1/page"

    def __init__(
        self, client: httpx.Client | None = None, *, timeout: float = DEFAULT_TIMEOUT
    ) -> None:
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

    def inspect(self, source: SourceReference) -> InspectedSource:
        if source.provider != self.provider:
            raise ValueError("WikipediaInspector requires a Wikipedia SourceReference")
        if not re.fullmatch(r"[0-9]+", source.provider_source_id):
            raise ValueError("Wikipedia source ID must be a numeric page ID")

        title_hint = _source_title_key(source)
        resolver = get_bounded(
            self._client,
            self.provider,
            self.resolver_endpoint,
            params={
                "action": "query",
                "format": "json",
                "formatversion": 2,
                "pageids": source.provider_source_id,
                "prop": "info",
                "redirects": 1,
            },
            max_bytes=256 * 1024,
        )
        resolver_data = _json_body(self.provider, resolver.body)
        query = resolver_data.get("query") if isinstance(resolver_data, dict) else None
        pages = query.get("pages") if isinstance(query, dict) else None
        if not isinstance(pages, list) or not pages or not isinstance(pages[0], dict):
            raise RetrievalResponseError(
                self.provider, "page ID resolution was malformed"
            )
        page = pages[0]
        page_id = page.get("pageid")
        title = page.get("title")
        if page.get("missing") is not None or not isinstance(title, str):
            raise RetrievalHTTPError(
                self.provider, "Wikipedia page was not found", status_code=404
            )
        if isinstance(page_id, bool) or not isinstance(page_id, int):
            raise RetrievalResponseError(
                self.provider, "page ID resolver omitted a valid ID"
            )
        redirects = query.get("redirects", [])
        explicit_redirect = isinstance(redirects, list) and any(
            isinstance(item, dict)
            and isinstance(item.get("from"), str)
            and isinstance(item.get("to"), str)
            and item["to"] == title
            for item in redirects
        )
        if str(page_id) != source.provider_source_id and not explicit_redirect:
            raise RetrievalResponseError(
                self.provider, "resolved page ID does not match request"
            )
        if (
            title_hint
            and title_hint.casefold() != title.casefold()
            and not explicit_redirect
        ):
            # A URL slug is a routing hint, not authority to change the requested ID.
            raise RetrievalResponseError(
                self.provider, "page title did not match the source reference"
            )

        html_response = get_bounded(
            self._client,
            self.provider,
            f"{self.endpoint}/{quote(title.replace(' ', '_'), safe='_():,-')}/with_html",
            params=None,
            max_bytes=WIKIPEDIA_JSON_LIMIT,
        )
        data = _json_body(self.provider, html_response.body)
        if not isinstance(data, dict) or not isinstance(data.get("html"), str):
            raise RetrievalResponseError(
                self.provider, "article response omitted HTML content"
            )
        resolved_id = data.get("id")
        resolved_title = data.get("title")
        key = data.get("key")
        if (
            isinstance(resolved_id, bool)
            or not isinstance(resolved_id, int)
            or resolved_id != page_id
            or not isinstance(resolved_title, str)
        ):
            raise RetrievalResponseError(
                self.provider, "article response identity did not match resolved page"
            )
        if isinstance(key, str) and key:
            canonical_url = f"https://en.wikipedia.org/wiki/{quote(key, safe='()_,-')}"
        else:
            canonical_url = f"https://en.wikipedia.org/wiki/{quote(resolved_title.replace(' ', '_'), safe='()_,-')}"

        now = datetime.now(UTC)
        latest = data.get("latest") if isinstance(data.get("latest"), dict) else {}
        license_data = (
            data.get("license") if isinstance(data.get("license"), dict) else {}
        )
        license_value = license_data.get("url")
        if not isinstance(license_value, str):
            license_value = license_data.get("title")
        resolved = SourceReference(
            provider=self.provider,
            provider_source_id=str(resolved_id),
            title=resolved_title,
            canonical_url=canonical_url,
            source_type="encyclopedia_page",
        )
        sections, truncated, _char_count = _article_sections(
            data["html"], canonical_url
        )
        if not sections:
            raise RetrievalResponseError(
                self.provider, "article HTML contained no readable text"
            )
        limitations = [
            "Rendered article HTML was converted to readable prose; tables, math, images, reference apparatus, and visual layout are not represented."
        ]
        if truncated:
            limitations.append(
                f"Extraction was bounded to {WIKIPEDIA_TEXT_LIMIT} characters and {WIKIPEDIA_SECTION_LIMIT} sections; some article text was omitted."
            )
        if not isinstance(latest.get("id"), int) or not isinstance(
            latest.get("timestamp"), str
        ):
            limitations.append(
                "Revision identifier or timestamp was not supplied by the page response."
            )
        if not isinstance(license_value, str):
            limitations.append(
                "The API response did not supply article license metadata."
            )
        resolved_source = (
            resolved
            if (resolved.provider_source_id != source.provider_source_id)
            else None
        )
        inspected_identity = (
            source
            if resolved_source is not None
            else resolved.model_copy(
                update={"provider_source_id": source.provider_source_id}
            )
        )
        return InspectedSource(
            source=inspected_identity,
            resolved_source=resolved_source,
            inspected_at=now,
            revision_id=str(latest["id"])
            if isinstance(latest.get("id"), int)
            else None,
            revision_timestamp=_aware_datetime(latest.get("timestamp")),
            provider_request_count=2,
            response_bytes=len(resolver.body) + len(html_response.body),
            request_latencies_ms=(resolver.elapsed_ms, html_response.elapsed_ms),
            http_statuses=(resolver.status_code, html_response.status_code),
            retrieval_method="provider_inspection",
            content_availability="partial_document_content",
            document_content_complete=False,
            locations=(
                SourceLocation(
                    url=canonical_url,
                    location_type="canonical_source",
                    expected_format="html",
                    access_status="accessible_when_checked",
                    access_checked_at=now,
                    license=license_value if isinstance(license_value, str) else None,
                    provenance="MediaWiki REST page with_html response",
                ),
            ),
            sections=sections,
            limitations=tuple(limitations),
        )


def _openalex_id(source_id: str) -> str:
    if re.fullmatch(r"W[0-9]+", source_id):
        return source_id
    parsed = urlparse(source_id)
    if (
        parsed.scheme == "https"
        and parsed.netloc.lower() == "openalex.org"
        and re.fullmatch(r"/W[0-9]+", parsed.path)
    ):
        return parsed.path[1:]
    raise ValueError("OpenAlex source ID must be a W-prefixed work ID")


def _decimal_header(value: str | None) -> Decimal | None:
    if value is None:
        return None
    try:
        amount = Decimal(value)
    except InvalidOperation:
        return None
    return amount if amount.is_finite() and amount >= 0 else None


def _map_openalex_location(
    location: object, index: int, now: datetime
) -> list[SourceLocation]:
    if not isinstance(location, dict):
        return []
    source = location.get("source")
    source_type = source.get("type") if isinstance(source, dict) else None
    source_name = source.get("display_name") if isinstance(source, dict) else None
    location_type = (
        "repository_copy"
        if source_type == "repository"
        else "publisher_page"
        if source_type in {"publisher", "journal"}
        else "other"
    )
    is_oa = location.get("is_oa")
    access = (
        "provider_reported_open"
        if is_oa is True
        else "provider_reported_closed"
        if is_oa is False
        else "unknown"
    )
    version_map = {
        "publishedVersion": "published_version",
        "acceptedVersion": "accepted_manuscript",
        "submittedVersion": "submitted_manuscript",
    }
    version = version_map.get(location.get("version"), "unknown")
    license_value = location.get("license")
    license_text = license_value if isinstance(license_value, str) else None
    provenance = f"OpenAlex work.locations[{index}]"
    if isinstance(source_name, str):
        provenance += f" ({source_name})"
    urls: list[tuple[str, str]] = []
    landing = location.get("landing_page_url")
    pdf = location.get("pdf_url")
    if isinstance(landing, str) and landing.strip():
        urls.append((landing, "unknown"))
    if isinstance(pdf, str) and pdf.strip() and pdf not in {item[0] for item in urls}:
        urls.append((pdf, "pdf"))
    return [
        SourceLocation(
            url=url,
            location_type=location_type,
            expected_format=fmt,
            access_status=access,
            version=version,
            license=license_text,
            provenance=provenance,
        )
        for url, fmt in urls
    ]


class OpenAlexInspector(SourceInspector):
    """Inspect one OpenAlex Work record; it never fetches external locations."""

    provider = "openalex"
    endpoint = "https://api.openalex.org/works"

    def __init__(
        self,
        client: httpx.Client | None = None,
        *,
        api_key: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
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

    def inspect(self, source: SourceReference) -> InspectedSource:
        if source.provider != self.provider:
            raise ValueError("OpenAlexInspector requires an OpenAlex SourceReference")
        work_id = _openalex_id(source.provider_source_id)
        params = {"api_key": self._api_key} if self._api_key else None
        response = get_bounded(
            self._client,
            self.provider,
            f"{self.endpoint}/{work_id}",
            params=params,
            max_bytes=OPENALEX_JSON_LIMIT,
        )
        data = _json_body(self.provider, response.body)
        if not isinstance(data, dict):
            raise RetrievalResponseError(
                self.provider, "work response must be an object"
            )
        work_id_url = data.get("id")
        match = (
            re.fullmatch(r"https://openalex\.org/(W[0-9]+)", work_id_url or "")
            if isinstance(work_id_url, str)
            else None
        )
        title = data.get("title") or data.get("display_name")
        if match is None or not isinstance(title, str):
            raise RetrievalResponseError(
                self.provider, "work response omitted a valid ID or title"
            )
        resolved_id = match.group(1)
        if resolved_id != work_id:
            raise RetrievalResponseError(
                self.provider, "OpenAlex work identity did not match request"
            )
        pub_date = _aware_date(data.get("publication_date"))
        authorships = data.get("authorships")
        authors = None
        if isinstance(authorships, list):
            names = [
                row.get("author", {}).get("display_name")
                for row in authorships
                if isinstance(row, dict)
                and isinstance(row.get("author"), dict)
                and isinstance(row["author"].get("display_name"), str)
            ]
            authors = tuple(names) or None
        doi = data.get("doi")
        if isinstance(doi, str):
            doi = doi.removeprefix("https://doi.org/")
        else:
            doi = None
        oa = (
            data.get("open_access")
            if isinstance(data.get("open_access"), dict)
            else None
        )
        source_location = data.get("primary_location")
        source_obj = (
            source_location.get("source") if isinstance(source_location, dict) else None
        )
        venue = source_obj.get("display_name") if isinstance(source_obj, dict) else None
        year = data.get("publication_year")
        if isinstance(year, bool) or not isinstance(year, int):
            year = None
        resolved = SourceReference(
            provider=self.provider,
            provider_source_id=resolved_id,
            title=title,
            canonical_url=work_id_url,
            doi=doi,
            source_type=data.get("type") if isinstance(data.get("type"), str) else None,
            publication_year=year,
            publication_date=pub_date,
            authors=authors,
            publication_source=venue if isinstance(venue, str) else None,
            open_access=oa,
            is_retracted=data.get("is_retracted")
            if isinstance(data.get("is_retracted"), bool)
            else None,
            peer_review_status="unknown",
        )
        now = datetime.now(UTC)
        locations: list[SourceLocation] = [
            SourceLocation(
                url=work_id_url,
                location_type="canonical_source",
                expected_format="unknown",
                access_status="unknown",
                provenance="OpenAlex Work identifier",
            )
        ]
        work_locations = data.get("locations")
        location_candidates = []
        if isinstance(source_location, dict):
            location_candidates.append(("primary_location", source_location))
        if isinstance(work_locations, list):
            location_candidates.extend(
                (f"locations[{index}]", item)
                for index, item in enumerate(work_locations)
            )
        seen_locations: set[tuple[str, str | None, str | None]] = set()
        for index, (label, item) in enumerate(location_candidates):
            for candidate in _map_openalex_location(item, index, now):
                key = (candidate.url, candidate.version, candidate.license)
                if key not in seen_locations:
                    seen_locations.add(key)
                    locations.append(
                        candidate.model_copy(
                            update={"provenance": f"{label}: {candidate.provenance}"}
                        )
                    )
        abstract_index = data.get("abstract_inverted_index")
        abstract = reconstruct_abstract(abstract_index)
        limitations: list[str] = [
            "OpenAlex metadata and abstract are provider-indexed content; no publisher or repository document was downloaded."
        ]
        sections: tuple[ContentSection, ...] = ()
        availability = "metadata_only"
        if abstract is not None:
            sections = (
                ContentSection(
                    section_id="openalex-abstract",
                    section_type="abstract",
                    text=abstract,
                    source_location_url=work_id_url,
                ),
            )
            availability = "abstract_available"
        elif abstract_index is not None:
            limitations.append(
                "The abstract inverted index was malformed and was not reconstructed."
            )
        else:
            limitations.append("OpenAlex did not provide an abstract for this work.")
        if oa is not None:
            # Preserve only what OpenAlex reports; it is not an access check.
            limitations.append(
                "OpenAlex open-access metadata is provider-reported; listed locations were not requested."
            )
        reported_location_count = data.get("locations_count")
        represented_location_count = len(locations) - 1
        if (
            isinstance(reported_location_count, int)
            and not isinstance(reported_location_count, bool)
            and reported_location_count > represented_location_count
        ):
            limitations.append(
                "Some OpenAlex location records did not expose a usable URL and cannot be represented as SourceLocation entries."
            )
        usage = None
        meta = data.get("meta")
        if isinstance(meta, dict):
            raw_cost = meta.get("cost_usd")
            if raw_cost is not None:
                try:
                    usage = Decimal(str(raw_cost))
                except InvalidOperation:
                    usage = None
        if usage is None:
            usage = _decimal_header(response.headers.get("X-RateLimit-Cost-USD"))
        if usage is not None and (not usage.is_finite() or usage < 0):
            usage = None
        identity_changed = resolved_id != work_id
        inspected_identity = (
            source
            if identity_changed
            else resolved.model_copy(
                update={"provider_source_id": source.provider_source_id}
            )
        )
        return InspectedSource(
            source=inspected_identity,
            resolved_source=resolved if identity_changed else None,
            inspected_at=now,
            retrieval_method="provider_inspection",
            provider_usage_value=usage,
            provider_usage_unit="USD" if usage is not None else None,
            provider_request_count=1,
            response_bytes=len(response.body),
            request_latencies_ms=(response.elapsed_ms,),
            http_statuses=(response.status_code,),
            content_availability=availability,
            locations=tuple(locations),
            sections=sections,
            limitations=tuple(limitations),
        )
