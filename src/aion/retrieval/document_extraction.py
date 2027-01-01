"""Offline HTML and PDF text extraction from already retrieved bytes."""

import re
from io import BytesIO
from typing import Literal, Protocol

from bs4 import BeautifulSoup, Tag
from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from aion.retrieval.document_fetch import DocumentRetrievalConfig
from aion.retrieval.documents import ContentSection
from aion.retrieval.errors import DocumentExtractionError


class ExtractablePayload(Protocol):
    body: bytes
    detected_format: str
    final_url: str


class DocumentExtractionResult(BaseModel):
    """Page/section-preserving extraction output, without document bytes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_format: Literal["html", "pdf"]
    document_title: str | None = None
    sections: tuple[ContentSection, ...] = ()
    content_availability: Literal["partial_document_content", "content_unavailable"]
    page_count: int | None = Field(default=None, ge=0)
    pages_processed: int | None = Field(default=None, ge=0)
    extracted_character_count: int = Field(ge=0)
    retained_character_count: int = Field(ge=0)
    truncated: bool = False
    document_title_matches_source: bool | None = None
    limitations: tuple[str, ...] = ()


def _bounded_sections(
    sections: list[tuple[str | None, str]],
    *,
    section_type: Literal["article_section", "document_text"],
    source_url: str,
    config: DocumentRetrievalConfig,
) -> tuple[tuple[ContentSection, ...], bool, int, int]:
    extracted_count = sum(len(text) for _, text in sections)
    retained = 0
    output: list[ContentSection] = []
    truncated = False
    for index, (heading, raw_text) in enumerate(sections):
        if not raw_text.strip():
            continue
        if (
            len(output) >= config.max_sections
            or retained >= config.max_extracted_characters
        ):
            truncated = True
            break
        available = config.max_extracted_characters - retained
        text = raw_text[:available]
        section_truncated = len(text) < len(raw_text)
        output.append(
            ContentSection(
                section_id=f"{section_type}-{index + 1:04d}",
                section_type=section_type,
                text=text,
                heading=heading,
                source_location_url=source_url,
                truncated=section_truncated,
            )
        )
        retained += len(text)
        if section_truncated:
            truncated = True
            break
    if len([text for _, text in sections if text.strip()]) > len(output):
        truncated = True
    if truncated and output and not output[-1].truncated:
        output[-1] = output[-1].model_copy(update={"truncated": True})
    return tuple(output), truncated, extracted_count, retained


def _html_title(soup: BeautifulSoup) -> str | None:
    if soup.title:
        title = soup.title.get_text(" ", strip=True)
        if title:
            return title
    heading = soup.find("h1")
    if isinstance(heading, Tag):
        title = heading.get_text(" ", strip=True)
        return title or None
    return None


def _is_access_gate(title: str | None, text: str) -> bool:
    signal = f"{title or ''} {text[:1800]}".casefold()
    return any(
        phrase in signal
        for phrase in (
            "access denied",
            "403 forbidden",
            "sign in to continue",
            "log in to continue",
            "subscribe to read",
            "institutional access required",
            "verify you are human",
        )
    )


def extract_html(
    payload: ExtractablePayload,
    *,
    config: DocumentRetrievalConfig | None = None,
) -> DocumentExtractionResult:
    """Extract visible article-like text from HTML bytes, without executing scripts."""
    if payload.detected_format != "html":
        raise ValueError("extract_html requires a payload detected as HTML")
    limits = config or DocumentRetrievalConfig()
    soup = BeautifulSoup(payload.body, "html.parser")
    title = _html_title(soup)
    for element in soup.select(
        "script, style, noscript, nav, header, footer, aside, form, svg, canvas, iframe, "
        ".navigation, .nav, .menu, .sidebar, .cookie, .cookie-banner, .advertisement, "
        ".mw-editsection, [aria-hidden='true']"
    ):
        element.decompose()
    tables = len(soup.find_all("table"))
    math_nodes = len(soup.find_all(["math", "svg"])) + len(
        soup.select(".math, .katex, .MathJax")
    )
    images = len(soup.find_all("img"))
    figures = len(soup.find_all("figure"))
    for element in soup.find_all(["table", "math", "figure", "img"]):
        element.decompose()

    container = (
        soup.find("article")
        or soup.find("main")
        or soup.select_one("[role='main'], #content, .mw-parser-output")
    )
    identified_main = container is not None
    if container is None:
        container = soup.body or soup
    all_text = container.get_text(" ", strip=True)
    if _is_access_gate(title, all_text):
        return DocumentExtractionResult(
            document_format="html",
            document_title=title,
            content_availability="content_unavailable",
            extracted_character_count=len(all_text),
            retained_character_count=0,
            document_title_matches_source=None,
            limitations=(
                "The HTML resembles a login, access-denied or robot-check page; it was not treated as article content.",
                "No publisher article text was established from this response.",
            ),
        )

    blocks: list[tuple[int | None, str]] = []
    headings: list[str] = []
    for node in container.find_all(
        ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "blockquote"]
    ):
        if not isinstance(node, Tag):
            continue
        if node.name in {"p", "li", "pre", "blockquote"} and any(
            parent.name in {"p", "li", "pre", "blockquote"}
            for parent in node.parents
            if isinstance(parent, Tag)
        ):
            continue
        if node.name and re.fullmatch(r"h[1-6]", node.name):
            text = node.get_text(" ", strip=True)
            if text:
                level = int(node.name[1])
                headings = headings[: max(0, level - 1)]
                headings.append(text)
                blocks.append((level, " › ".join(headings)))
        else:
            text = node.get_text("", strip=False)
            if text:
                blocks.append((None, re.sub(r"\s+", " ", text)))

    grouped: list[tuple[str | None, str]] = []
    active_heading: str | None = None
    active_text: list[str] = []

    def flush() -> None:
        text = "\n\n".join(part for part in active_text if part)
        if text:
            grouped.append((active_heading, text))
        active_text.clear()

    for level, text in blocks:
        if level is not None:
            flush()
            active_heading = text
        elif text:
            active_text.append(text)
    flush()

    limitations = [
        "HTML extraction is a text-oriented parse; full semantic or visual completeness is not established.",
        "Link destinations are not retained; visible link text is retained. References and supplementary links may be flattened and are not followed.",
    ]
    if not identified_main:
        limitations.append(
            "No article/main content container was identified; extraction used the document body and may include landing-page text."
        )
    if tables:
        limitations.append(
            f"{tables} HTML table(s) were omitted rather than flattened into ambiguous prose."
        )
    if math_nodes:
        limitations.append(
            f"{math_nodes} mathematical or rendered-math element(s) were omitted."
        )
    if images or figures:
        limitations.append(
            f"Image/figure content was omitted ({images} image(s), {figures} figure(s)); captions and visual information may be missing."
        )
    sections, truncated, extracted, retained = _bounded_sections(
        grouped,
        section_type="article_section",
        source_url=payload.final_url,
        config=limits,
    )
    if truncated:
        limitations.append(
            f"HTML text was bounded to {limits.max_extracted_characters} characters and {limits.max_sections} sections."
        )
    if not sections:
        limitations.append(
            "The retrieved HTML contained no readable article-like text."
        )
        availability = "content_unavailable"
    else:
        availability = "partial_document_content"
    return DocumentExtractionResult(
        document_format="html",
        document_title=title,
        sections=sections,
        content_availability=availability,
        extracted_character_count=extracted,
        retained_character_count=retained,
        truncated=truncated,
        document_title_matches_source=None,
        limitations=tuple(limitations),
    )


def extract_pdf(
    payload: ExtractablePayload,
    *,
    config: DocumentRetrievalConfig | None = None,
) -> DocumentExtractionResult:
    """Extract selectable text page-by-page; encrypted files are never unlocked."""
    if payload.detected_format != "pdf":
        raise ValueError("extract_pdf requires a payload detected as PDF")
    limits = config or DocumentRetrievalConfig()
    try:
        reader = PdfReader(BytesIO(payload.body), strict=False)
        if reader.is_encrypted:
            return DocumentExtractionResult(
                document_format="pdf",
                content_availability="content_unavailable",
                extracted_character_count=0,
                retained_character_count=0,
                limitations=(
                    "The PDF is encrypted or password-protected; no password was attempted.",
                    "No document text was extracted.",
                ),
            )
        page_count = len(reader.pages)
        title_value = reader.metadata.title if reader.metadata else None
        title = (
            title_value.strip()
            if isinstance(title_value, str) and title_value.strip()
            else None
        )
    except (PdfReadError, ValueError, EOFError) as error:
        raise DocumentExtractionError(
            "document", "PDF structure could not be parsed"
        ) from error

    pages_to_process = min(page_count, limits.max_pdf_pages)
    pages_processed = 0
    extracted_total = 0
    limitations: list[str] = []
    empty_pages: list[int] = []
    failed_pages: list[int] = []
    retained_sections: list[ContentSection] = []
    remaining = limits.max_extracted_characters
    text_truncated = False
    for index in range(pages_to_process):
        if remaining <= 0 or len(retained_sections) >= limits.max_sections:
            text_truncated = True
            break
        pages_processed += 1
        try:
            text = reader.pages[index].extract_text()
        except (PdfReadError, ValueError, IndexError) as error:
            failed_pages.append(index + 1)
            limitations.append(
                f"Text extraction failed for PDF page {index + 1} ({type(error).__name__})."
            )
            continue
        normalized = text.strip() if isinstance(text, str) else ""
        if not normalized:
            empty_pages.append(index + 1)
            continue
        extracted_total += len(normalized)
        piece = normalized[:remaining]
        was_truncated = len(piece) < len(normalized)
        retained_sections.append(
            ContentSection(
                section_id=f"pdf-page-{index + 1:04d}",
                section_type="document_text",
                text=piece,
                page_start=index + 1,
                page_end=index + 1,
                source_location_url=payload.final_url,
                truncated=was_truncated,
            )
        )
        remaining -= len(piece)
        if was_truncated:
            text_truncated = True
            break
    if pages_processed < page_count:
        text_truncated = True
    if empty_pages or failed_pages:
        limitations.append(
            f"Pages with no extracted text: {empty_pages}; pages with extraction errors: {failed_pages}. Scanned pages may require OCR, which is not implemented."
        )
    if page_count > limits.max_pdf_pages:
        text_truncated = True
        limitations.append(
            f"PDF processing was limited to {limits.max_pdf_pages} of {page_count} pages."
        )
    if text_truncated:
        limitations.append(
            f"PDF text retention was bounded to {limits.max_extracted_characters} characters and {limits.max_sections} page sections."
        )
    limitations.append(
        "PDF extraction preserves selectable text by page; reading order, tables, mathematics, figures, footnotes and embedded images may be incomplete. OCR is not performed."
    )
    if retained_sections and text_truncated and not retained_sections[-1].truncated:
        retained_sections[-1] = retained_sections[-1].model_copy(
            update={"truncated": True}
        )
    if not retained_sections:
        limitations.append(
            "The PDF contained no selectable text in the processed pages; document text is unavailable."
        )
        availability = "content_unavailable"
    else:
        availability = "partial_document_content"
    return DocumentExtractionResult(
        document_format="pdf",
        document_title=title,
        sections=tuple(retained_sections),
        content_availability=availability,
        page_count=page_count,
        pages_processed=pages_processed,
        extracted_character_count=extracted_total,
        retained_character_count=sum(
            len(section.text) for section in retained_sections
        ),
        truncated=text_truncated,
        document_title_matches_source=None,
        limitations=tuple(limitations),
    )
