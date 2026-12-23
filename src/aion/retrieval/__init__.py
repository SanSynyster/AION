"""Provider-independent external information retrieval."""

from aion.retrieval.document_extraction import (
    DocumentExtractionResult,
    extract_html,
    extract_pdf,
)
from aion.retrieval.document_fetch import (
    DocumentFetcher,
    DocumentPayload,
    DocumentRetrievalConfig,
    detect_document_format,
    sanitize_url,
    validate_public_url,
)
from aion.retrieval.document_inspection import (
    LocationSelection,
    assemble_document_inspection,
    preserve_document_failure,
    select_document_location,
)
from aion.retrieval.documents import (
    ContentAvailability,
    ContentSection,
    InspectedSource,
    SourceLocation,
    SourceReference,
    locations_from_search_result,
)
from aion.retrieval.errors import (
    DocumentAttemptBudgetError,
    DocumentExtractionError,
    DocumentSizeLimitError,
    MissingInspectionError,
    MissingInspectorError,
    NoSuitableDocumentLocationError,
    RetrievalAccessError,
    RetrievalError,
    RetrievalHTTPError,
    RetrievalNetworkError,
    RetrievalRateLimitError,
    RetrievalResponseError,
    RetrievalTimeoutError,
    SourceWorkspaceError,
    UnknownSectionError,
    UnknownSourceError,
    UnsafeDocumentLocationError,
    UnsupportedDocumentError,
)
from aion.retrieval.inspection import SourceInspector
from aion.retrieval.inspection_tools import create_inspection_retrieval_tools
from aion.retrieval.inspectors import OpenAlexInspector, WikipediaInspector
from aion.retrieval.openalex import OpenAlexSearchProvider, reconstruct_abstract
from aion.retrieval.protocols import SearchProvider
from aion.retrieval.schemas import SearchRequest, SearchResponse, SearchResult
from aion.retrieval.wikipedia import WikipediaSearchProvider
from aion.retrieval.workspace import SourceWorkspace

__all__ = [
    "ContentAvailability",
    "ContentSection",
    "DocumentAttemptBudgetError",
    "DocumentExtractionError",
    "DocumentExtractionResult",
    "DocumentFetcher",
    "DocumentPayload",
    "DocumentRetrievalConfig",
    "DocumentSizeLimitError",
    "InspectedSource",
    "LocationSelection",
    "MissingInspectionError",
    "MissingInspectorError",
    "NoSuitableDocumentLocationError",
    "OpenAlexInspector",
    "OpenAlexSearchProvider",
    "RetrievalAccessError",
    "RetrievalError",
    "RetrievalHTTPError",
    "RetrievalNetworkError",
    "RetrievalRateLimitError",
    "RetrievalResponseError",
    "RetrievalTimeoutError",
    "SearchProvider",
    "SearchRequest",
    "SearchResponse",
    "SearchResult",
    "SourceInspector",
    "SourceLocation",
    "SourceReference",
    "SourceWorkspace",
    "SourceWorkspaceError",
    "UnknownSectionError",
    "UnknownSourceError",
    "UnsafeDocumentLocationError",
    "UnsupportedDocumentError",
    "WikipediaInspector",
    "WikipediaSearchProvider",
    "assemble_document_inspection",
    "create_inspection_retrieval_tools",
    "detect_document_format",
    "extract_html",
    "extract_pdf",
    "locations_from_search_result",
    "preserve_document_failure",
    "reconstruct_abstract",
    "sanitize_url",
    "select_document_location",
    "validate_public_url",
]
