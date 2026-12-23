class RetrievalError(Exception):
    """Base class for expected external retrieval failures."""

    def __init__(self, provider: str, message: str, *, status_code: int | None = None):
        self.provider = provider
        self.status_code = status_code
        super().__init__(f"{provider}: {message}")


class RetrievalAccessError(RetrievalError):
    """Authentication or access was denied."""


class RetrievalRateLimitError(RetrievalError):
    """Provider rate/budget limit was reached; inspect retry_after before retrying."""

    def __init__(
        self,
        provider: str,
        message: str,
        *,
        status_code: int = 429,
        retry_after: str | None = None,
    ):
        self.retry_after = retry_after
        super().__init__(provider, message, status_code=status_code)


class RetrievalHTTPError(RetrievalError):
    """An expected non-success HTTP response."""


class RetrievalNetworkError(RetrievalError):
    """Connection or other network failure."""


class RetrievalTimeoutError(RetrievalNetworkError):
    """Request timed out."""


class RetrievalResponseError(RetrievalError):
    """Provider returned invalid JSON or an unexpected response shape."""


class UnsafeDocumentLocationError(RetrievalError):
    """Document URL is not an acceptable public HTTP(S) destination."""


class DocumentSizeLimitError(RetrievalError):
    """Document response exceeded its configured decoded-byte limit."""


class UnsupportedDocumentError(RetrievalError):
    """Response is not a supported HTML or PDF document."""


class DocumentExtractionError(RetrievalError):
    """A supported document could not be parsed safely into text."""


class SourceWorkspaceError(RetrievalError):
    """A source or section is not available in the current execution workspace."""


class UnknownSourceError(SourceWorkspaceError):
    """Requested source was not discovered or explicitly seeded in this run."""


class UnknownSectionError(SourceWorkspaceError):
    """Requested section does not exist for the resolved source."""


class MissingInspectionError(SourceWorkspaceError):
    """Source must be provider-inspected before document location selection."""


class MissingInspectorError(SourceWorkspaceError):
    """No provider-native inspector is configured for a known provider."""


class NoSuitableDocumentLocationError(SourceWorkspaceError):
    """Inspected source has no usable reported HTML or PDF location."""


class DocumentAttemptBudgetError(SourceWorkspaceError):
    """Per-execution external document acquisition budget is exhausted."""


class InvalidSectionOffsetError(SourceWorkspaceError):
    """Continuation offset does not refer to a valid character position."""
