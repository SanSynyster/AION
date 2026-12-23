from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

ProviderName = Literal["wikipedia", "openalex"]
ExcerptType = Literal["search_snippet", "abstract", "description"]


class SearchRequest(BaseModel):
    """A bounded query shared by all initial retrieval providers."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    limit: int = Field(default=5, ge=1, le=100)


class SearchResult(BaseModel):
    """One candidate source; presence here does not verify its claims."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: ProviderName
    source_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    source_type: str | None = None
    excerpt: str | None = None
    excerpt_type: ExcerptType | None = None
    doi: str | None = None
    publication_year: int | None = None
    publication_date: date | None = None
    authors: tuple[str, ...] | None = None
    publication_source: str | None = None
    open_access: dict[str, object] | None = None
    is_retracted: bool | None = None
    provider_metadata: dict[str, object] = Field(default_factory=dict)

    @field_validator("excerpt_type")
    @classmethod
    def excerpt_type_requires_excerpt(cls, value, info):
        if value is not None and not info.data.get("excerpt"):
            raise ValueError("excerpt_type requires an excerpt")
        return value


class SearchResponse(BaseModel):
    """Successful result envelope; an empty results list is a valid success."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: ProviderName
    query: str = Field(min_length=1)
    requested_limit: int = Field(ge=1, le=100)
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    results: tuple[SearchResult, ...]
    total_available: int | None = Field(default=None, ge=0)
    usage_value: Decimal | None = Field(default=None, ge=0)
    usage_unit: Literal["USD"] | None = None
    usage_description: str | None = None

    @field_validator("retrieved_at")
    @classmethod
    def timestamp_is_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("retrieved_at must be timezone-aware")
        return value.astimezone(UTC)

    @field_validator("usage_unit")
    @classmethod
    def unit_requires_usage(cls, value, info):
        if value is not None and info.data.get("usage_value") is None:
            raise ValueError("usage_unit requires usage_value")
        return value

    @field_validator("results")
    @classmethod
    def results_match_provider(cls, value, info):
        provider = info.data.get("provider")
        if any(item.provider != provider for item in value):
            raise ValueError("all results must match response provider")
        return value
