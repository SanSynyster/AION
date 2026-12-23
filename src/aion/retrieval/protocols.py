from typing import Protocol

from aion.retrieval.schemas import ProviderName, SearchRequest, SearchResponse


class SearchProvider(Protocol):
    """Synchronous provider contract, also implemented by deterministic fakes."""

    @property
    def provider(self) -> ProviderName: ...

    def search(self, request: SearchRequest) -> SearchResponse: ...
