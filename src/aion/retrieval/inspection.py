"""Provider-independent source-inspection interface (no adapter implemented yet)."""

from typing import Protocol

from aion.retrieval.documents import InspectedSource, SourceReference


class SourceInspector(Protocol):
    """Inspect a stable provider-scoped source reference using an injected backend."""

    def inspect(self, source: SourceReference) -> InspectedSource: ...
