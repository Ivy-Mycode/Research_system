from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from app.core.schemas import Evidence, TraceContext


class BaseRetriever(ABC):
    """Unified retrieval contract.

    Future Hybrid RAG / GraphRAG implementations should conform to this API so
    upper layers do not depend on storage or retrieval strategy details.
    """

    @abstractmethod
    async def retrieve(
        self,
        query: str,
        context: Mapping[str, Any] | None = None,
        trace_context: TraceContext | None = None,
    ) -> list[Evidence]:
        """Return evidence items relevant to the current query."""

