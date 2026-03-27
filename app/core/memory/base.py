from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from app.core.schemas import MemoryItem, TraceContext


class BaseMemoryStore(ABC):
    """Unified memory store contract.

    Session memory, long-term memory, semantic profile memory, and future
    external providers should all fit behind this interface.
    """

    @abstractmethod
    async def write(
        self,
        item: MemoryItem,
        trace_context: TraceContext | None = None,
    ) -> None:
        """Persist a memory item."""

    @abstractmethod
    async def retrieve(
        self,
        query: str,
        scope: str = "session",
        limit: int = 10,
        context: Mapping[str, Any] | None = None,
        trace_context: TraceContext | None = None,
    ) -> list[MemoryItem]:
        """Retrieve memory items for the current scope."""

