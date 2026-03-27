from collections.abc import Mapping
from typing import Any

from app.core.memory.base import BaseMemoryStore
from app.core.schemas import MemoryItem, TraceContext


class LayeredMemoryStore(BaseMemoryStore):
    """Compose history memory with structured memory under one stable interface.

    Design goal:
    - keep current chat-history loading behavior unchanged
    - introduce a real structured-memory backend for future writes/retrievals
    """

    def __init__(
        self,
        history_store: BaseMemoryStore,
        structured_store: BaseMemoryStore,
    ) -> None:
        self.history_store = history_store
        self.structured_store = structured_store

    async def write(
        self,
        item: MemoryItem,
        trace_context: TraceContext | None = None,
    ) -> None:
        await self.structured_store.write(item, trace_context=trace_context)

    async def retrieve(
        self,
        query: str,
        scope: str = "session",
        limit: int = 10,
        context: Mapping[str, Any] | None = None,
        trace_context: TraceContext | None = None,
    ) -> list[MemoryItem]:
        ctx = dict(context or {})
        history_only = bool(ctx.get("history_only")) or query == "load_thread_history"
        structured_only = bool(ctx.get("structured_only"))

        if history_only and not structured_only:
            return await self.history_store.retrieve(
                query=query,
                scope=scope,
                limit=limit,
                context=ctx,
                trace_context=trace_context,
            )

        if structured_only:
            return await self.structured_store.retrieve(
                query=query,
                scope=scope,
                limit=limit,
                context=ctx,
                trace_context=trace_context,
            )

        # 默认仍然优先兼容现有聊天主流程，仅在显式请求时返回结构化 memory。
        if ctx.get("include_structured"):
            return await self.structured_store.retrieve(
                query=query,
                scope=scope,
                limit=limit,
                context=ctx,
                trace_context=trace_context,
            )

        return await self.history_store.retrieve(
            query=query,
            scope=scope,
            limit=limit,
            context=ctx,
            trace_context=trace_context,
        )
