from collections.abc import Mapping
from typing import Any

from app.core.memory.base import BaseMemoryStore
from app.core.schemas import MemoryItem, TraceContext
from app.core.tracing import trace_async_operation, truncate_for_log


class NoOpMemoryStore(BaseMemoryStore):
    """Default fallback memory store used when no real backend is configured."""

    async def write(
        self,
        item: MemoryItem,
        trace_context: TraceContext | None = None,
    ) -> None:
        async def _write() -> None:
            return None

        await trace_async_operation(
            component_name="memory.noop.write",
            trace_context=trace_context,
            input_summary=f"memory_id={item.memory_id} type={item.memory_type}",
            operation=_write(),
        )

    async def retrieve(
        self,
        query: str,
        scope: str = "session",
        limit: int = 10,
        context: Mapping[str, Any] | None = None,
        trace_context: TraceContext | None = None,
    ) -> list[MemoryItem]:
        async def _retrieve() -> list[MemoryItem]:
            return []

        return await trace_async_operation(
            component_name="memory.noop.retrieve",
            trace_context=trace_context,
            input_summary=(
                f"scope={scope} limit={limit} "
                f"query={truncate_for_log(query)} context={truncate_for_log(context or {})}"
            ),
            operation=_retrieve(),
        )

