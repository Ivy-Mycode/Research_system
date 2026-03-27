import logging
import uuid
from collections.abc import Mapping
from typing import Any

from app.core.memory.base import BaseMemoryStore
from app.core.schemas import MemoryItem, TraceContext
from app.core.tracing import trace_async_operation, truncate_for_log

logger = logging.getLogger(__name__)


def _parse_user_id(value: Any) -> uuid.UUID | None:
    if not value:
        return None
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except (TypeError, ValueError):
        return None


class SqlMemoryStore(BaseMemoryStore):
    """Structured memory backend backed by the existing application database.

    This store is intentionally small in scope:
    - It persists generic ``MemoryItem`` rows into ``memory_items``
    - It supports simple session/user scoped retrieval
    - It does not replace thread history; that remains the responsibility of
      ``ThreadHistoryMemoryStore``
    """

    async def write(
        self,
        item: MemoryItem,
        trace_context: TraceContext | None = None,
    ) -> None:
        async def _write() -> None:
            from app.db import repository
            from app.db.session import get_session_factory

            factory = get_session_factory()
            if factory is None:
                logger.warning("[SqlMemoryStore] Session factory not initialized; skip write")
                return None

            metadata = dict(item.metadata or {})
            thread_id = str(metadata.get("thread_id") or (trace_context.session_id if trace_context else "")).strip() or None
            user_id = _parse_user_id(metadata.get("user_id"))

            async with factory() as session:
                await repository.upsert_memory_item(
                    session,
                    item,
                    thread_id=thread_id,
                    user_id=user_id,
                )
                await session.commit()
            return None

        await trace_async_operation(
            component_name="memory.sql.write",
            trace_context=trace_context,
            input_summary=(
                f"memory_id={item.memory_id} type={item.memory_type} "
                f"source={truncate_for_log(item.source)}"
            ),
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
        ctx = dict(context or {})

        async def _retrieve() -> list[MemoryItem]:
            from app.db import repository
            from app.db.session import get_session_factory

            factory = get_session_factory()
            if factory is None:
                logger.warning("[SqlMemoryStore] Session factory not initialized; skip retrieve")
                return []

            thread_id = str(ctx.get("thread_id") or (trace_context.session_id if trace_context else "")).strip() or None
            user_id = _parse_user_id(ctx.get("user_id"))
            memory_types = ctx.get("memory_types")
            if memory_types is not None and not isinstance(memory_types, list):
                memory_types = [str(memory_types)]

            async with factory() as session:
                records = await repository.list_memory_records(
                    session,
                    scope=scope,
                    thread_id=thread_id,
                    user_id=user_id,
                    memory_types=memory_types,
                    limit=limit,
                )

            return [
                MemoryItem(
                    memory_id=record.memory_id,
                    memory_type=record.memory_type,
                    content=record.content,
                    tags=list(record.tags or []),
                    source=record.source,
                    confidence=float(record.confidence or 0.0),
                    timestamp=record.created_at.isoformat() if record.created_at else None,
                    metadata={
                        **dict(record.metadata_json or {}),
                        "thread_id": record.thread_id,
                        "user_id": str(record.user_id) if record.user_id else None,
                    },
                )
                for record in records
            ]

        return await trace_async_operation(
            component_name="memory.sql.retrieve",
            trace_context=trace_context,
            input_summary=(
                f"scope={scope} limit={limit} query={truncate_for_log(query)} "
                f"context={truncate_for_log(ctx)}"
            ),
            operation=_retrieve(),
        )
