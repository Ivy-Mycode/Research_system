import logging

from app.core.memory import BaseMemoryStore
from app.core.schemas import MemoryItem, TraceContext
from app.services.memory_extractor import (
    build_task_result_memory_item,
    extract_user_input_memory_items,
)

logger = logging.getLogger(__name__)


async def write_memory_items(
    memory_store: BaseMemoryStore | None,
    items: list[MemoryItem],
    *,
    trace_context: TraceContext | None = None,
) -> int:
    """Persist memory items best-effort without impacting the main flow."""

    if memory_store is None or not items:
        return 0

    written = 0
    for item in items:
        try:
            await memory_store.write(item, trace_context=trace_context)
            written += 1
        except Exception as exc:
            logger.warning(
                "[memory_writer] 写入 memory 失败 memory_id=%s type=%s error=%s",
                item.memory_id,
                item.memory_type,
                exc,
            )
    return written


async def persist_user_input_memories(
    *,
    memory_store: BaseMemoryStore | None,
    query: str,
    thread_id: str,
    user_id: str | None = None,
    trace_context: TraceContext | None = None,
) -> int:
    items = extract_user_input_memory_items(
        query,
        thread_id=thread_id,
        user_id=user_id,
    )
    return await write_memory_items(
        memory_store,
        items,
        trace_context=trace_context,
    )


async def persist_task_result_memory(
    *,
    memory_store: BaseMemoryStore | None,
    task_id: str,
    task_description: str,
    result: str,
    thread_id: str,
    user_id: str | None = None,
    trace_context: TraceContext | None = None,
) -> bool:
    item = build_task_result_memory_item(
        task_id=task_id,
        task_description=task_description,
        result=result,
        thread_id=thread_id,
        user_id=user_id,
    )
    if item is None:
        return False

    written = await write_memory_items(
        memory_store,
        [item],
        trace_context=trace_context,
    )
    return written > 0
