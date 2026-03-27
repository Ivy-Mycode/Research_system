import logging
from collections.abc import Mapping
from typing import Any

from app.core.memory.base import BaseMemoryStore
from app.core.schemas import MemoryItem, TraceContext
from app.core.tracing import trace_async_operation, truncate_for_log

logger = logging.getLogger(__name__)

# 始终逐字保留最近 N 条消息（user + assistant 各算一条）。
KEEP_RECENT_MESSAGES = 20
# 数据库最多读取多少条历史，再早的历史交给摘要处理或直接忽略。
DB_FETCH_LIMIT = 60


class ThreadHistoryMemoryStore(BaseMemoryStore):
    """Compatibility memory store backed by the existing thread/message tables."""

    async def write(
        self,
        item: MemoryItem,
        trace_context: TraceContext | None = None,
    ) -> None:
        async def _write() -> None:
            # 当前阶段不把 MemoryItem 直接落到独立存储，以免影响现有消息模型。
            # 保留该入口，后续可无缝切换到向量库 / 专用 memory backend。
            logger.debug(
                "[ThreadHistoryMemoryStore] Skip write for memory_id=%s type=%s",
                item.memory_id,
                item.memory_type,
            )
            return None

        await trace_async_operation(
            component_name="memory.thread_history.write",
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
        ctx = dict(context or {})

        async def _retrieve() -> list[MemoryItem]:
            if scope != "session":
                return []

            thread_id = str(ctx.get("thread_id") or (trace_context.session_id if trace_context else "")).strip()
            if not thread_id:
                return []

            from app.db.session import get_session_factory
            from app.db import repository

            factory = get_session_factory()
            if factory is None:
                return []

            async with factory() as session:
                all_db = await repository.get_thread_messages(session, thread_id)
                total_count = len(all_db)
                if total_count == 0:
                    return []

                if total_count > DB_FETCH_LIMIT:
                    all_db = all_db[-DB_FETCH_LIMIT:]

                all_messages = [
                    {
                        "id": m.id,
                        "role": m.role,
                        "content": m.content,
                        "created_at": m.created_at.isoformat() if m.created_at else None,
                    }
                    for m in all_db
                ]

                if len(all_messages) <= KEEP_RECENT_MESSAGES:
                    return [
                        MemoryItem(
                            memory_id=f"msg-{msg['id']}",
                            memory_type="conversation_turn",
                            content=msg["content"],
                            tags=[msg["role"]],
                            source=f"thread:{thread_id}",
                            confidence=1.0,
                            timestamp=msg["created_at"],
                            metadata={"role": msg["role"], "thread_id": thread_id},
                        )
                        for msg in all_messages[-limit:]
                    ]

                older = all_messages[:-KEEP_RECENT_MESSAGES]
                recent = all_messages[-KEEP_RECENT_MESSAGES:]

                cached_summary, cached_count = await repository.get_thread_summary(session, thread_id)
                summary_text = cached_summary or ""

                if not cached_summary or cached_count != total_count:
                    summary_text = await _summarize_messages(older)
                    if summary_text:
                        await repository.update_thread_summary(session, thread_id, summary_text, total_count)
                        await session.commit()

                memory_items: list[MemoryItem] = []
                if summary_text:
                    memory_items.append(
                        MemoryItem(
                            memory_id=f"summary-{thread_id}",
                            memory_type="summary",
                            content=summary_text,
                            tags=["system", "summary"],
                            source=f"thread:{thread_id}",
                            confidence=0.9,
                            timestamp=None,
                            metadata={"role": "system", "thread_id": thread_id},
                        )
                    )

                memory_items.extend(
                    MemoryItem(
                        memory_id=f"msg-{msg['id']}",
                        memory_type="conversation_turn",
                        content=msg["content"],
                        tags=[msg["role"]],
                        source=f"thread:{thread_id}",
                        confidence=1.0,
                        timestamp=msg["created_at"],
                        metadata={"role": msg["role"], "thread_id": thread_id},
                    )
                    for msg in recent
                )
                return memory_items[-limit:] if limit > 0 else memory_items

        return await trace_async_operation(
            component_name="memory.thread_history.retrieve",
            trace_context=trace_context,
            input_summary=(
                f"scope={scope} limit={limit} "
                f"query={truncate_for_log(query)} context={truncate_for_log(ctx)}"
            ),
            operation=_retrieve(),
        )


async def _summarize_messages(messages: list[dict[str, Any]]) -> str:
    """Compress older dialogue history into a short summary."""

    try:
        from app.llm.wrapper import call_llm

        text_parts = []
        for message in messages:
            role_label = "用户" if message["role"] == "user" else "助手"
            text_parts.append(f"{role_label}：{message['content'][:400]}")
        dialogue = "\n".join(text_parts)

        prompt = (
            "下面是一段对话历史，请用 200 字以内的简洁中文总结其核心内容、"
            "用户目的以及已达成的结论，供后续对话参考。\n\n"
            f"{dialogue}"
        )
        result = await call_llm(
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            role="simple_chat",
        )
        return (result.get("content") or "").strip()
    except Exception as exc:
        logger.warning("[ThreadHistoryMemoryStore] 摘要生成失败，跳过: %s", exc)
        return ""

