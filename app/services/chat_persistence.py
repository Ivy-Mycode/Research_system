import logging
import uuid as _uuid
from typing import Optional

from app.core.memory import BaseMemoryStore, ThreadHistoryMemoryStore
from app.core.schemas import TraceContext

logger = logging.getLogger(__name__)

async def load_thread_history(
    thread_id: str,
    trace_context: TraceContext | None = None,
    memory_store: BaseMemoryStore | None = None,
) -> list[dict]:
    """从数据库加载对话历史并智能压缩，返回 OpenAI 格式消息列表。

    兼容层说明：
    - 现有主流程仍然得到 OpenAI 风格消息列表
    - 具体实现切换为 BaseMemoryStore 抽象，便于后续接入更多 memory backend
    """
    try:
        store = memory_store or ThreadHistoryMemoryStore()
        memory_items = await store.retrieve(
            query="load_thread_history",
            scope="session",
            limit=21,
            context={"thread_id": thread_id},
            trace_context=trace_context,
        )

        history: list[dict] = []
        for item in memory_items:
            role = str(item.metadata.get("role", "user"))
            content = item.content
            if item.memory_type == "summary" and role == "system":
                content = f"【早期对话摘要】{content}"
            history.append({"role": role, "content": content})
        return history
    except Exception as e:
        logger.warning(f"[load_thread_history] 加载失败: {e}")
        return []


def extract_user_id_from_token(token: Optional[str]) -> Optional[str]:
    if not token:
        return None
    try:
        from jose import jwt
        from app.api.auth import SECRET_KEY, ALGORITHM

        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id_str = payload.get("sub")
        return user_id_str if isinstance(user_id_str, str) else None
    except Exception:
        return None


async def save_turn_to_db(
    token: str,
    thread_id: str,
    user_query: str,
    assistant_reply: str,
) -> None:
    """Persist a user/assistant message pair to PostgreSQL after stream ends."""
    from jose import jwt
    from app.api.auth import SECRET_KEY, ALGORITHM
    from app.db.session import get_session_factory
    from app.db import repository

    factory = get_session_factory()
    if factory is None:
        return

    payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    user_id_str: str | None = payload.get("sub")
    if not user_id_str:
        return

    user_id = _uuid.UUID(user_id_str)
    title = user_query[:30] if user_query else "新对话"

    async with factory() as session:
        await repository.get_or_create_thread(session, thread_id, user_id, title)
        await repository.add_message(session, thread_id, "user", user_query)
        if assistant_reply:
            await repository.add_message(session, thread_id, "assistant", assistant_reply)
        await repository.touch_thread(session, thread_id)
        await session.commit()
