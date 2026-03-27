from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.core.memory import LayeredMemoryStore, SqlMemoryStore
from app.core.schemas import MemoryItem, TraceContext


class _FakeSession:
    def __init__(self) -> None:
        self.committed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def commit(self) -> None:
        self.committed = True


class _FakeStore:
    def __init__(self, items: list[MemoryItem] | None = None) -> None:
        self.items = items or []
        self.writes: list[MemoryItem] = []
        self.calls: list[dict] = []

    async def write(self, item: MemoryItem, trace_context: TraceContext | None = None) -> None:
        self.writes.append(item)

    async def retrieve(
        self,
        query: str,
        scope: str = "session",
        limit: int = 10,
        context: dict | None = None,
        trace_context: TraceContext | None = None,
    ) -> list[MemoryItem]:
        self.calls.append(
            {
                "query": query,
                "scope": scope,
                "limit": limit,
                "context": dict(context or {}),
            }
        )
        return self.items[:limit]


@pytest.mark.asyncio
async def test_sql_memory_store_write_and_retrieve(monkeypatch: pytest.MonkeyPatch):
    import app.db.repository as repository
    import app.db.session as session_module

    captured_write: dict = {}
    fake_session = _FakeSession()
    user_id = uuid4()

    async def fake_upsert_memory_item(session, item, *, thread_id=None, user_id=None):
        captured_write["session"] = session
        captured_write["item"] = item
        captured_write["thread_id"] = thread_id
        captured_write["user_id"] = user_id
        return SimpleNamespace(memory_id=item.memory_id)

    async def fake_list_memory_records(
        session,
        *,
        scope="session",
        thread_id=None,
        user_id=None,
        memory_types=None,
        limit=10,
    ):
        assert session is fake_session
        assert scope == "user"
        assert thread_id == "thread-1"
        assert user_id == captured_write["user_id"]
        assert memory_types == ["session_fact"]
        assert limit == 5
        return [
            SimpleNamespace(
                memory_id="mem-1",
                memory_type="session_fact",
                content="用户邮箱是 demo@example.com",
                tags=["email"],
                source="chat:user_input",
                confidence=0.95,
                created_at=datetime.now(timezone.utc),
                metadata_json={"kind": "email"},
                thread_id="thread-1",
                user_id=user_id,
            )
        ]

    monkeypatch.setattr(session_module, "get_session_factory", lambda: (lambda: fake_session))
    monkeypatch.setattr(repository, "upsert_memory_item", fake_upsert_memory_item)
    monkeypatch.setattr(repository, "list_memory_records", fake_list_memory_records)

    store = SqlMemoryStore()
    trace_context = TraceContext.new(session_id="thread-1")
    item = MemoryItem(
        memory_id="mem-1",
        memory_type="session_fact",
        content="用户邮箱是 demo@example.com",
        tags=["email"],
        source="chat:user_input",
        confidence=0.95,
        metadata={"thread_id": "thread-1", "user_id": str(user_id), "kind": "email"},
    )

    await store.write(item, trace_context=trace_context)
    results = await store.retrieve(
        query="查找邮箱",
        scope="user",
        limit=5,
        context={
            "thread_id": "thread-1",
            "user_id": str(user_id),
            "memory_types": ["session_fact"],
        },
        trace_context=trace_context,
    )

    assert fake_session.committed is True
    assert captured_write["thread_id"] == "thread-1"
    assert captured_write["user_id"] == user_id
    assert len(results) == 1
    assert results[0].memory_id == "mem-1"
    assert results[0].metadata["kind"] == "email"
    assert results[0].metadata["thread_id"] == "thread-1"


@pytest.mark.asyncio
async def test_layered_memory_store_preserves_history_route():
    history_item = MemoryItem(
        memory_id="history-1",
        memory_type="conversation_turn",
        content="请继续之前的分析。",
        tags=["user"],
        source="thread:demo",
        metadata={"role": "user"},
    )
    structured_item = MemoryItem(
        memory_id="memory-1",
        memory_type="session_fact",
        content="用户邮箱是 demo@example.com",
        tags=["email"],
        source="chat:user_input",
    )
    history_store = _FakeStore(items=[history_item])
    structured_store = _FakeStore(items=[structured_item])
    store = LayeredMemoryStore(history_store=history_store, structured_store=structured_store)

    history_results = await store.retrieve(
        query="load_thread_history",
        context={"thread_id": "thread-1"},
        trace_context=TraceContext.new(session_id="thread-1"),
    )
    structured_results = await store.retrieve(
        query="邮箱",
        context={"thread_id": "thread-1", "include_structured": True},
        trace_context=TraceContext.new(session_id="thread-1"),
    )

    assert history_results == [history_item]
    assert structured_results == [structured_item]
    assert len(history_store.calls) == 1
    assert len(structured_store.calls) == 1
