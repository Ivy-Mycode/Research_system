import pytest

from app.core.schemas import MemoryItem, TraceContext
from app.graph.nodes.simple_chat import simple_chat_node
from app.services.memory_context import (
    build_memory_context_block,
    retrieve_memory_for_prompt,
)


class _FakeMemoryStore:
    def __init__(self, items: list[MemoryItem]) -> None:
        self.items = items
        self.calls: list[dict] = []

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

    async def write(self, item: MemoryItem, trace_context: TraceContext | None = None) -> None:
        return None


@pytest.mark.asyncio
async def test_retrieve_memory_for_prompt_prefers_overlap_and_session_facts():
    store = _FakeMemoryStore(
        items=[
            MemoryItem(
                memory_id="task-1",
                memory_type="task_result",
                content="任务 task_1 的关键结论：阿里估值偏低。",
                tags=["task_result"],
                source="graph:worker",
                confidence=0.88,
                metadata={"task_description": "分析阿里估值"},
            ),
            MemoryItem(
                memory_id="email-1",
                memory_type="session_fact",
                content="用户邮箱是 demo@example.com",
                tags=["email", "contact"],
                source="chat:user_input",
                confidence=0.98,
                metadata={"fact_value": "demo@example.com"},
            ),
            MemoryItem(
                memory_id="stock-1",
                memory_type="session_fact",
                content="用户提到的股票代码是 600519",
                tags=["stock_code", "finance"],
                source="chat:user_input",
                confidence=0.93,
                metadata={"fact_value": "600519"},
            ),
        ]
    )

    results = await retrieve_memory_for_prompt(
        memory_store=store,
        query="帮我继续分析 600519 的估值",
        thread_id="thread-1",
        user_id="user-1",
        trace_context=TraceContext.new(session_id="thread-1"),
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].memory_id == "stock-1"
    assert store.calls[0]["scope"] == "all"
    assert store.calls[0]["context"]["include_structured"] is True


@pytest.mark.asyncio
async def test_retrieve_memory_for_prompt_dedupes_duplicate_session_facts():
    store = _FakeMemoryStore(
        items=[
            MemoryItem(
                memory_id="stock-1",
                memory_type="session_fact",
                content="用户提到的股票代码是 600519",
                tags=["stock_code", "finance"],
                source="chat:user_input",
                confidence=0.93,
                metadata={"fact_kind": "stock_code", "fact_value": "600519"},
            ),
            MemoryItem(
                memory_id="stock-2",
                memory_type="session_fact",
                content="用户提到的股票代码是 600519",
                tags=["stock_code", "finance"],
                source="chat:user_input",
                confidence=0.91,
                metadata={"fact_kind": "stock_code", "fact_value": "600519"},
            ),
        ]
    )

    results = await retrieve_memory_for_prompt(
        memory_store=store,
        query="继续分析 600519",
        thread_id="thread-1",
        trace_context=TraceContext.new(session_id="thread-1"),
        top_k=3,
    )

    assert len(results) == 1
    assert results[0].metadata["fact_value"] == "600519"


@pytest.mark.asyncio
async def test_retrieve_memory_for_prompt_filters_irrelevant_task_results():
    store = _FakeMemoryStore(
        items=[
            MemoryItem(
                memory_id="task-1",
                memory_type="task_result",
                content="任务 task_1 的关键结论：阿里估值偏低。",
                tags=["task_result"],
                source="graph:worker",
                confidence=0.88,
                metadata={"task_id": "task_1", "task_description": "分析阿里估值"},
            ),
            MemoryItem(
                memory_id="email-1",
                memory_type="session_fact",
                content="用户邮箱是 demo@example.com",
                tags=["email", "contact"],
                source="chat:user_input",
                confidence=0.98,
                metadata={"fact_kind": "email", "fact_value": "demo@example.com"},
            ),
        ]
    )

    results = await retrieve_memory_for_prompt(
        memory_store=store,
        query="把结果发到 demo@example.com",
        thread_id="thread-1",
        user_id="user-1",
        trace_context=TraceContext.new(session_id="thread-1"),
        top_k=3,
    )

    assert [item.memory_id for item in results] == ["email-1"]


@pytest.mark.asyncio
async def test_retrieve_memory_for_prompt_keeps_profile_memory_for_generic_follow_up():
    store = _FakeMemoryStore(
        items=[
            MemoryItem(
                memory_id="profile-language",
                memory_type="user_profile",
                content="用户偏好使用中文输出",
                tags=["profile", "language", "中文"],
                source="chat:user_input",
                confidence=0.92,
                metadata={"profile_kind": "language", "profile_value": "zh-CN", "profile_label": "中文"},
            ),
            MemoryItem(
                memory_id="profile-format",
                memory_type="user_profile",
                content="用户偏好使用表格形式呈现结果",
                tags=["profile", "format", "table"],
                source="chat:user_input",
                confidence=0.88,
                metadata={"profile_kind": "format", "profile_value": "table", "profile_label": "表格"},
            ),
        ]
    )

    results = await retrieve_memory_for_prompt(
        memory_store=store,
        query="继续分析一下",
        thread_id="thread-1",
        user_id="user-1",
        trace_context=TraceContext.new(session_id="thread-1"),
        top_k=3,
    )

    memory_ids = {item.memory_id for item in results}
    assert "profile-language" in memory_ids
    assert "profile-format" in memory_ids


def test_build_memory_context_block_formats_items():
    block = build_memory_context_block(
        [
            MemoryItem(
                memory_id="email-1",
                memory_type="session_fact",
                content="用户邮箱是 demo@example.com",
                tags=["email"],
                source="chat:user_input",
                confidence=0.98,
            )
        ]
    )

    assert "相关记忆" in block
    assert "session_fact" in block
    assert "demo@example.com" in block


@pytest.mark.asyncio
async def test_simple_chat_node_injects_memory_context(monkeypatch: pytest.MonkeyPatch):
    import app.graph.nodes.simple_chat as simple_chat_module

    captured: dict = {}

    async def fake_call_llm_stream(*, messages, system, temperature, role):
        captured["system"] = system
        yield {"content": "好的，我继续分析。"}
        yield {"done": True}

    async def fake_retrieve_evidence_for_prompt(**kwargs):
        return []

    monkeypatch.setattr(simple_chat_module, "call_llm_stream", fake_call_llm_stream)
    monkeypatch.setattr(simple_chat_module, "retrieve_evidence_for_prompt", fake_retrieve_evidence_for_prompt)

    state = {
        "thread_id": "thread-1",
        "trace_context": TraceContext.new(session_id="thread-1"),
        "messages": [{"role": "user", "content": "继续分析"}],
        "user_input": "继续分析 600519",
        "tool_history": [],
    }
    config = {
        "configurable": {
            "memory_store": _FakeMemoryStore(
                items=[
                    MemoryItem(
                        memory_id="stock-1",
                        memory_type="session_fact",
                        content="用户提到的股票代码是 600519",
                        tags=["stock_code"],
                        source="chat:user_input",
                        confidence=0.93,
                        metadata={"fact_value": "600519"},
                    ),
                    MemoryItem(
                        memory_id="profile-language",
                        memory_type="user_profile",
                        content="用户偏好使用中文输出",
                        tags=["profile", "language", "中文"],
                        source="chat:user_input",
                        confidence=0.92,
                        metadata={"profile_kind": "language", "profile_value": "zh-CN", "profile_label": "中文"},
                    ),
                ]
            ),
            "user_id": "user-1",
            "trace_context": TraceContext.new(session_id="thread-1").model_dump(),
        }
    }

    result = await simple_chat_node(state, config)

    assert "相关记忆" in captured["system"]
    assert "600519" in captured["system"]
    assert "中文输出" in captured["system"]
    assert result["final_report"] == "好的，我继续分析。"
