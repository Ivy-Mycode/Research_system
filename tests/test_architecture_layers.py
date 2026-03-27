import pytest

from app.core.memory import BaseMemoryStore
from app.core.retrievers import LegacyRetriever
from app.core.router import build_default_component_registry
from app.core.schemas import Evidence, MemoryItem, TraceContext
from app.services.chat_explainability import build_tool_evidence_summary
from app.services.chat_persistence import load_thread_history


class FakeMemoryStore(BaseMemoryStore):
    async def write(self, item: MemoryItem, trace_context: TraceContext | None = None) -> None:
        return None

    async def retrieve(
        self,
        query: str,
        scope: str = "session",
        limit: int = 10,
        context: dict | None = None,
        trace_context: TraceContext | None = None,
    ) -> list[MemoryItem]:
        return [
            MemoryItem(
                memory_id="summary-1",
                memory_type="summary",
                content="用户正在补充上一轮分析所需的信息。",
                tags=["system", "summary"],
                source="thread:test-thread",
                confidence=0.9,
                metadata={"role": "system", "thread_id": "test-thread"},
            ),
            MemoryItem(
                memory_id="msg-1",
                memory_type="conversation_turn",
                content="请继续之前的研究。",
                tags=["user"],
                source="thread:test-thread",
                confidence=1.0,
                metadata={"role": "user", "thread_id": "test-thread"},
            ),
        ]


@pytest.mark.asyncio
async def test_legacy_retriever_converts_tool_history_to_evidence():
    retriever = LegacyRetriever()
    trace_context = TraceContext.new(session_id="thread-1")

    result = await retriever.retrieve(
        query="分析最新财报",
        context={
            "tool_calls": [
                {
                    "task_id": "task_1",
                    "tool_name": "tavily_search",
                    "arguments": '{"query":"财报"}',
                    "output": "搜索到了三篇相关新闻。",
                }
            ]
        },
        trace_context=trace_context,
    )

    assert len(result) == 1
    assert result[0].source == "tavily_search"
    assert result[0].route == "legacy_tool_history"
    assert result[0].metadata["task_id"] == "task_1"


@pytest.mark.asyncio
async def test_load_thread_history_via_memory_store_adapter():
    trace_context = TraceContext.new(session_id="test-thread")

    history = await load_thread_history(
        "test-thread",
        trace_context=trace_context,
        memory_store=FakeMemoryStore(),
    )

    assert history == [
        {"role": "system", "content": "【早期对话摘要】用户正在补充上一轮分析所需的信息。"},
        {"role": "user", "content": "请继续之前的研究。"},
    ]


def test_build_tool_evidence_summary_accepts_evidence_models():
    evidence = Evidence(
        content="这是结构化证据内容",
        source="legacy_tool",
        score=0.8,
        route="legacy_tool_history",
        metadata={"arguments": '{"foo":"bar"}'},
    )
    summary = build_tool_evidence_summary([evidence])

    assert "legacy_tool" in summary
    assert "legacy_tool_history" in summary
    assert "这是结构化证据内容" in summary


def test_default_component_registry_contains_new_extension_points():
    registry = build_default_component_registry()

    assert registry.retriever is not None
    assert registry.memory_store is not None
    assert registry.get_skill("passthrough") is not None
