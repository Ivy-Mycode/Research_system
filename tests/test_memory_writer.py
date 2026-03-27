import pytest

from app.core.schemas import MemoryItem, TraceContext
from app.graph.nodes.worker import worker_node
from app.graph.state import TaskNode
from app.services.memory_writer import persist_user_input_memories


class _FakeMemoryStore:
    def __init__(self) -> None:
        self.writes: list[MemoryItem] = []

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
        return []


@pytest.mark.asyncio
async def test_persist_user_input_memories_writes_structured_facts():
    store = _FakeMemoryStore()

    written = await persist_user_input_memories(
        memory_store=store,
        query="请发到 demo@example.com，只看 2024年之后 的数据，股票代码是 600519，以后都请用中文表格输出。",
        thread_id="thread-1",
        user_id="user-1",
        trace_context=TraceContext.new(session_id="thread-1"),
    )

    assert written >= 5
    fact_kinds = {item.metadata.get("fact_kind") for item in store.writes}
    profile_kinds = {item.metadata.get("profile_kind") for item in store.writes}
    assert {"email", "date_range", "stock_code"}.issubset(fact_kinds)
    assert {"language", "format"}.issubset(profile_kinds)


@pytest.mark.asyncio
async def test_worker_node_persists_task_result_memory(monkeypatch: pytest.MonkeyPatch):
    import app.graph.nodes.worker as worker_module

    async def fake_call_llm(**kwargs):
        return {
            "content": "阿里当前估值低于近三年均值。",
            "tool_calls": [],
        }

    async def fake_get_all_tools():
        return []

    async def fake_retrieve_evidence_for_prompt(**kwargs):
        return []

    store = _FakeMemoryStore()

    monkeypatch.setattr(worker_module, "call_llm", fake_call_llm)
    monkeypatch.setattr(worker_module.tool_registry, "get_all_tools", fake_get_all_tools)
    monkeypatch.setattr(worker_module, "retrieve_evidence_for_prompt", fake_retrieve_evidence_for_prompt)

    state = {
        "current_task_id": "task_1",
        "thread_id": "thread-1",
        "user_input": "分析阿里估值",
        "messages": [{"role": "user", "content": "分析阿里估值"}],
        "tool_history": [],
        "tasks": {
            "task_1": TaskNode(
                task_id="task_1",
                description="对比阿里的估值水平",
                status="pending",
            )
        },
    }
    config = {
        "configurable": {
            "thread_id": "thread-1",
            "memory_store": store,
            "user_id": "user-1",
            "trace_context": TraceContext.new(session_id="thread-1").model_dump(),
            "hitl_pending": {},
        }
    }

    result = await worker_node(state, config)

    assert result["tasks"]["task_1"].status == "completed"
    assert result["task_results"]["task_1"] == "阿里当前估值低于近三年均值。"
    assert len(store.writes) == 1
    assert store.writes[0].memory_type == "task_result"
    assert store.writes[0].metadata["task_id"] == "task_1"


@pytest.mark.asyncio
async def test_worker_node_passes_root_and_task_queries_to_retriever(monkeypatch: pytest.MonkeyPatch):
    import app.graph.nodes.worker as worker_module

    captured: dict = {}

    async def fake_call_llm(**kwargs):
        return {
            "content": "检索后完成分析。",
            "tool_calls": [],
        }

    async def fake_get_all_tools():
        return []

    async def fake_retrieve_evidence_for_prompt(**kwargs):
        captured["query"] = kwargs["query"]
        captured["context"] = dict(kwargs.get("context") or {})
        return []

    monkeypatch.setattr(worker_module, "call_llm", fake_call_llm)
    monkeypatch.setattr(worker_module.tool_registry, "get_all_tools", fake_get_all_tools)
    monkeypatch.setattr(worker_module, "retrieve_evidence_for_prompt", fake_retrieve_evidence_for_prompt)

    state = {
        "current_task_id": "task_2",
        "thread_id": "thread-1",
        "user_input": "比较公司的营收增长和现金流质量",
        "messages": [{"role": "user", "content": "比较公司的营收增长和现金流质量"}],
        "tool_history": [],
        "tasks": {
            "task_1": TaskNode(
                task_id="task_1",
                description="提取公司近三年财务指标",
                status="completed",
                result="财务指标已整理。",
            ),
            "task_2": TaskNode(
                task_id="task_2",
                description="分析现金流质量",
                dependencies=["task_1"],
                search_queries=["现金流质量", "经营现金流 回款周期"],
                status="pending",
            ),
        },
    }
    store = _FakeMemoryStore()
    config = {
        "configurable": {
            "thread_id": "thread-1",
            "memory_store": store,
            "user_id": "user-1",
            "trace_context": TraceContext.new(session_id="thread-1").model_dump(),
            "hitl_pending": {},
        }
    }

    result = await worker_node(state, config)

    assert result["tasks"]["task_2"].status == "completed"
    assert captured["query"] == "分析现金流质量"
    assert captured["context"]["root_query"] == "比较公司的营收增长和现金流质量"
    assert captured["context"]["task_queries"] == ["现金流质量", "经营现金流 回款周期"]
    assert captured["context"]["dependency_queries"] == ["提取公司近三年财务指标"]
