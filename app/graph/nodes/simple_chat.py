import asyncio
import logging
from langchain_core.runnables import RunnableConfig
from app.llm.wrapper import call_llm_stream
from app.core.schemas import TraceContext
from app.graph.state import AgentState
from app.llm.prompt_manager import render
from app.services.memory_context import (
    build_memory_context_block,
    emit_memory_hits,
    retrieve_memory_for_prompt,
)
from app.services.retrieval_context import (
    build_retrieval_context_block,
    retrieve_evidence_for_prompt,
)
from app.security import Guardian, emit_guardian_event

logger = logging.getLogger(__name__)


async def _stream_content(queue, content: str, chunk_size: int = 80) -> None:
    if not queue:
        return
    for i in range(0, len(content), chunk_size):
        queue.put_nowait({"type": "content_token", "delta": content[i:i + chunk_size]})
        await asyncio.sleep(0)


def _to_openai_dict(m) -> dict:
    if isinstance(m, dict):
        return m
    role = {"human": "user", "ai": "assistant", "system": "system"}.get(
        getattr(m, "type", ""), "user"
    )
    return {"role": role, "content": getattr(m, "content", "")}


def _build_tool_context(state: AgentState) -> str:
    history = state.get("tool_history") or []
    if not history:
        return ""
    lines = []
    for item in history[-20:]:  # 只取最近 20 条工具调用记录，避免上下文过大，snippet是工具调用结果的前100字符摘要
        tc = item if isinstance(item, dict) else dict(item)
        snippet = tc.get("output", "")[:100].replace("\n", " ")
        lines.append(
            f"  - [{tc.get('task_id', '')}] {tc.get('tool_name', '')}({tc.get('arguments', '')}) → {snippet}"
        )
    return "\n\n【本轮使用的工具（摘要）】\n" + "\n".join(lines) + "\n"


async def simple_chat_node(state: AgentState, config: RunnableConfig) -> dict:
    # 核心修改：从 config 安全获取 queue
    configurable = config.get("configurable", {})
    queue = configurable.get("stream_queue")
    retriever = configurable.get("retriever")
    memory_store = configurable.get("memory_store")
    user_id = configurable.get("user_id")
    trace_payload = configurable.get("trace_context") or {}
    trace_context = state.get("trace_context")
    if trace_context is None and isinstance(trace_payload, dict) and trace_payload.get("trace_id"):
        trace_context = TraceContext(**trace_payload)

    messages = [_to_openai_dict(m) for m in state.get("messages", [])]
    query = state.get("user_input", "")
    thread_id = state.get("thread_id", "")
    retrieved_memories = await retrieve_memory_for_prompt(
        memory_store=memory_store,
        query=query,
        thread_id=thread_id,
        user_id=user_id,
        trace_context=trace_context,
    )
    await emit_memory_hits(retrieved_memories, stream_queue=queue)
    retrieved_evidence = await retrieve_evidence_for_prompt(
        retriever=retriever,
        query=query,
        context={
            "tool_history": state.get("tool_history", []),
            "root_query": query,
            "task_query": query,
            "task_description": query,
        },
        trace_context=trace_context,
    )
    system = (
        render("simple_chat")
        + build_memory_context_block(retrieved_memories)
        + _build_tool_context(state)
        + build_retrieval_context_block(retrieved_evidence)
    )
    full_content = ""

    async for chunk in call_llm_stream(messages=messages, system=system, temperature=0.3, role="simple_chat"):
        if chunk.get("done"):
            break
        c = chunk.get("content", "")
        if c:
            full_content += c

    content = full_content or ""
    final_guard = Guardian().check_final_answer(content)
    final_event = emit_guardian_event(
        stage="final_answer",
        result=final_guard,
        trace_context=trace_context,
        stream_queue=queue,
    )
    if not final_guard.allowed:
        content = final_guard.sanitized_text or "抱歉，最终答案被 Guardian 安全模块拦截。"
    elif final_guard.sanitized_text:
        content = final_guard.sanitized_text
    await _stream_content(queue, content)
    return {
        "final_report": content,
        "messages": [{"role": "assistant", "content": content}],
        "guardian_events": [final_event.model_dump()],
    }
