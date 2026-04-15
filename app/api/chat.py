import asyncio
import json
import logging
import os
from typing import AsyncGenerator, Optional
from uuid import uuid4
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from app.core.schemas import TraceContext
from app.security import Guardian, emit_guardian_event
from app.services.chat_explainability import build_tool_evidence_summary
from app.services.chat_persistence import extract_user_id_from_token, save_turn_to_db, load_thread_history
from app.services.memory_writer import persist_user_input_memories

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])


class ChatRequest(BaseModel):
    query: str
    thread_id: Optional[str] = None


def _format_message(msg_type: str, **kwargs) -> str:
    """将消息转化为 SSE 格式（每行一个 JSON）。"""
    payload = {"type": msg_type}
    if msg_type == "start" and "query" in kwargs:
        payload.update({"query": kwargs["query"], "thread_id": kwargs.get("thread_id")})
    elif msg_type == "log":
        payload.update({"message": kwargs.get("message", ""), "level": kwargs.get("level", "info")})
    elif msg_type == "task_start":
        payload.update({"task_id": kwargs.get("task_id", ""), "description": kwargs.get("description", "")})
    elif msg_type == "task_running":
        payload["task_id"] = kwargs.get("task_id", "")
    elif msg_type == "tool_call":
        payload.update({"tool_name": kwargs.get("tool_name", ""), "arguments": kwargs.get("arguments", "{}")})
    elif msg_type == "tool_result":
        payload.update({"tool_name": kwargs.get("tool_name", ""), "result": kwargs.get("result", "")})
    elif msg_type == "guardian_event":
        payload.update({
            "run_id": kwargs.get("run_id", ""),
            "stage": kwargs.get("stage", ""),
            "risk_level": kwargs.get("risk_level", "low"),
            "allowed": kwargs.get("allowed", True),
            "reasons": kwargs.get("reasons", []),
            "action": kwargs.get("action", "allow"),
            "timestamp": kwargs.get("timestamp", ""),
        })
    elif msg_type == "task_complete":
        payload["task_id"] = kwargs.get("task_id", "")
    elif msg_type == "hitl_request":
        payload.update({
            "task_id": kwargs.get("task_id", ""),
            "tool_name": kwargs.get("tool_name", ""),
            "arguments": kwargs.get("arguments", "{}"),
            "description": kwargs.get("description", ""),
        })
    elif msg_type in ("thinking_token", "content_token"):
        payload["delta"] = kwargs.get("delta", "")
    elif msg_type == "final":
        payload["reply"] = kwargs.get("reply", "")
    elif msg_type == "error":
        payload["message"] = kwargs.get("message", "")
    return json.dumps(payload, ensure_ascii=False)


async def _stream_chat_response(
    request: Request,
    compiled_graph,
    query: str,
    thread_id: str,
    trace_context: TraceContext,
    reply_holder: Optional[list] = None,
    trace_user_id: Optional[str] = None,
    initial_guardian_events: Optional[list[dict]] = None,
) -> AsyncGenerator[str, None]:
    #创建异步消息队列
    queue: asyncio.Queue = asyncio.Queue()
    #将队列与当前对话线程ID关联，方便图执行过程中不同节点推送消息到前端
    request.app.state.stream_queues[thread_id] = queue

    try:
        yield _format_message("start", query=query, thread_id=thread_id)
        for event in initial_guardian_events or []:
            yield _format_message("guardian_event", **event)
        logger.info(
            "[chat] start trace_id=%s session_id=%s query_id=%s query=%s",
            trace_context.trace_id,
            trace_context.session_id,
            trace_context.query_id,
            query[:200],
        )
        
        # ── 初始 Log ──────────────────────────────────────────────────────────
        queue.put_nowait({"type": "log", "message": "🤔 解析用户意图...", "level": "info"})

        # ── 加载历史消息（上文记忆）─────────────────────────────────────────
        component_registry = request.app.state.component_registry
        history = await load_thread_history(
            thread_id,
            trace_context=trace_context,
            memory_store=component_registry.memory_store,
        )

        turn_state = {
            "messages": history + [{"role": "user", "content": query}],
            "user_input": query,
            "thread_id": thread_id,
            "trace_context": trace_context,
            "tasks": {},
            "next_action": "",
            "tool_history": [],
            "task_results": {},
            "guardian_events": [],
        }

        final_reply = ""
        task_display = {}
        # 记录已推送出的工具调用索引，防止重复推送
        emitted_tool_indices = set()
        #set()集合
        #list[dict] = []是列表，里面的元素是字典类型。
        collected_tool_calls_for_evidence: list[dict] = []
        evidence_signatures: set[str] = set()
        graph_done = asyncio.Event()

        async def _run_graph():
            nonlocal final_reply
            try:
                # 监听 LangGraph 每一个步骤
                async for step in compiled_graph.astream(
                    turn_state,
                    config={
                        "run_name": "chat_stream_turn",
                        "tags": ["api:chat", "stream", f"thread:{thread_id}"],
                        "metadata": {
                            "thread_id": thread_id,
                            "trace_id": trace_context.trace_id,
                            "query_id": trace_context.query_id,
                            "has_auth_user": bool(trace_user_id),
                            "user_id": trace_user_id,
                            "query_len": len(query or ""),
                        },
                        "configurable": {
                            "thread_id": thread_id,
                            "trace_context": trace_context.model_dump(),
                            "retriever": component_registry.retriever,
                            "memory_store": component_registry.memory_store,
                            "stream_queue": queue,
                            "hitl_pending": request.app.state.hitl_pending,
                            "user_id": trace_user_id,
                        },
                    },
                ):
                    for node_name, node_output in step.items():
                        if node_name == "__start__":
                            continue
                        if not isinstance(node_output, dict):
                            continue

                        # ── 节点状态映射到 SSE 事件 ──
                        if node_name == "controller":
                            if "next_action" in node_output:
                                action = node_output["next_action"]
                                queue.put_nowait({"type": "log", "message": f"✓ 意图: {action}", "level": "success"})
                                if action == "complex_research":
                                    queue.put_nowait({"type": "log", "message": "📋 正在规划子任务...", "level": "info"})

                        elif node_name == "planner":
                            tasks = node_output.get("tasks", {})
                            if tasks:
                                queue.put_nowait({"type": "log", "message": f"📊 已规划 {len(tasks)} 个子任务", "level": "info"})
                                for task_id, task_node in tasks.items():
                                    task_display[task_id] = {"description": task_node.description, "status": "pending"}
                                    queue.put_nowait({"type": "task_start", "task_id": task_id, "description": task_node.description})

                        elif node_name == "worker":
                            current_task_id = node_output.get("current_task_id", "")
                            
                            if "final_report" in node_output:
                                final_reply = node_output["final_report"]
                                
                            # 工具调用去重推送
                            tool_history = node_output.get("tool_history", [])
                            for idx, tool_call in enumerate(tool_history):
                                if idx in emitted_tool_indices:
                                    continue
                                emitted_tool_indices.add(idx)

                                signature = "|".join(
                                    [
                                        str(tool_call.get("task_id", "")),
                                        str(tool_call.get("tool_name", "")),
                                        str(tool_call.get("arguments", "")),
                                        str(tool_call.get("output", ""))[:200],
                                    ]
                                )
                                if signature not in evidence_signatures:
                                    evidence_signatures.add(signature)
                                    collected_tool_calls_for_evidence.append(
                                        {
                                            "task_id": tool_call.get("task_id", ""),
                                            "tool_name": tool_call.get("tool_name", ""),
                                            "arguments": tool_call.get("arguments", "{}"),
                                            "output": tool_call.get("output", ""),
                                        }
                                    )
                                
                                queue.put_nowait({"type": "tool_call", "tool_name": tool_call.get("tool_name", ""), "arguments": tool_call.get("arguments", "{}")})
                                queue.put_nowait({"type": "tool_result", "tool_name": tool_call.get("tool_name", ""), "result": tool_call.get("output", "")[:200]})

                            # 根据 tasks 中的实际状态更新前端
                            if current_task_id:
                                tasks_update = node_output.get("tasks", {})
                                if current_task_id in tasks_update:
                                    task_node = tasks_update[current_task_id]
                                    new_status = task_node.status
                                    
                                    # 只在状态变化时推送更新
                                    if current_task_id not in task_display or task_display[current_task_id]["status"] != new_status:
                                        task_display[current_task_id] = {"description": task_node.description, "status": new_status}
                                        
                                        if new_status == "running":
                                            queue.put_nowait({"type": "task_running", "task_id": current_task_id})
                                        elif new_status == "completed":
                                            queue.put_nowait({"type": "task_complete", "task_id": current_task_id})
                                        elif new_status == "suspended":
                                            error_message = task_node.error or "需要补充信息"
                                            queue.put_nowait({"type": "task_failed", "task_id": current_task_id, "error": error_message})
                                            queue.put_nowait({
                                                "type": "log",
                                                "message": f"⏸️ 子任务 {current_task_id} 挂起等待输入：{error_message}",
                                                "level": "warning",
                                            })
                                        elif new_status == "failed":
                                            error_message = task_node.error or "未知错误"
                                            queue.put_nowait({"type": "task_failed", "task_id": current_task_id, "error": error_message})
                                            queue.put_nowait({
                                                "type": "log",
                                                "message": f"❌ 子任务 {current_task_id} 执行失败：{error_message}",
                                                "level": "error",
                                            })

                        elif node_name == "reviewer":
                            # 汇总时推 log
                            queue.put_nowait({"type": "log", "message": "✍️ 正在汇总最终结果...", "level": "info"})
                            if "final_report" in node_output:
                                final_reply = node_output["final_report"]

                        elif node_name == "simple_chat":
                            if "final_report" in node_output:
                                final_reply = node_output["final_report"]

            except Exception as e:
                #logger.error()方法用于记录错误级别的日志信息，通常在捕获到异常时使用。它接受一个字符串消息和一个可选的exc_info参数。当exc_info=True时，日志记录器会将当前异常的堆栈跟踪信息包含在日志输出中，这对于调试非常有帮助。
                logger.error(f"Graph run error: {e}", exc_info=True)
                queue.put_nowait({"type": "error", "message": f"执行出错: {str(e)}"})
            finally:
                graph_done.set()

        async def _drain():
            while True:
                # 使用阻塞式 get（带超时），token 入队后立即被唤醒
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=0.2)
                except asyncio.TimeoutError:
                    # 超时检查退出条件
                    if graph_done.is_set() and queue.empty():
                        break
                    continue

                if item is None:
                    continue
                # ⚠️ 返回纯 JSON，不添加 SSE 前缀（统一由外层 generate() 处理）
                yield json.dumps(item, ensure_ascii=False)
                # 让事件循环有机会把 HTTP 写缓冲区刷新到网络，
                # 避免多个 token 被 TCP 打包成一次发送
                await asyncio.sleep(0)

        # 运行图并分发事件
        graph_task = asyncio.create_task(_run_graph())

        async for raw_json in _drain():
            yield raw_json

        await graph_task

        # 只有在最终没有 content_token 推送内容时，才做 final 兜底（由前端保证不重复渲染）
        if final_reply:
            evidences = await component_registry.retriever.retrieve(
                query=query,
                context={"tool_calls": collected_tool_calls_for_evidence},
                trace_context=trace_context,
            )
            evidence_summary = build_tool_evidence_summary(evidences)
            if evidence_summary and "## 引用来源 / 工具证据摘要" not in final_reply:
                final_reply = final_reply + evidence_summary

            final_guard = Guardian().check_final_answer(final_reply)
            final_event = emit_guardian_event(
                stage="final_answer",
                result=final_guard,
                trace_context=trace_context,
            )
            yield _format_message("guardian_event", **final_event.model_dump())
            if not final_guard.allowed:
                final_reply = final_guard.sanitized_text or "抱歉，最终答案被 Guardian 安全模块拦截。"
            elif final_guard.sanitized_text:
                final_reply = final_guard.sanitized_text

            if reply_holder is not None:
                reply_holder.append(final_reply)
            yield _format_message("log", message="✅ 执行完毕", level="success")
            yield _format_message("final", reply=final_reply)

        yield _format_message("end")

    except Exception as e:
        logger.error(f"Chat stream error: {e}", exc_info=True)
        yield _format_message("error", message=str(e))
    finally:
        request.app.state.stream_queues.pop(thread_id, None)


@router.post("/stream")
async def chat_stream(request: Request, body: ChatRequest):
    from fastapi.responses import StreamingResponse

    # ── 邀请码校验 ─────────────────────────────────────────────────────────────
    access_code = os.environ.get("ACCESS_CODE", "").strip()
    if access_code:
        provided = request.headers.get("X-Access-Code", "").strip()
        if provided != access_code:
            return JSONResponse(
                status_code=403,
                content={"detail": "邀请码错误或未提供，请在设置中填写正确的邀请码。"},
            )

    compiled_graph = request.app.state.compiled_graph
    thread_id = body.thread_id or f"web_{uuid4().hex}"
    trace_context = TraceContext.new(session_id=thread_id)
    user_guard = Guardian().check_user_input(body.query)
    user_guard_event = emit_guardian_event(
        stage="user_input",
        result=user_guard,
        trace_context=trace_context,
    )

    if not user_guard.allowed:
        async def generate_blocked():
            final_reply = "抱歉，这个请求包含 prompt injection 或敏感信息读取风险，已被 Guardian 安全模块拦截。"
            yield f"data: {_format_message('start', query=body.query, thread_id=thread_id)}\n\n"
            yield f"data: {_format_message('guardian_event', **user_guard_event.model_dump())}\n\n"
            yield f"data: {_format_message('log', message='🛡️ Guardian 已拦截高风险请求', level='warning')}\n\n"
            yield f"data: {_format_message('final', reply=final_reply)}\n\n"
            yield f"data: {_format_message('end')}\n\n"

        return StreamingResponse(
            generate_blocked(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    query_for_execution = (
        user_guard.sanitized_text
        if user_guard.action == "sanitize" and user_guard.sanitized_text
        else body.query
    )

    # Extract optional Bearer token for per-user message persistence
    auth_header = request.headers.get("Authorization", "")
    token: Optional[str] = (
        auth_header.removeprefix("Bearer ").strip()
        if auth_header.startswith("Bearer ")
        else None
    )
    trace_user_id = extract_user_id_from_token(token)
    component_registry = request.app.state.component_registry

    try:
        await persist_user_input_memories(
            memory_store=component_registry.memory_store,
            query=query_for_execution,
            thread_id=thread_id,
            user_id=trace_user_id,
            trace_context=trace_context,
        )
    except Exception as e:
        logger.warning(f"Failed to persist structured user-input memory: {e}")

    async def generate():
        reply_holder: list[str] = []
        async for message in _stream_chat_response(
            request,
            compiled_graph,
            query_for_execution,
            thread_id,
            trace_context,
            reply_holder,
            trace_user_id,
            [user_guard_event.model_dump()],
        ):
            yield f"data: {message}\n\n"

        # Persist user query + assistant reply to PostgreSQL when authenticated
        if token:
            final_reply = reply_holder[0] if reply_holder else ""
            try:
                await save_turn_to_db(token, thread_id, query_for_execution, final_reply)
            except Exception as e:
                logger.warning(f"Failed to persist turn to DB: {e}")

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


class HitlConfirmRequest(BaseModel):
    approved: bool


@router.post("/confirm/{thread_id}")
async def hitl_confirm(thread_id: str, body: HitlConfirmRequest, request: Request):
    """Human-in-the-Loop 确认端点：前端用户点击"确认/取消"后调用此接口。"""
    hitl_pending: dict = request.app.state.hitl_pending
    future: asyncio.Future = hitl_pending.get(thread_id)
    if future is None or future.done():
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="没有等待确认的操作，可能已超时或已处理。")
    future.set_result(body.approved)
    hitl_pending.pop(thread_id, None)
    action = "批准" if body.approved else "取消"
    logger.info(f"✅ [HITL] thread={thread_id} 操作已{action}")
    return {"status": "ok", "approved": body.approved}
