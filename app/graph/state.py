from typing import Any, Dict, List, TypedDict, Annotated, Optional

from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages
from app.core.schemas import TraceContext



class TaskNode(BaseModel):
    task_id: str
    description: str
    status: str = "pending"
    #field(default_factory=list) 用于在 Pydantic 模型中定义一个字段的默认值为一个新的空列表。这样每个实例都会有自己的独立列表，避免了多个实例共享同一个列表导致的副作用问题。
    dependencies: List[str] = Field(default_factory=list)
    search_queries: List[str] = Field(default_factory=list)
    #DAG全称有向无环图（Directed Acyclic Graph），是一种由节点和有向边组成的图结构，其中不存在从一个节点出发经过若干边又回到该节点的路径。DAG常用于表示任务调度、数据处理流程等场景，确保任务之间的依赖关系不会形成循环，从而保证执行的正确性和效率。
    result: Optional[str] = None
    error: Optional[str] = None


class ToolCall(TypedDict):
    task_id: str
    tool_name: str
    arguments: str   # JSON 字符串
    output: str      # 截断后的工具输出

#reducer: 用于将多个输入值合并成一个输出值。
# 在状态管理中，reducer 通常用于处理状态更新逻辑，将新的状态与旧的状态进行合并或替换。
# 通过定义不同的 reducer，可以实现各种复杂的状态更新策略，例如合并字典、拼接列表、取最后一个值等。
# 这些 reducer 可以在并行 worker 同时更新状态时确保数据的一致性和正确性。
def merge_dicts(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    """通用 dict 合并 reducer：右侧覆盖左侧，用于并行 worker 写入。
    支持传入 {"__clear__": True, ...} 来清空旧状态。
    """
    if right is not None and right.get("__clear__", False):
        new_dict = dict(right)
        new_dict.pop("__clear__", None)
        return new_dict

    
    merged = dict(left or {})#创建一个新的字典，包含 left 的内容，如果 left 是 None 则使用一个空字典
    merged.update(right or {})#将 right 的内容更新到 merged 中，如果 right 是 None 则使用一个空字典，这样就不会改变 merged 的内容
    return merged


def concat_lists(left: Optional[List], right: Optional[List]) -> List:
    """None 安全的列表拼接 reducer，防止 checkpointer 恢复时 left=None 报错。
    支持传入 ["__clear__", ...] 来清空旧状态。
    """
    if right and right[0] == "__clear__":
        return right[1:]
    return (left or []) + (right or [])


def take_last(left: Any, right: Any) -> Any:
    """取最后一个值的 reducer，用于并发更新时只保留最新值。"""
    return right if right is not None else left


def set_union(left: Optional[List[str]], right: Optional[List[str]]) -> List[str]:
    """集合并集 reducer：合并两个列表，去重，顺序稳定。
    用于并行 worker 同时向 ready_tasks 写入新解锁的任务 ID，防止重复。
    支持传入 ["__clear__", ...] 来清空旧状态。
    """
    if right and "__clear__" in right:
        return [x for x in right if x != "__clear__"]
        
    base = list(left or [])
    seen = set(base)
    for item in (right or []):
        if item not in seen:
            base.append(item)
            seen.add(item)
    return base


def add_int(left: Optional[int], right: Optional[int]) -> int:
    """整数累加 reducer，用于并行 worker 各自累计完成/失败计数。"""
    return (left or 0) + (right or 0)


class AgentState(TypedDict, total=False):
    # ── 对话记录（仅 user / assistant 消息，由 add_messages 自动追加）
    messages: Annotated[List[Any], add_messages]

    # ── 执行状态
    thread_id: str
    trace_context: TraceContext
    user_input: str
    next_action: str
    current_task_id: Annotated[str, take_last]  # 支持并发更新

    # ── 任务图（planner 生成，controller 调度，worker 更新 status/result）
    tasks: Annotated[Dict[str, Any], merge_dicts]

    # ── 工具调用日志（worker 每次调用工具后追加）
    tool_history: Annotated[List[Any], concat_lists]

    # ── Guardian 安全检查事件（用于日志 / trace / 前端展示）
    guardian_events: Annotated[List[Any], concat_lists]

    # ── 任务执行结果（task_id → LLM 综合回答，reviewer 汇总用）
    task_results: Annotated[Dict[str, Any], merge_dicts]

    # ── 最终报告（reviewer / simple_chat 写入）
    final_report: Annotated[str, take_last]

    # ── 任务调度队列（planner 初始化，worker 完成后更新）
    # set_union 保证并行 worker 同时写入时不产生重复 ID
    ready_tasks: Annotated[List[str], set_union]

    # running_tasks 仅供调试/UI 展示，不参与核心调度逻辑
    running_tasks: Annotated[List[str], set_union]
