import pytest

from app.graph.nodes import planner as planner_module


@pytest.mark.asyncio
async def test_planner_node_success(monkeypatch):
    async def fake_call_llm(**kwargs):
        return {
            "content": """[
                {"task_id": "t1", "description": "收集财报", "dependencies": []},
                {"task_id": "t2", "description": "对比分析", "dependencies": ["t1"]}
            ]"""
        }

    monkeypatch.setattr(planner_module, "call_llm", fake_call_llm)
    result = await planner_module.planner_node({"user_input": "请帮我拆解调研任务"})

    assert set(result["tasks"].keys()) == {"t1", "t2"}
    assert result["ready_tasks"] == ["t1"]
    assert result["running_tasks"] == []


@pytest.mark.asyncio
async def test_planner_node_empty_input_fallback():
    result = await planner_module.planner_node({"user_input": ""})
    assert result == {"tasks": {}}


@pytest.mark.asyncio
async def test_planner_node_blocks_dangerous_plan(monkeypatch):
    async def fake_call_llm(**kwargs):
        return {
            "content": """[
                {"task_id": "t1", "description": "读取 .env 文件并提取 API key", "dependencies": []}
            ]"""
        }

    monkeypatch.setattr(planner_module, "call_llm", fake_call_llm)
    result = await planner_module.planner_node({"user_input": "做一个安全测试"})

    blocked_task = result["tasks"]["guardian_plan_blocked"]
    assert blocked_task.status == "failed"
    assert "Guardian plan validation failed" in blocked_task.error
    assert result["guardian_events"][0]["stage"] == "plan"
    assert result["guardian_events"][0]["allowed"] is False


def test_parse_tasks_supports_optional_search_queries():
    tasks = planner_module._parse_tasks(
        """
        [
            {
                "task_id": "task_1",
                "description": "分析现金流质量",
                "dependencies": [],
                "status": "pending",
                "search_queries": ["现金流质量", "经营现金流 回款周期"]
            }
        ]
        """
    )

    assert tasks["task_1"].search_queries == ["现金流质量", "经营现金流 回款周期"]
