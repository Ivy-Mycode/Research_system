from app.services.memory_extractor import (
    build_task_result_memory_item,
    extract_user_input_memory_items,
)


def test_extract_user_input_memory_items_captures_email_dates_and_stock_codes():
    items = extract_user_input_memory_items(
        "请把分析结果发到 demo@example.com，只看 2023年之后 的数据，并重点分析 600519 和 AAPL。",
        thread_id="thread-1",
        user_id="user-1",
    )

    by_kind = {item.metadata.get("fact_kind"): item for item in items if item.memory_type == "session_fact"}
    stock_values = {
        item.metadata.get("fact_value")
        for item in items
        if item.metadata.get("fact_kind") == "stock_code"
    }

    assert by_kind["email"].metadata["fact_value"] == "demo@example.com"
    assert by_kind["date_range"].metadata["fact_value"] == "2023年之后"
    assert "600519" in stock_values
    assert "AAPL" in stock_values


def test_build_task_result_memory_item_creates_compact_summary():
    item = build_task_result_memory_item(
        task_id="task_1",
        task_description="对比阿里巴巴和腾讯的估值水平",
        result="阿里当前估值低于近三年均值，腾讯估值接近中位数，主要差异来自利润增速预期。",
        thread_id="thread-1",
        user_id="user-1",
    )

    assert item is not None
    assert item.memory_type == "task_result"
    assert item.metadata["task_id"] == "task_1"
    assert "关键结论" in item.content


def test_extract_user_input_memory_items_captures_user_profile_preferences():
    items = extract_user_input_memory_items(
        "以后都请用中文输出，最好用表格展示，并且回答尽量简洁。",
        thread_id="thread-1",
        user_id="user-1",
    )

    profiles = {
        item.metadata.get("profile_kind"): item
        for item in items
        if item.memory_type == "user_profile"
    }

    assert profiles["language"].metadata["profile_value"] == "zh-CN"
    assert profiles["format"].metadata["profile_value"] == "table"
    assert profiles["style"].metadata["profile_value"] == "concise"
