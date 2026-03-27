import hashlib
import re
from typing import Iterable

from app.core.schemas import MemoryItem

EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
STOCK_CODE_PATTERN = re.compile(r"\b(?:\d{6}|[A-Za-z]{1,5}(?:\.[A-Za-z]{2,4})?)\b")
FULL_DATE_RANGE_PATTERN = re.compile(
    r"(?P<start>\d{4}[年/-]\d{1,2}[月/-]\d{1,2}日?)\s*(?:到|至|~|—|-)\s*(?P<end>\d{4}[年/-]\d{1,2}[月/-]\d{1,2}日?)"
)
YEAR_BOUNDARY_PATTERN = re.compile(
    r"(?P<year>20\d{2})年\s*(?P<direction>之后|以后|以来|开始|之前|以前|截止)"
)

_COMMON_TICKERS = {"AAPL", "MSFT", "TSLA", "NVDA", "AMD", "META", "GOOG", "AMZN", "BABA"}
_EXCLUDED_UPPER_WORDS = {"AI", "API", "RAG", "SQL", "JSON", "CSV", "PDF", "DOCX", "MCP", "LLM"}


def _stable_memory_id(prefix: str, scope_key: str, value: str) -> str:
    digest = hashlib.sha1(f"{prefix}|{scope_key}|{value}".encode("utf-8")).hexdigest()[:16]
    return f"{prefix}-{digest}"


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _stable_profile_memory_id(scope_key: str, profile_kind: str) -> str:
    digest = hashlib.sha1(f"profile|{scope_key}|{profile_kind}".encode("utf-8")).hexdigest()[:16]
    return f"user-profile-{digest}"


def _unique(items: Iterable[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item and item not in seen:
            result.append(item)
            seen.add(item)
    return result


def _extract_stock_codes(query: str) -> list[str]:
    candidates = []
    for match in STOCK_CODE_PATTERN.finditer(query):
        value = match.group(0).strip()
        if value.isdigit():
            if len(value) == 6:
                candidates.append(value)
            continue

        normalized = value.upper()
        if "." in normalized or normalized in _COMMON_TICKERS:
            candidates.append(normalized)
            continue

        # 仅保留非常像 ticker 的短大写词，避免把普通英文句子当成代码。
        if normalized.isupper() and 2 <= len(normalized) <= 5 and normalized not in _EXCLUDED_UPPER_WORDS:
            candidates.append(normalized)

    return _unique(candidates)


def _extract_date_ranges(query: str) -> list[str]:
    values: list[str] = []

    for match in FULL_DATE_RANGE_PATTERN.finditer(query):
        start = _normalize_whitespace(match.group("start"))
        end = _normalize_whitespace(match.group("end"))
        values.append(f"{start} -> {end}")

    for match in YEAR_BOUNDARY_PATTERN.finditer(query):
        year = match.group("year")
        direction = match.group("direction")
        values.append(f"{year}年{direction}")

    return _unique(values)


def extract_user_input_memory_items(
    query: str,
    *,
    thread_id: str,
    user_id: str | None = None,
    source: str = "chat:user_input",
) -> list[MemoryItem]:
    """Extract minimal structured facts from raw user input.

    Current scope is intentionally narrow:
    - email
    - date / date range hints
    - stock / ticker codes
    """

    normalized_query = _normalize_whitespace(query)
    if not normalized_query:
        return []

    scope_key = user_id or thread_id
    metadata_base = {
        "thread_id": thread_id,
        "user_id": user_id,
        "raw_query": normalized_query[:500],
    }
    memory_items: list[MemoryItem] = []

    for email in _unique(match.group(0) for match in EMAIL_PATTERN.finditer(query)):
        memory_items.append(
            MemoryItem(
                memory_id=_stable_memory_id("session-fact-email", scope_key, email.lower()),
                memory_type="session_fact",
                content=f"用户邮箱是 {email}",
                tags=["email", "contact"],
                source=source,
                confidence=0.98,
                metadata={**metadata_base, "fact_kind": "email", "fact_value": email},
            )
        )

    for date_range in _extract_date_ranges(query):
        memory_items.append(
            MemoryItem(
                memory_id=_stable_memory_id("session-fact-date", scope_key, date_range),
                memory_type="session_fact",
                content=f"用户关注的时间范围是 {date_range}",
                tags=["date_range", "time_constraint"],
                source=source,
                confidence=0.9,
                metadata={**metadata_base, "fact_kind": "date_range", "fact_value": date_range},
            )
        )

    for code in _extract_stock_codes(query):
        memory_items.append(
            MemoryItem(
                memory_id=_stable_memory_id("session-fact-stock", scope_key, code),
                memory_type="session_fact",
                content=f"用户提到的股票代码是 {code}",
                tags=["stock_code", "finance"],
                source=source,
                confidence=0.93,
                metadata={**metadata_base, "fact_kind": "stock_code", "fact_value": code},
            )
        )

    memory_items.extend(
        extract_user_profile_memory_items(
            query,
            thread_id=thread_id,
            user_id=user_id,
            source=source,
        )
    )

    return memory_items


def extract_user_profile_memory_items(
    query: str,
    *,
    thread_id: str,
    user_id: str | None = None,
    source: str = "chat:user_input",
) -> list[MemoryItem]:
    """Extract stable user preferences from raw input.

    Current phase intentionally supports a small, high-value subset:
    - output language
    - output format
    - answer style
    """

    normalized_query = _normalize_whitespace(query)
    if not normalized_query:
        return []

    scope_key = user_id or thread_id
    metadata_base = {
        "thread_id": thread_id,
        "user_id": user_id,
        "raw_query": normalized_query[:500],
    }
    lowered = normalized_query.lower()
    profile_items: list[MemoryItem] = []

    language_value = None
    language_label = None
    if any(token in normalized_query for token in ("中文", "汉语", "中文回答", "中文输出")):
        language_value = "zh-CN"
        language_label = "中文"
    elif any(token in lowered for token in ("english", "in english")) or "英文" in normalized_query:
        language_value = "en-US"
        language_label = "英文"
    if language_value:
        profile_items.append(
            MemoryItem(
                memory_id=_stable_profile_memory_id(scope_key, "language"),
                memory_type="user_profile",
                content=f"用户偏好使用{language_label}输出",
                tags=["profile", "language", language_label],
                source=source,
                confidence=0.92,
                metadata={
                    **metadata_base,
                    "profile_kind": "language",
                    "profile_value": language_value,
                    "profile_label": language_label,
                },
            )
        )

    format_value = None
    format_label = None
    if "表格" in normalized_query or "table" in lowered:
        format_value = "table"
        format_label = "表格"
    elif "列表" in normalized_query or "list" in lowered or "分点" in normalized_query:
        format_value = "list"
        format_label = "列表"
    elif "markdown" in lowered:
        format_value = "markdown"
        format_label = "Markdown"
    if format_value:
        profile_items.append(
            MemoryItem(
                memory_id=_stable_profile_memory_id(scope_key, "format"),
                memory_type="user_profile",
                content=f"用户偏好使用{format_label}形式呈现结果",
                tags=["profile", "format", format_value],
                source=source,
                confidence=0.88,
                metadata={
                    **metadata_base,
                    "profile_kind": "format",
                    "profile_value": format_value,
                    "profile_label": format_label,
                },
            )
        )

    style_value = None
    style_label = None
    if any(token in normalized_query for token in ("简洁", "简短", "精简")):
        style_value = "concise"
        style_label = "简洁"
    elif any(token in normalized_query for token in ("详细", "深入", "尽可能详细")):
        style_value = "detailed"
        style_label = "详细"
    if style_value:
        profile_items.append(
            MemoryItem(
                memory_id=_stable_profile_memory_id(scope_key, "style"),
                memory_type="user_profile",
                content=f"用户偏好{style_label}风格的回答",
                tags=["profile", "style", style_value],
                source=source,
                confidence=0.86,
                metadata={
                    **metadata_base,
                    "profile_kind": "style",
                    "profile_value": style_value,
                    "profile_label": style_label,
                },
            )
        )

    return profile_items


def build_task_result_memory_item(
    *,
    task_id: str,
    task_description: str,
    result: str,
    thread_id: str,
    user_id: str | None = None,
    source: str = "graph:worker",
) -> MemoryItem | None:
    """Create a compact task-result memory item for future reuse."""

    normalized_result = _normalize_whitespace(result)
    if not normalized_result:
        return None

    summary = normalized_result[:400] + ("…" if len(normalized_result) > 400 else "")
    description = _normalize_whitespace(task_description)[:160]
    content = f"任务 {task_id}（{description}）的关键结论：{summary}"
    return MemoryItem(
        memory_id=_stable_memory_id("task-result", thread_id, task_id),
        memory_type="task_result",
        content=content,
        tags=["task_result", task_id],
        source=source,
        confidence=0.88,
        metadata={
            "thread_id": thread_id,
            "user_id": user_id,
            "task_id": task_id,
            "task_description": description,
            "summary": summary,
        },
    )
