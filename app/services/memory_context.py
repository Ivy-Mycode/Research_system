import asyncio
import re
from collections.abc import Iterable
from typing import Any

from app.core.memory import BaseMemoryStore
from app.core.schemas import MemoryItem, TraceContext

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_.-]+|[\u4e00-\u9fff]{2,}")
TYPE_WEIGHTS = {
    "session_fact": 1.0,
    "user_profile": 0.9,
    "task_result": 0.7,
}
TYPE_LIMITS = {
    "session_fact": 3,
    "user_profile": 2,
    "task_result": 1,
}
YEAR_PATTERN = re.compile(r"20\d{2}")


def _tokenize(text: str) -> set[str]:
    return {match.group(0).lower() for match in TOKEN_PATTERN.finditer(text or "")}


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def _memory_search_text(item: MemoryItem) -> str:
    parts = [item.content, " ".join(item.tags)]
    for key in ("fact_value", "profile_value", "profile_label", "task_description", "summary"):
        value = item.metadata.get(key)
        if value:
            parts.append(str(value))
    return " ".join(parts)


def _exact_fact_match_bonus(item: MemoryItem, query_text: str) -> float:
    fact_kind = str(item.metadata.get("fact_kind") or "").strip().lower()
    fact_value = _normalize_text(str(item.metadata.get("fact_value") or ""))
    if not fact_kind or not fact_value:
        return 0.0

    if fact_value and fact_value in query_text:
        if fact_kind == "email":
            return 2.4
        if fact_kind == "stock_code":
            return 2.1
        if fact_kind == "date_range":
            return 1.8
        return 1.4

    if fact_kind == "date_range":
        query_years = set(YEAR_PATTERN.findall(query_text))
        fact_years = set(YEAR_PATTERN.findall(fact_value))
        if query_years & fact_years:
            return 1.2

    return 0.0


def _exact_profile_match_bonus(item: MemoryItem, query_text: str) -> float:
    profile_kind = str(item.metadata.get("profile_kind") or "").strip().lower()
    profile_value = _normalize_text(str(item.metadata.get("profile_value") or ""))
    profile_label = _normalize_text(str(item.metadata.get("profile_label") or ""))

    if profile_kind == "language":
        if profile_value == "zh-cn" and any(token in query_text for token in ("中文", "汉语")):
            return 1.2
        if profile_value == "en-us" and any(token in query_text for token in ("英文", "english")):
            return 1.2
    elif profile_kind == "format":
        if profile_value == "table" and ("表格" in query_text or "table" in query_text):
            return 1.1
        if profile_value == "list" and any(token in query_text for token in ("列表", "分点", "list")):
            return 1.0
        if profile_value == "markdown" and "markdown" in query_text:
            return 1.0
    elif profile_kind == "style":
        if profile_value == "concise" and any(token in query_text for token in ("简洁", "简短", "精简")):
            return 0.9
        if profile_value == "detailed" and any(token in query_text for token in ("详细", "深入")):
            return 0.9

    if profile_label and profile_label in query_text:
        return 0.8
    return 0.0


def _dedupe_key(item: MemoryItem) -> str:
    fact_kind = str(item.metadata.get("fact_kind") or "").strip().lower()
    fact_value = _normalize_text(str(item.metadata.get("fact_value") or ""))
    if item.memory_type == "session_fact" and fact_kind and fact_value:
        return f"session_fact:{fact_kind}:{fact_value}"

    task_id = str(item.metadata.get("task_id") or "").strip()
    if item.memory_type == "task_result" and task_id:
        return f"task_result:{task_id}"

    profile_kind = str(item.metadata.get("profile_kind") or "").strip().lower()
    if item.memory_type == "user_profile" and profile_kind:
        return f"user_profile:{profile_kind}"

    return f"{item.memory_type}:{_normalize_text(item.content)}"


def _should_keep_item(item: MemoryItem, score: float, overlap: int, exact_bonus: float) -> bool:
    if item.memory_type == "task_result":
        # 无关任务结论很容易污染 prompt，这里收紧准入条件。
        if overlap == 0 and exact_bonus <= 0:
            return False
        if score < 0.95:
            return False
    return score > 0.0


def _score_memory_item(item: MemoryItem, query_text: str, query_tokens: set[str], index: int) -> tuple[float, int]:
    item_tokens = _tokenize(_memory_search_text(item))
    overlap = len(query_tokens & item_tokens)
    type_weight = TYPE_WEIGHTS.get(item.memory_type, 0.5)
    # 越新的记录 index 越小，给一点轻量 recency bonus。
    recency_bonus = max(0.0, 0.12 - index * 0.01)
    confidence_bonus = min(max(item.confidence, 0.0), 1.0) * 0.15
    overlap_bonus = overlap * 0.25
    exact_bonus = _exact_fact_match_bonus(item, query_text)
    exact_bonus += _exact_profile_match_bonus(item, query_text)
    score = type_weight + recency_bonus + confidence_bonus + overlap_bonus + exact_bonus
    if item.memory_type == "task_result" and overlap == 0 and exact_bonus <= 0:
        score -= 0.65
    return score, overlap


async def retrieve_memory_for_prompt(
    memory_store: BaseMemoryStore | None,
    query: str,
    *,
    thread_id: str,
    user_id: str | None = None,
    trace_context: TraceContext | None = None,
    top_k: int = 4,
) -> list[MemoryItem]:
    """Retrieve the most useful structured memories for the current prompt.

    Strategy for the current phase:
    - load recent structured memory from the current thread and optional user
    - apply a lightweight lexical scoring pass
    - prefer session facts, then profile, then task results
    """

    if memory_store is None or not thread_id:
        return []

    scope = "all" if user_id else "session"
    records = await memory_store.retrieve(
        query=query,
        scope=scope,
        limit=max(top_k * 3, 12),
        context={
            "thread_id": thread_id,
            "user_id": user_id,
            "include_structured": True,
            "memory_types": ["session_fact", "task_result", "user_profile"],
        },
        trace_context=trace_context,
    )

    if not records:
        return []

    query_text = _normalize_text(query)
    query_tokens = _tokenize(query)
    scored: list[tuple[float, int, int, MemoryItem]] = []
    for index, item in enumerate(records):
        score, overlap = _score_memory_item(item, query_text, query_tokens, index)
        exact_bonus = _exact_fact_match_bonus(item, query_text)
        if not _should_keep_item(item, score, overlap, exact_bonus):
            continue
        scored.append((score, overlap, index, item))
    scored.sort(key=lambda row: (row[0], row[1], -row[2]), reverse=True)

    selected: list[MemoryItem] = []
    seen_keys: set[str] = set()
    type_counts: dict[str, int] = {}
    for _, _, _, item in scored:
        dedupe_key = _dedupe_key(item)
        if dedupe_key in seen_keys:
            continue
        limit_for_type = TYPE_LIMITS.get(item.memory_type, top_k)
        if type_counts.get(item.memory_type, 0) >= limit_for_type:
            continue
        selected.append(item)
        seen_keys.add(dedupe_key)
        type_counts[item.memory_type] = type_counts.get(item.memory_type, 0) + 1
        if len(selected) >= top_k:
            break
    return selected


def build_memory_context_block(
    items: Iterable[MemoryItem],
    *,
    title: str = "相关记忆",
) -> str:
    memory_items = list(items)
    if not memory_items:
        return ""

    lines = [f"\n\n【{title}】"]
    for index, item in enumerate(memory_items, start=1):
        excerpt = item.content.replace("\n", " ").strip()
        excerpt = excerpt[:220] + ("…" if len(excerpt) > 220 else "")
        lines.append(
            f"{index}. type={item.memory_type} | source={item.source} | confidence={item.confidence:.2f}"
        )
        lines.append(f"   内容={excerpt}")
    return "\n".join(lines) + "\n"


def serialize_memory_hit(item: MemoryItem) -> dict[str, Any]:
    return {
        "memory_id": item.memory_id,
        "memory_type": item.memory_type,
        "content": item.content,
        "source": item.source,
        "confidence": round(float(item.confidence), 4),
        "tags": list(item.tags or []),
        "metadata": dict(item.metadata or {}),
    }


async def emit_memory_hits(
    items: Iterable[MemoryItem],
    *,
    stream_queue: asyncio.Queue | None = None,
) -> None:
    if stream_queue is None:
        return

    for item in items:
        stream_queue.put_nowait(
            {
                "type": "memory_hit",
                **serialize_memory_hit(item),
            }
        )
