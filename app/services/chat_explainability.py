from app.core.schemas import Evidence


def _coerce_to_evidence(item: Evidence | dict) -> Evidence:
    if isinstance(item, Evidence):
        return item
    return Evidence(
        content=str(item.get("output", "")).strip(),
        source=str(item.get("tool_name", "")).strip() or "unknown_tool",
        score=float(item.get("score", 0.0) or 0.0),
        route=str(item.get("route", "legacy_tool_history")),
        timestamp=item.get("timestamp"),
        metadata={
            "task_id": item.get("task_id", ""),
            "arguments": item.get("arguments", "{}"),
        },
    )


def build_tool_evidence_summary(
    evidences: list[Evidence] | list[dict],
    max_items: int = 8,
) -> str:
    if not evidences:
        return ""

    normalized = [_coerce_to_evidence(item) for item in evidences]
    lines = ["\n\n---\n\n## 引用来源 / 工具证据摘要"]
    for idx, item in enumerate(normalized[:max_items], start=1):
        raw_args = str(item.metadata.get("arguments", "{}")).strip() or "{}"
        raw_output = item.content.replace("\n", " ").strip()
        output_excerpt = (raw_output[:140] + "…") if len(raw_output) > 140 else raw_output
        lines.append(f"{idx}. **{item.source}**")
        lines.append(f"   - 参数：`{raw_args}`")
        lines.append(f"   - 检索路由：`{item.route}`")
        lines.append(f"   - 证据摘录：{output_excerpt or '（无输出）'}")

    if len(normalized) > max_items:
        lines.append(f"\n> 其余 {len(normalized) - max_items} 条证据已省略。")

    return "\n".join(lines)
