from collections.abc import Mapping
from typing import Any

from app.core.retrievers.base import BaseRetriever
from app.core.schemas import Evidence, TraceContext
from app.core.tracing import trace_async_operation, truncate_for_log


class LegacyRetriever(BaseRetriever):
    """Compatibility retriever that converts existing tool-call history to evidence.

    This keeps the current report flow working while introducing a stable
    retriever interface for future dense / sparse / graph implementations.
    """

    route_name = "legacy_tool_history"

    async def retrieve(
        self,
        query: str,
        context: Mapping[str, Any] | None = None,
        trace_context: TraceContext | None = None,
    ) -> list[Evidence]:
        payload = dict(context or {})

        async def _collect() -> list[Evidence]:
            tool_calls = payload.get("tool_calls") or payload.get("tool_history") or []
            evidences: list[Evidence] = []

            for index, item in enumerate(tool_calls):
                tool_call = item if isinstance(item, dict) else dict(item)
                content = str(tool_call.get("output", "")).strip()
                if not content:
                    continue

                score = tool_call.get("score")
                if not isinstance(score, (int, float)):
                    score = max(0.1, 1.0 - index * 0.05)

                evidences.append(
                    Evidence(
                        content=content,
                        source=str(tool_call.get("tool_name", "")).strip() or "unknown_tool",
                        score=float(score),
                        route=self.route_name,
                        timestamp=tool_call.get("timestamp"),
                        metadata={
                            "task_id": tool_call.get("task_id", ""),
                            "arguments": tool_call.get("arguments", "{}"),
                            "query": query,
                            "rank": index + 1,
                        },
                    )
                )
            return evidences

        input_summary = (
            f"query={truncate_for_log(query)} "
            f"tool_call_count={len(payload.get('tool_calls') or payload.get('tool_history') or [])}"
        )
        return await trace_async_operation(
            component_name="retriever.legacy",
            trace_context=trace_context,
            input_summary=input_summary,
            operation=_collect(),
        )

