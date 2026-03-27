import logging
import time
from collections.abc import Awaitable, Mapping, Sequence
from typing import Any, TypeVar

from app.core.schemas import TraceContext

logger = logging.getLogger(__name__)

T = TypeVar("T")


def truncate_for_log(value: Any, limit: int = 180) -> str:
    """Convert arbitrary input into a compact, log-friendly summary."""

    if value is None:
        return ""
    text = str(value).replace("\n", " ").strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "…"


def infer_output_count(value: Any) -> int:
    """Best-effort output cardinality used by trace logs."""

    if value is None:
        return 0
    if isinstance(value, (str, bytes)):
        return 1 if value else 0
    if isinstance(value, Mapping):
        return len(value)
    if isinstance(value, Sequence):
        return len(value)
    return 1


async def trace_async_operation(
    component_name: str,
    trace_context: TraceContext | None,
    input_summary: str,
    operation: Awaitable[T],
) -> T:
    """Run an async operation and emit a stable tracing log line.

    The helper stays intentionally lightweight so we can later swap the logging
    backend with LangSmith / OpenTelemetry without rewriting call sites.
    """

    started_at = time.perf_counter()
    trace_id = trace_context.trace_id if trace_context else "-"
    session_id = trace_context.session_id if trace_context else "-"
    query_id = trace_context.query_id if trace_context else "-"

    try:
        result = await operation
        elapsed_ms = (time.perf_counter() - started_at) * 1000
        logger.info(
            "[trace] component=%s trace_id=%s session_id=%s query_id=%s duration_ms=%.2f input=%s output_count=%s",
            component_name,
            trace_id,
            session_id,
            query_id,
            elapsed_ms,
            truncate_for_log(input_summary),
            infer_output_count(result),
        )
        return result
    except Exception:
        elapsed_ms = (time.perf_counter() - started_at) * 1000
        logger.exception(
            "[trace] component=%s trace_id=%s session_id=%s query_id=%s duration_ms=%.2f input=%s output_count=error",
            component_name,
            trace_id,
            session_id,
            query_id,
            elapsed_ms,
            truncate_for_log(input_summary),
        )
        raise

