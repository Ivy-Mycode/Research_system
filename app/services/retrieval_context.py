from collections.abc import Mapping
from typing import Any

from app.core.retrievers import BaseRetriever
from app.core.schemas import Evidence, TraceContext


async def retrieve_evidence_for_prompt(
    retriever: BaseRetriever | None,
    query: str,
    context: Mapping[str, Any] | None = None,
    trace_context: TraceContext | None = None,
    top_k: int = 4,
) -> list[Evidence]:
    if retriever is None or not query.strip():
        return []

    payload = dict(context or {})
    payload.setdefault("top_k", top_k)
    payload.setdefault("merge_local_kb", True)
    return await retriever.retrieve(
        query=query,
        context=payload,
        trace_context=trace_context,
    )


def build_retrieval_context_block(
    evidences: list[Evidence],
    title: str = "检索知识库证据",
) -> str:
    if not evidences:
        return ""

    lines = [f"\n\n【{title}】"]
    for index, evidence in enumerate(evidences, start=1):
        excerpt = evidence.content.replace("\n", " ").strip()
        excerpt = excerpt[:220] + ("…" if len(excerpt) > 220 else "")
        section_path = str(evidence.metadata.get("section_path", "")).strip()
        source_title = str(evidence.metadata.get("title", "")).strip()
        page_number = evidence.metadata.get("page")
        score_bits = [f"score={evidence.score:.4f}"]
        rerank_score = evidence.metadata.get("rerank_score")
        if isinstance(rerank_score, (int, float)):
            score_bits.append(f"rerank={float(rerank_score):.4f}")
        lines.append(
            f"{index}. [Source] {evidence.source} | [Route] {evidence.route} | {' | '.join(score_bits)}"
        )
        matched_strategies = evidence.metadata.get("matched_strategies") or []
        if matched_strategies:
            lines.append(f"   [Matched By] {', '.join(str(item) for item in matched_strategies[:4])}")
        if source_title:
            lines.append(f"   [Title] {source_title}")
        if section_path:
            lines.append(f"   [Section] {section_path}")
        if isinstance(page_number, int):
            lines.append(f"   [Page] {page_number}")
        lines.append(f"   [Content] {excerpt}")
    return "\n".join(lines) + "\n"
