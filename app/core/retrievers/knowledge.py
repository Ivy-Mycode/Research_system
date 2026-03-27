import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from app.core.retrievers.base import BaseRetriever
from app.core.retrievers.hybrid import HybridRetriever
from app.core.retrievers.knowledge_base import DEFAULT_KB_PATH
from app.core.retrievers.legacy import LegacyRetriever
from app.core.retrievers.utils import build_documents
from app.core.schemas import Evidence, TraceContext
from app.core.tracing import trace_async_operation, truncate_for_log
from app.services.knowledge import KnowledgeRetrievalService


class KnowledgeRetriever(BaseRetriever):
    """Unified retriever that adds vector KB recall while preserving old flows."""

    route_name = "knowledge_unified"

    def __init__(
        self,
        *,
        knowledge_service: KnowledgeRetrievalService | None = None,
        inline_retriever: BaseRetriever | None = None,
        fallback_retriever: BaseRetriever | None = None,
        top_k: int = 8,
    ) -> None:
        self.knowledge_service = knowledge_service or KnowledgeRetrievalService(final_top_k=top_k)
        self.inline_retriever = inline_retriever or HybridRetriever(top_k=top_k)
        self.fallback_retriever = fallback_retriever or LegacyRetriever()
        self.top_k = top_k

    async def retrieve(
        self,
        query: str,
        context: Mapping[str, Any] | None = None,
        trace_context: TraceContext | None = None,
    ) -> list[Evidence]:
        payload = dict(context or {})
        top_k = int(payload.get("top_k") or self.top_k)

        async def _retrieve() -> list[Evidence]:
            results: list[Evidence] = []
            use_local_kb = self._should_use_local_kb(payload)
            if use_local_kb:
                knowledge_chunks = await self.knowledge_service.retrieve_knowledge_context(
                    query=query,
                    top_k=top_k,
                    context=payload,
                    trace_context=trace_context,
                    kb_path=payload.get("kb_path"),
                )
                results.extend(chunk.to_evidence() for chunk in knowledge_chunks)

            inline_documents = build_documents(payload)
            if inline_documents:
                inline_results = await self.inline_retriever.retrieve(
                    query=query,
                    context={"documents": inline_documents, "top_k": top_k, "debug": payload.get("debug")},
                    trace_context=trace_context,
                )
                results.extend(inline_results)

            deduped = _dedupe_results(results)
            if deduped:
                return deduped[:top_k]

            return await self.fallback_retriever.retrieve(query, payload, trace_context=trace_context)

        return await trace_async_operation(
            component_name="retriever.knowledge_unified",
            trace_context=trace_context,
            input_summary=(
                f"query={truncate_for_log(query)} top_k={top_k} "
                f"use_local_kb={self._should_use_local_kb(payload)}"
            ),
            operation=_retrieve(),
        )

    def _should_use_local_kb(self, payload: dict[str, Any]) -> bool:
        explicit_flag = payload.get("use_local_kb")
        if explicit_flag is not None:
            return bool(explicit_flag)

        kb_path = payload.get("kb_path")
        if kb_path:
            return Path(str(kb_path)).exists()

        env_flag = os.getenv("RETRIEVER_ENABLE_LOCAL_KB")
        if env_flag is not None:
            return env_flag.strip().lower() not in {"0", "false", "no", "off"}

        return DEFAULT_KB_PATH.exists()


def _dedupe_results(results: list[Evidence]) -> list[Evidence]:
    deduped: dict[str, Evidence] = {}
    for item in sorted(results, key=lambda row: row.score, reverse=True):
        doc_id = str(item.metadata.get("doc_id") or item.metadata.get("chunk_id") or f"{item.source}:{item.content[:80]}")
        deduped.setdefault(doc_id, item)
    return list(deduped.values())
