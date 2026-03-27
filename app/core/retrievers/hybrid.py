import logging
from collections.abc import Mapping
from typing import Any

from app.core.retrievers.base import BaseRetriever
from app.core.retrievers.dense import DenseRetriever
from app.core.retrievers.knowledge_base import resolve_documents
from app.core.retrievers.legacy import LegacyRetriever
from app.core.retrievers.sparse import SparseRetriever
from app.core.schemas import Evidence, TraceContext
from app.core.tracing import trace_async_operation, truncate_for_log

logger = logging.getLogger(__name__)


class HybridRetriever(BaseRetriever):
    """Hybrid retriever that fuses dense and sparse recall into a single ranking."""

    route_name = "hybrid"

    def __init__(
        self,
        dense_retriever: BaseRetriever | None = None,
        sparse_retriever: BaseRetriever | None = None,
        fallback_retriever: BaseRetriever | None = None,
        top_k: int = 8,
        dense_weight: float = 0.45,
        sparse_weight: float = 0.55,
        rrf_k: int = 60,
    ) -> None:
        self.dense_retriever = dense_retriever or DenseRetriever(top_k=top_k)
        self.sparse_retriever = sparse_retriever or SparseRetriever(top_k=top_k)
        self.fallback_retriever = fallback_retriever or LegacyRetriever()
        self.top_k = top_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.rrf_k = rrf_k

    async def retrieve(
        self,
        query: str,
        context: Mapping[str, Any] | None = None,
        trace_context: TraceContext | None = None,
    ) -> list[Evidence]:
        payload = dict(context or {})
        documents = resolve_documents(payload)
        top_k = int(payload.get("top_k") or self.top_k)
        debug = bool(payload.get("debug"))

        async def _retrieve() -> list[Evidence]:
            if not documents:
                return await self.fallback_retriever.retrieve(query, payload, trace_context=trace_context)

            routed_context = dict(payload)
            routed_context["documents"] = documents
            routed_context["top_k"] = top_k

            dense_results = await self.dense_retriever.retrieve(
                query,
                routed_context,
                trace_context=trace_context,
            )
            sparse_results = await self.sparse_retriever.retrieve(
                query,
                routed_context,
                trace_context=trace_context,
            )

            fused = fuse_ranked_results(
                dense_results=dense_results,
                sparse_results=sparse_results,
                top_k=top_k,
                dense_weight=self.dense_weight,
                sparse_weight=self.sparse_weight,
                rrf_k=self.rrf_k,
                debug=debug,
            )
            if not fused:
                return await self.fallback_retriever.retrieve(query, payload, trace_context=trace_context)

            if debug:
                logger.debug(
                    "[hybrid] dense=%s sparse=%s fused=%s",
                    [(item.metadata.get("doc_id"), round(item.score, 4)) for item in dense_results[:3]],
                    [(item.metadata.get("doc_id"), round(item.score, 4)) for item in sparse_results[:3]],
                    [(item.metadata.get("doc_id"), round(item.score, 4)) for item in fused[:3]],
                )
            return fused

        return await trace_async_operation(
            component_name="retriever.hybrid",
            trace_context=trace_context,
            input_summary=(
                f"query={truncate_for_log(query)} "
                f"doc_count={len(documents)} top_k={top_k}"
            ),
            operation=_retrieve(),
        )


def fuse_ranked_results(
    dense_results: list[Evidence],
    sparse_results: list[Evidence],
    top_k: int,
    dense_weight: float,
    sparse_weight: float,
    rrf_k: int,
    debug: bool,
) -> list[Evidence]:
    max_dense = max((item.score for item in dense_results), default=1.0)
    max_sparse = max((item.score for item in sparse_results), default=1.0)
    candidates: dict[str, dict[str, Any]] = {}

    def add_route(results: list[Evidence], route_name: str, weight: float, route_max: float) -> None:
        for rank, evidence in enumerate(results, start=1):
            doc_id = str(evidence.metadata.get("doc_id") or f"{evidence.source}:{evidence.content[:40]}")
            candidate = candidates.setdefault(
                doc_id,
                {
                    "content": evidence.content,
                    "source": evidence.source,
                    "timestamp": evidence.timestamp,
                    "metadata": dict(evidence.metadata),
                    "fusion_score": 0.0,
                    "route_scores": {},
                    "best_rank": rank,
                },
            )
            normalized_score = evidence.score / route_max if route_max > 0 else 0.0
            candidate["fusion_score"] += weight * normalized_score
            candidate["fusion_score"] += weight * (1.0 / (rrf_k + rank))
            candidate["route_scores"][route_name] = evidence.score
            candidate["best_rank"] = min(candidate["best_rank"], rank)

    add_route(dense_results, "dense", dense_weight, max_dense)
    add_route(sparse_results, "sparse", sparse_weight, max_sparse)

    fused: list[Evidence] = []
    for doc_id, candidate in sorted(
        candidates.items(),
        key=lambda item: (item[1]["fusion_score"], -item[1]["best_rank"]),
        reverse=True,
    )[:top_k]:
        metadata = dict(candidate["metadata"])
        metadata["doc_id"] = doc_id
        metadata["dense_score"] = candidate["route_scores"].get("dense", 0.0)
        metadata["sparse_score"] = candidate["route_scores"].get("sparse", 0.0)
        metadata["matched_routes"] = sorted(candidate["route_scores"].keys())
        if debug:
            metadata["fusion_debug"] = {
                "fusion_score": candidate["fusion_score"],
                "best_rank": candidate["best_rank"],
            }

        fused.append(
            Evidence(
                content=candidate["content"],
                source=candidate["source"],
                score=candidate["fusion_score"],
                route="hybrid",
                timestamp=candidate["timestamp"],
                metadata=metadata,
            )
        )
    return fused
