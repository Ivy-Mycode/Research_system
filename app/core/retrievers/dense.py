import logging
import math
from collections import Counter
from collections.abc import Mapping
from typing import Any

from app.core.retrievers.base import BaseRetriever
from app.core.retrievers.knowledge_base import resolve_documents
from app.core.retrievers.utils import (
    RetrievalDocument,
    char_ngrams,
    document_search_text,
    tokenize,
)
from app.core.schemas import Evidence, TraceContext
from app.core.tracing import trace_async_operation, truncate_for_log

logger = logging.getLogger(__name__)

DEFAULT_SEMANTIC_ALIASES: dict[str, list[str]] = {
    "盈利能力": ["利润率", "毛利率", "净利率"],
    "营收": ["收入", "revenue"],
    "现金流": ["经营现金净额", "cash flow"],
    "估值": ["市盈率", "市净率", "pe", "pb"],
    "竞争格局": ["竞争态势", "市场份额"],
}


class DenseRetriever(BaseRetriever):
    """Lightweight dense retriever using hashed lexical-semantic features.

    This implementation avoids heavyweight embedding dependencies for now while
    still giving us a stable dense-retrieval contract and fuzzy matching
    behaviour. It is intentionally easy to swap with a real embedding backend.
    """

    route_name = "dense"

    def __init__(
        self,
        top_k: int = 6,
        semantic_aliases: Mapping[str, list[str]] | None = None,
    ) -> None:
        self.top_k = top_k
        self.semantic_aliases = dict(semantic_aliases or DEFAULT_SEMANTIC_ALIASES)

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
            if not query.strip() or not documents:
                return []

            query_vector = self._vectorize(query)
            scored: list[tuple[float, RetrievalDocument]] = []
            for document in documents:
                score = cosine_similarity(query_vector, self._document_vector(document))
                if score > 0:
                    scored.append((score, document))

            scored.sort(key=lambda item: item[0], reverse=True)
            evidences = [
                self._to_evidence(score=score, document=document, rank=index + 1, debug=debug)
                for index, (score, document) in enumerate(scored[:top_k])
            ]

            if debug and evidences:
                logger.debug(
                    "[dense] top_docs=%s",
                    [(item.metadata.get("doc_id"), round(item.score, 4)) for item in evidences],
                )
            return evidences

        return await trace_async_operation(
            component_name="retriever.dense",
            trace_context=trace_context,
            input_summary=(
                f"query={truncate_for_log(query)} "
                f"doc_count={len(documents)} top_k={top_k}"
            ),
            operation=_retrieve(),
        )

    def _vectorize(self, text: str) -> Counter[str]:
        return Counter(build_dense_features(text, self.semantic_aliases))

    def _document_vector(self, document: RetrievalDocument) -> Counter[str]:
        precomputed = document.metadata.get("dense_terms")
        if isinstance(precomputed, list) and precomputed:
            return Counter(str(item) for item in precomputed)
        return self._vectorize(document_search_text(document))

    def _to_evidence(
        self,
        score: float,
        document: RetrievalDocument,
        rank: int,
        debug: bool,
    ) -> Evidence:
        metadata = dict(document.metadata)
        metadata.update(
            {
                "doc_id": document.doc_id,
                "rank": rank,
                "dense_score": score,
            }
        )
        if debug:
            metadata["debug_route"] = self.route_name
        return Evidence(
            content=document.content,
            source=document.source,
            score=score,
            route=self.route_name,
            timestamp=document.timestamp,
            metadata=metadata,
        )


def cosine_similarity(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0

    dot = sum(value * right.get(key, 0) for key, value in left.items())
    if dot == 0:
        return 0.0

    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def build_dense_features(
    text: str,
    semantic_aliases: Mapping[str, list[str]] | None = None,
) -> list[str]:
    alias_map = dict(semantic_aliases or DEFAULT_SEMANTIC_ALIASES)
    features = tokenize(text)
    features.extend(char_ngrams(text))
    normalized = text.lower()
    for canonical, aliases in alias_map.items():
        if canonical.lower() in normalized:
            features.extend(alias.lower() for alias in aliases)
        if any(alias.lower() in normalized for alias in aliases):
            features.append(canonical.lower())
    return features
