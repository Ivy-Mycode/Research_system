import logging
import math
from collections import Counter
from collections.abc import Mapping
from typing import Any

from app.core.retrievers.base import BaseRetriever
from app.core.retrievers.knowledge_base import resolve_documents
from app.core.retrievers.utils import RetrievalDocument, document_search_text, tokenize
from app.core.schemas import Evidence, TraceContext
from app.core.tracing import trace_async_operation, truncate_for_log

logger = logging.getLogger(__name__)


class SparseRetriever(BaseRetriever):
    """BM25-style sparse retriever for exact-term and terminology matching."""

    route_name = "sparse"

    def __init__(
        self,
        top_k: int = 6,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.top_k = top_k
        self.k1 = k1
        self.b = b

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

            query_terms = tokenize(query)
            if not query_terms:
                return []

            tokenized_docs = [self._document_terms(document) for document in documents]
            avg_doc_len = sum(len(tokens) for tokens in tokenized_docs) / max(len(tokenized_docs), 1)
            document_freq = Counter()
            for tokens in tokenized_docs:
                document_freq.update(set(tokens))

            scored: list[tuple[float, RetrievalDocument]] = []
            for document, tokens in zip(documents, tokenized_docs):
                score = self._bm25_score(query_terms, tokens, avg_doc_len, len(documents), document_freq)
                if normalize_phrase_bonus(query, document.content) > 0:
                    score += 0.2
                if score > 0:
                    scored.append((score, document))

            scored.sort(key=lambda item: item[0], reverse=True)
            evidences = [
                self._to_evidence(score=score, document=document, rank=index + 1, debug=debug)
                for index, (score, document) in enumerate(scored[:top_k])
            ]

            if debug and evidences:
                logger.debug(
                    "[sparse] top_docs=%s",
                    [(item.metadata.get("doc_id"), round(item.score, 4)) for item in evidences],
                )
            return evidences

        return await trace_async_operation(
            component_name="retriever.sparse",
            trace_context=trace_context,
            input_summary=(
                f"query={truncate_for_log(query)} "
                f"doc_count={len(documents)} top_k={top_k}"
            ),
            operation=_retrieve(),
        )

    def _bm25_score(
        self,
        query_terms: list[str],
        doc_terms: list[str],
        avg_doc_len: float,
        corpus_size: int,
        document_freq: Counter[str],
    ) -> float:
        if not doc_terms:
            return 0.0

        tf = Counter(doc_terms)
        doc_len = len(doc_terms)
        score = 0.0
        for term in query_terms:
            if term not in tf:
                continue
            idf = math.log(1 + (corpus_size - document_freq[term] + 0.5) / (document_freq[term] + 0.5))
            numerator = tf[term] * (self.k1 + 1)
            denominator = tf[term] + self.k1 * (1 - self.b + self.b * (doc_len / max(avg_doc_len, 1e-9)))
            score += idf * numerator / denominator
        return score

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
                "sparse_score": score,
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

    def _document_terms(self, document: RetrievalDocument) -> list[str]:
        precomputed = document.metadata.get("sparse_terms")
        if isinstance(precomputed, list) and precomputed:
            return [str(item) for item in precomputed]
        return build_sparse_terms(document_search_text(document))


def normalize_phrase_bonus(query: str, content: str) -> float:
    normalized_query = query.replace(" ", "").lower()
    normalized_content = content.replace(" ", "").lower()
    if not normalized_query or not normalized_content:
        return 0.0
    return 0.2 if normalized_query in normalized_content else 0.0


def build_sparse_terms(text: str) -> list[str]:
    return tokenize(text)
