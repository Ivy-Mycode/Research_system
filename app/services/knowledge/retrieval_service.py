from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from collections.abc import Mapping

from app.core.retrievers.knowledge_base import DEFAULT_KB_PATH, LocalKnowledgeBase
from app.core.retrievers.sparse import SparseRetriever
from app.core.retrievers.utils import RetrievalDocument
from app.core.schemas import Evidence, TraceContext
from app.services.knowledge.embedding_service import EmbeddingService
from app.services.knowledge.query_rewrite import QueryPlan, QueryRewriteService, QueryVariant
from app.services.knowledge.reranker import KnowledgeReranker
from app.services.knowledge.vector_store import BaseVectorStore, SQLiteVectorStore

DEFAULT_VECTOR_DB_PATH = DEFAULT_KB_PATH.parent / "knowledge_vectors.sqlite3"


@dataclass(slots=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    text: str
    source: str
    title: str = ""
    section_path: str = ""
    score: float = 0.0
    vector_score: float = 0.0
    sparse_score: float = 0.0
    rerank_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_evidence(self) -> Evidence:
        metadata = dict(self.metadata)
        metadata.update(
            {
                "doc_id": self.chunk_id,
                "chunk_id": self.chunk_id,
                "source_doc_id": self.doc_id,
                "title": self.title,
                "section_path": self.section_path,
                "vector_score": self.vector_score,
                "sparse_score": self.sparse_score,
                "rerank_score": self.rerank_score or self.metadata.get("rerank_score", 0.0),
                "matched_queries": list(self.metadata.get("matched_queries") or []),
                "matched_strategies": list(self.metadata.get("matched_strategies") or []),
            }
        )
        return Evidence(
            content=self.text,
            source=self.source,
            score=self.score,
            route="knowledge_vector",
            metadata=metadata,
        )


class KnowledgeRetrievalService:
    def __init__(
        self,
        *,
        kb_path: str | Path | None = None,
        vector_db_path: str | Path | None = None,
        embedding_service: EmbeddingService | None = None,
        vector_store: BaseVectorStore | None = None,
        reranker: KnowledgeReranker | None = None,
        query_rewriter: QueryRewriteService | None = None,
        vector_top_k: int = 20,
        final_top_k: int = 8,
        enable_sparse: bool | None = None,
        enable_rerank: bool | None = None,
        enable_vector: bool | None = None,
        enable_query_rewrite: bool | None = None,
    ) -> None:
        self.kb_path = Path(kb_path or os.getenv("RETRIEVER_KB_PATH", DEFAULT_KB_PATH))
        self.vector_db_path = Path(vector_db_path or os.getenv("KNOWLEDGE_VECTOR_DB_PATH", DEFAULT_VECTOR_DB_PATH))
        self.embedding_service = embedding_service or EmbeddingService(
            dimension=int(os.getenv("KNOWLEDGE_EMBEDDING_DIM", "256"))
        )
        self.vector_store = vector_store or SQLiteVectorStore(self.vector_db_path)
        self.reranker = reranker or KnowledgeReranker()
        self.query_rewriter = query_rewriter or QueryRewriteService(
            max_variants=int(os.getenv("KNOWLEDGE_QUERY_VARIANT_LIMIT", "8")),
            enable_multi_query=_bool_env("KNOWLEDGE_ENABLE_MULTI_QUERY", True),
            enable_hyde=_bool_env("KNOWLEDGE_ENABLE_HYDE", True),
            enable_decomposition=_bool_env("KNOWLEDGE_ENABLE_DECOMPOSITION", True),
        )
        self.vector_top_k = vector_top_k
        self.final_top_k = final_top_k
        self.enable_sparse = _bool_env("KNOWLEDGE_ENABLE_SPARSE", True) if enable_sparse is None else enable_sparse
        self.enable_rerank = _bool_env("KNOWLEDGE_ENABLE_RERANK", True) if enable_rerank is None else enable_rerank
        self.enable_vector = _bool_env("KNOWLEDGE_ENABLE_VECTOR", True) if enable_vector is None else enable_vector
        self.enable_query_rewrite = (
            _bool_env("KNOWLEDGE_ENABLE_QUERY_REWRITE", True)
            if enable_query_rewrite is None
            else enable_query_rewrite
        )

    async def retrieve_knowledge_context(
        self,
        query: str,
        *,
        top_k: int = 8,
        context: Mapping[str, Any] | None = None,
        trace_context: TraceContext | None = None,
        kb_path: str | Path | None = None,
    ) -> list[RetrievedChunk]:
        del trace_context

        if not query.strip():
            return []

        effective_kb_path = Path(kb_path) if kb_path else self.kb_path
        query_plan = self._build_query_plan(query, context=context)
        vector_hits = (
            self._vector_recall(
                query_plan,
                top_k=max(top_k * 3, self.vector_top_k),
            )
            if self.enable_vector and self.vector_db_path.exists()
            else []
        )
        sparse_hits = (
            await self._sparse_recall(
                query_plan,
                kb_path=effective_kb_path,
                top_k=max(top_k * 3, self.vector_top_k),
            )
            if self.enable_sparse
            else []
        )
        merged = self._merge_hits(vector_hits, sparse_hits)
        if not merged:
            return []

        limit = max(1, top_k or self.final_top_k)
        if self.enable_rerank:
            reranked = self.reranker.rerank(
                query,
                merged,
                top_k=limit,
                supporting_queries=query_plan.supporting_queries(),
            )
        else:
            reranked = sorted(merged, key=lambda item: (item.vector_score, item.sparse_score, item.score), reverse=True)[:limit]

        final_results: list[RetrievedChunk] = []
        for item in reranked[:limit]:
            rerank_score = float(item.metadata.get("rerank_score", item.score))
            item.rerank_score = rerank_score
            item.score = rerank_score if self.enable_rerank else max(item.vector_score, item.sparse_score, item.score)
            final_results.append(item)
        return final_results

    def _build_query_plan(
        self,
        query: str,
        *,
        context: Mapping[str, Any] | None,
    ) -> QueryPlan:
        if not self.enable_query_rewrite:
            return QueryPlan(
                original_query=query.strip(),
                variants=[QueryVariant(text=query.strip(), strategy="original", weight=1.0)],
            )
        return self.query_rewriter.build_query_plan(query, context=context)

    def _vector_recall(self, query_plan: QueryPlan, *, top_k: int) -> list[RetrievedChunk]:
        hits: list[RetrievedChunk] = []
        for variant in query_plan.vector_variants():
            query_vector = (
                self.embedding_service.embed_text(variant.text)
                if variant.strategy == "hyde"
                else self.embedding_service.embed_query(variant.text)
            )
            results = self.vector_store.similarity_search(query_vector, top_k=top_k)
            for item in results:
                weighted_score = item.score * variant.weight
                metadata = dict(item.metadata)
                self._mark_query_variant(
                    metadata=metadata,
                    variant=variant,
                    route="vector",
                    score=weighted_score,
                )
                hits.append(
                    RetrievedChunk(
                        chunk_id=item.chunk_id,
                        doc_id=item.doc_id,
                        text=item.content,
                        source=item.source_name,
                        title=item.title,
                        section_path=item.section_path,
                        score=weighted_score,
                        vector_score=weighted_score,
                        metadata=metadata,
                    )
                )
        return hits

    async def _sparse_recall(
        self,
        query_plan: QueryPlan,
        *,
        kb_path: Path,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not kb_path.exists():
            return []
        documents = LocalKnowledgeBase(kb_path=str(kb_path)).load_raw_documents()
        if not documents:
            return []
        doc_lookup = {document.doc_id: document for document in documents}
        hits: list[RetrievedChunk] = []
        for variant in query_plan.sparse_variants():
            sparse_results = await SparseRetriever(top_k=top_k).retrieve(
                query=variant.text,
                context={"documents": documents, "top_k": top_k},
                trace_context=None,
            )
            for item in sparse_results:
                chunk_id = str(item.metadata.get("doc_id", ""))
                document = doc_lookup.get(chunk_id)
                title = str(item.metadata.get("title") or (document.metadata.get("title") if document else ""))
                section_path = str(
                    item.metadata.get("section_path") or (document.metadata.get("section_path") if document else "")
                )
                source_doc_id = str(
                    item.metadata.get("source_doc_id")
                    or (document.metadata.get("doc_id") if document else "")
                    or chunk_id
                )
                weighted_score = item.score * variant.weight
                metadata = dict(item.metadata)
                self._mark_query_variant(
                    metadata=metadata,
                    variant=variant,
                    route="sparse",
                    score=weighted_score,
                )
                hits.append(
                    RetrievedChunk(
                        chunk_id=chunk_id,
                        doc_id=source_doc_id,
                        text=item.content,
                        source=str(item.metadata.get("source_name") or item.source),
                        title=title,
                        section_path=section_path,
                        score=weighted_score,
                        sparse_score=weighted_score,
                        metadata=metadata,
                    )
                )
        return hits

    def _merge_hits(
        self,
        vector_hits: list[RetrievedChunk],
        sparse_hits: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        merged: dict[str, RetrievedChunk] = {}

        def add(item: RetrievedChunk, *, source: str) -> None:
            current = merged.get(item.chunk_id)
            if current is None:
                merged[item.chunk_id] = item
                return
            current.vector_score = max(current.vector_score, item.vector_score)
            current.sparse_score = max(current.sparse_score, item.sparse_score)
            current.score = max(current.score, item.score)
            if not current.title:
                current.title = item.title
            if not current.section_path:
                current.section_path = item.section_path
            self._merge_metadata(current.metadata, item.metadata)

        for item in vector_hits:
            add(item, source="vector")
        for item in sparse_hits:
            add(item, source="sparse")

        results = list(merged.values())
        results.sort(key=lambda item: (item.vector_score, item.sparse_score, item.score), reverse=True)
        return results

    def _mark_query_variant(
        self,
        *,
        metadata: dict[str, Any],
        variant: QueryVariant,
        route: str,
        score: float,
    ) -> None:
        metadata.setdefault("matched_routes", []).append(route)
        metadata.setdefault("matched_queries", []).append(variant.text)
        metadata.setdefault("matched_strategies", []).append(variant.strategy)
        metadata["last_query_variant"] = variant.text
        metadata["last_query_strategy"] = variant.strategy
        metadata[f"{route}_query_score"] = max(float(metadata.get(f"{route}_query_score", 0.0)), score)

    def _merge_metadata(self, target: dict[str, Any], incoming: dict[str, Any]) -> None:
        for key in ("matched_routes", "matched_queries", "matched_strategies"):
            left = [str(item) for item in target.get(key) or []]
            right = [str(item) for item in incoming.get(key) or []]
            merged: list[str] = []
            seen: set[str] = set()
            for item in left + right:
                if item in seen:
                    continue
                seen.add(item)
                merged.append(item)
            if merged:
                target[key] = merged
        for key, value in incoming.items():
            if key in {"matched_routes", "matched_queries", "matched_strategies"}:
                continue
            target.setdefault(key, value)


def retrieval_document_to_chunk(document: RetrievalDocument) -> RetrievedChunk:
    metadata = dict(document.metadata)
    chunk_id = str(metadata.get("chunk_id") or document.doc_id)
    source_doc_id = str(metadata.get("doc_id") or document.doc_id)
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=source_doc_id,
        text=document.content,
        source=document.source,
        title=str(metadata.get("title", "")),
        section_path=str(metadata.get("section_path", "")),
        metadata=metadata,
    )


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}
