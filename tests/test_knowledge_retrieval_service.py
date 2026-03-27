from pathlib import Path

import pytest

from app.services.knowledge import EmbeddingService, KnowledgeReranker
from app.services.knowledge.retrieval_service import KnowledgeRetrievalService, RetrievedChunk
from app.services.knowledge.vector_store import SQLiteVectorStore, VectorRecord
from app.services.knowledge_pipeline import KnowledgeIngestionService
from app.services.retrieval_context import build_retrieval_context_block


def test_sqlite_vector_store_can_recall_relevant_chunk(tmp_path: Path):
    store = SQLiteVectorStore(tmp_path / "knowledge_vectors.sqlite3")
    embedding_service = EmbeddingService(dimension=128)

    records = [
        VectorRecord(
            chunk_id="chunk-profit",
            doc_id="doc-1",
            content="毛利率持续提升，说明盈利能力改善。",
            embedding=embedding_service.embed_text("毛利率持续提升，说明盈利能力改善。"),
            source_name="report_a.md",
            title="盈利能力",
            section_path="财务 > 盈利能力",
        ),
        VectorRecord(
            chunk_id="chunk-cashflow",
            doc_id="doc-2",
            content="经营现金净额回升，现金流质量明显改善。",
            embedding=embedding_service.embed_text("经营现金净额回升，现金流质量明显改善。"),
            source_name="report_b.md",
            title="现金流",
            section_path="财务 > 现金流",
        ),
    ]
    store.upsert(records)

    results = store.similarity_search(
        embedding_service.embed_query("现金流改善"),
        top_k=2,
    )

    assert results
    assert results[0].chunk_id == "chunk-cashflow"


def test_reranker_can_promote_more_lexically_relevant_candidate():
    reranker = KnowledgeReranker()
    candidates = [
        RetrievedChunk(
            chunk_id="a",
            doc_id="doc-a",
            text="这里主要讨论组织文化与门店装修。",
            source="a.md",
            title="运营概览",
            section_path="运营",
            vector_score=0.92,
            metadata={},
        ),
        RetrievedChunk(
            chunk_id="b",
            doc_id="doc-b",
            text="Structured memory stores durable user facts for later retrieval.",
            source="b.md",
            title="Structured Memory",
            section_path="Memory > Structured Memory",
            vector_score=0.75,
            metadata={},
        ),
    ]

    reranked = reranker.rerank("structured memory", candidates, top_k=2)

    assert reranked[0].chunk_id == "b"
    assert reranked[0].metadata["rerank_score"] > reranked[1].metadata["rerank_score"]


@pytest.mark.asyncio
async def test_knowledge_retrieval_service_end_to_end(tmp_path: Path):
    service = KnowledgeIngestionService(
        kb_path=tmp_path / "knowledge_base.jsonl",
        index_path=tmp_path / "retrieval_index.json",
        manifest_path=tmp_path / "knowledge_manifest.json",
        uploads_dir=tmp_path / "uploads",
        vector_db_path=tmp_path / "knowledge_vectors.sqlite3",
        chunk_size=40,
        chunk_overlap=8,
        max_chunk_size=60,
    )

    await service.ingest_bytes(
        filename="memory_design.md",
        content="""
# Memory Design

## Structured Memory
结构化记忆用于存储用户邮箱、股票代码、时间范围等稳定事实。

## Retrieval
查询时先做向量召回，再做 rerank，把最相关的 chunk 交给下游模型。
""".strip().encode("utf-8"),
    )

    retrieval_service = KnowledgeRetrievalService(
        kb_path=tmp_path / "knowledge_base.jsonl",
        vector_db_path=tmp_path / "knowledge_vectors.sqlite3",
        vector_top_k=10,
        final_top_k=4,
        enable_sparse=True,
        enable_rerank=True,
        enable_vector=True,
    )

    results = await retrieval_service.retrieve_knowledge_context("如何做 rerank", top_k=4)

    assert results
    assert any("rerank" in result.text.lower() for result in results)
    assert results[0].section_path
    assert Path(tmp_path / "knowledge_vectors.sqlite3").exists()


def test_build_retrieval_context_block_includes_pdf_page():
    block = build_retrieval_context_block(
        [
            RetrievedChunk(
                chunk_id="pdf-1",
                doc_id="doc-1",
                text="PDF 页内的检索内容。",
                source="report.pdf",
                title="Page 3",
                section_path="Page 3",
                score=0.9,
                vector_score=0.9,
                metadata={"page": 3},
            ).to_evidence()
        ]
    )

    assert "[Source] report.pdf" in block
    assert "[Page] 3" in block
