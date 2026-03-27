from pathlib import Path

import pytest

from app.services.knowledge.query_rewrite import QueryRewriteService
from app.services.knowledge.retrieval_service import KnowledgeRetrievalService
from app.services.knowledge_pipeline import KnowledgeIngestionService


def test_query_rewrite_service_builds_multi_query_plan():
    service = QueryRewriteService(max_variants=8)

    plan = service.build_query_plan(
        "分析 revenue 增长，只看 2024 年数据",
        context={
            "root_query": "比较公司 revenue 增长和现金流质量",
            "task_description": "分析 revenue 增长",
            "task_queries": ["revenue growth", "2024 revenue"],
        },
    )

    strategies = {variant.strategy for variant in plan.variants}
    variant_texts = [variant.text for variant in plan.variants]

    assert "original" in strategies
    assert "synonym_expansion" in strategies
    assert "constraint_focus" in strategies
    assert "hyde" in strategies
    assert any("营收" in text or "收入" in text for text in variant_texts)


@pytest.mark.asyncio
async def test_multi_query_retrieval_can_use_synonym_expansion(tmp_path: Path):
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
        filename="growth.md",
        content="""
# 增长驱动

## 营收表现
营收增长主要来自大客户扩张与新品贡献。
""".strip().encode("utf-8"),
    )

    retrieval_service = KnowledgeRetrievalService(
        kb_path=tmp_path / "knowledge_base.jsonl",
        vector_db_path=tmp_path / "knowledge_vectors.sqlite3",
        vector_top_k=8,
        final_top_k=3,
        enable_sparse=True,
        enable_rerank=True,
        enable_vector=True,
        enable_query_rewrite=True,
    )

    results = await retrieval_service.retrieve_knowledge_context(
        "revenue growth drivers",
        top_k=3,
        context={"task_description": "revenue growth drivers"},
    )

    assert results
    assert "营收增长" in results[0].text
    assert "synonym_expansion" in results[0].metadata.get("matched_strategies", [])


@pytest.mark.asyncio
async def test_task_level_queries_expand_generic_worker_retrieval(tmp_path: Path):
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
        filename="fundamental.md",
        content="""
# 基本面

## 营收增长
营收增速在新产品带动下持续抬升。

## 现金流质量
经营现金流转正，回款周期缩短。
""".strip().encode("utf-8"),
    )

    retrieval_service = KnowledgeRetrievalService(
        kb_path=tmp_path / "knowledge_base.jsonl",
        vector_db_path=tmp_path / "knowledge_vectors.sqlite3",
        vector_top_k=8,
        final_top_k=4,
        enable_sparse=True,
        enable_rerank=True,
        enable_vector=True,
        enable_query_rewrite=True,
    )

    results = await retrieval_service.retrieve_knowledge_context(
        "评估公司基本面",
        top_k=4,
        context={
            "root_query": "评估公司基本面",
            "task_description": "评估公司基本面",
            "task_queries": ["营收增长", "现金流质量"],
        },
    )

    texts = "\n".join(item.text for item in results)

    assert "营收增速" in texts
    assert "经营现金流" in texts
