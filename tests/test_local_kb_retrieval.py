from pathlib import Path

import pytest

from app.core.retrievers.indexer import build_index
from app.core.retrievers import HybridRetriever
from app.core.schemas import TraceContext


@pytest.mark.asyncio
async def test_hybrid_retriever_can_load_from_local_kb_file(tmp_path: Path):
    kb_path = tmp_path / "knowledge.jsonl"
    kb_path.write_text(
        "\n".join(
            [
                '{"doc_id":"d1","content":"毛利率提升说明盈利能力改善。","source":"kb"}',
                '{"doc_id":"d2","content":"经营现金净额改善说明现金流质量提升。","source":"kb"}',
            ]
        ),
        encoding="utf-8",
    )

    results = await HybridRetriever(top_k=3).retrieve(
        query="盈利能力改善",
        context={"kb_path": str(kb_path), "top_k": 3},
        trace_context=TraceContext.new(session_id="kb-test"),
    )

    assert results
    assert any(item.metadata.get("doc_id") == "d1" for item in results)


@pytest.mark.asyncio
async def test_hybrid_retriever_can_use_built_local_index(tmp_path: Path):
    kb_path = tmp_path / "knowledge.jsonl"
    kb_path.write_text(
        "\n".join(
            [
                '{"doc_id":"d1","content":"毛利率提升说明盈利能力改善。","source":"kb"}',
                '{"doc_id":"d2","content":"经营现金净额改善说明现金流质量提升。","source":"kb"}',
            ]
        ),
        encoding="utf-8",
    )
    index_path = tmp_path / "retrieval_index.json"
    build_index(kb_path=str(kb_path), output_path=str(index_path))

    results = await HybridRetriever(top_k=3).retrieve(
        query="现金流改善",
        context={"index_path": str(index_path), "top_k": 3},
        trace_context=TraceContext.new(session_id="kb-index-test"),
    )

    assert results
    assert any(item.metadata.get("doc_id") == "d2" for item in results)
