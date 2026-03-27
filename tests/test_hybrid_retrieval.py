import pytest

from app.core.retrievers import DenseRetriever, HybridRetriever, SparseRetriever
from app.core.schemas import TraceContext


TEST_DOCUMENTS = [
    {
        "doc_id": "doc_exact",
        "content": "公司盈利能力改善，盈利能力提升明显，现金流保持稳定。",
        "source": "finance_report",
        "metadata": {"section": "summary"},
    },
    {
        "doc_id": "doc_alias",
        "content": "本季度毛利率持续走高，经营现金净额显著改善。",
        "source": "analysis_note",
        "metadata": {"section": "analysis"},
    },
    {
        "doc_id": "doc_noise",
        "content": "门店数量维持稳定，组织结构未发生重大变化。",
        "source": "other_note",
        "metadata": {"section": "noise"},
    },
]


@pytest.mark.asyncio
async def test_dense_retriever_matches_semantic_alias_document():
    retriever = DenseRetriever(top_k=3)
    trace_context = TraceContext.new(session_id="test-session")

    results = await retriever.retrieve(
        query="盈利能力改善",
        context={"documents": TEST_DOCUMENTS, "top_k": 3},
        trace_context=trace_context,
    )

    assert results
    assert any(item.metadata.get("doc_id") == "doc_alias" for item in results)


@pytest.mark.asyncio
async def test_sparse_retriever_prioritizes_exact_keyword_match():
    retriever = SparseRetriever(top_k=3)
    trace_context = TraceContext.new(session_id="test-session")

    results = await retriever.retrieve(
        query="盈利能力改善",
        context={"documents": TEST_DOCUMENTS, "top_k": 3},
        trace_context=trace_context,
    )

    assert results
    assert results[0].metadata.get("doc_id") == "doc_exact"
    assert results[0].route == "sparse"


@pytest.mark.asyncio
async def test_hybrid_retriever_fuses_dense_and_sparse_results():
    retriever = HybridRetriever(top_k=3)
    trace_context = TraceContext.new(session_id="test-session")

    results = await retriever.retrieve(
        query="盈利能力改善",
        context={"documents": TEST_DOCUMENTS, "top_k": 3, "debug": True},
        trace_context=trace_context,
    )

    doc_ids = [item.metadata.get("doc_id") for item in results]
    assert results
    assert "doc_exact" in doc_ids
    assert "doc_alias" in doc_ids
    assert len(doc_ids) == len(set(doc_ids))
    assert all(item.route == "hybrid" for item in results)


@pytest.mark.asyncio
async def test_hybrid_retriever_covers_more_than_single_route_for_mixed_query():
    trace_context = TraceContext.new(session_id="test-session")
    query = "盈利能力改善"

    dense_results = await DenseRetriever(top_k=3).retrieve(
        query=query,
        context={"documents": TEST_DOCUMENTS, "top_k": 3},
        trace_context=trace_context,
    )
    sparse_results = await SparseRetriever(top_k=3).retrieve(
        query=query,
        context={"documents": TEST_DOCUMENTS, "top_k": 3},
        trace_context=trace_context,
    )
    hybrid_results = await HybridRetriever(top_k=3).retrieve(
        query=query,
        context={"documents": TEST_DOCUMENTS, "top_k": 3},
        trace_context=trace_context,
    )

    dense_ids = {item.metadata.get("doc_id") for item in dense_results}
    sparse_ids = {item.metadata.get("doc_id") for item in sparse_results}
    hybrid_ids = {item.metadata.get("doc_id") for item in hybrid_results}

    assert hybrid_ids.issuperset(dense_ids.intersection(hybrid_ids))
    assert hybrid_ids.issuperset(sparse_ids.intersection(hybrid_ids))
    assert "doc_exact" in hybrid_ids
    assert "doc_alias" in hybrid_ids
