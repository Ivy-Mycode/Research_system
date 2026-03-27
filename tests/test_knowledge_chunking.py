from app.core.retrievers.utils import tokenize
from app.services.knowledge.chunking import chunk_document_text


def test_chunk_document_text_is_heading_aware_and_keeps_overlap():
    text = """
# Memory Design

## Structured Memory
结构化记忆用于保存稳定事实。结构化记忆用于保存稳定事实。结构化记忆用于保存稳定事实。
结构化记忆用于保存稳定事实。结构化记忆用于保存稳定事实。结构化记忆用于保存稳定事实。

## Retrieval
检索阶段会优先召回相关 chunk。检索阶段会优先召回相关 chunk。检索阶段会优先召回相关 chunk。
检索阶段会优先召回相关 chunk。检索阶段会优先召回相关 chunk。检索阶段会优先召回相关 chunk。
""".strip()

    chunks = chunk_document_text(
        text,
        source_name="memory_design.md",
        target_chunk_tokens=30,
        max_chunk_tokens=45,
        chunk_overlap_tokens=8,
    )

    assert len(chunks) >= 2
    assert all(chunk.title for chunk in chunks)
    assert any("Structured Memory" in chunk.section_path for chunk in chunks)
    assert any("Retrieval" in chunk.section_path for chunk in chunks)

    overlap_found = False
    for left, right in zip(chunks, chunks[1:]):
        if set(tokenize(left.content)) & set(tokenize(right.content)):
            overlap_found = True
            break
    assert overlap_found


def test_chunk_document_text_merges_tiny_adjacent_chunks():
    text = """
# Report

## Risks
风险很小。

仍需关注库存周转、门店扩张节奏与现金流变化，避免因为太短的段落单独形成孤立 chunk。
""".strip()

    chunks = chunk_document_text(
        text,
        source_name="report.md",
        target_chunk_tokens=20,
        max_chunk_tokens=40,
        chunk_overlap_tokens=6,
        min_chunk_tokens=12,
    )

    assert len(chunks) == 1
    assert "风险很小" in chunks[0].content
    assert "库存周转" in chunks[0].content
