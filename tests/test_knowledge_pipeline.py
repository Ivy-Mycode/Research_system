from pathlib import Path
from tempfile import SpooledTemporaryFile

import pytest
from starlette.datastructures import UploadFile

from app.core.schemas import TraceContext
from app.services.knowledge_pipeline import (
    KnowledgeIngestionService,
    chunk_text,
    parse_uploaded_content,
)


def test_parse_uploaded_content_for_csv():
    content = "name,metric\nA,盈利能力\nB,现金流\n".encode("utf-8")
    text = parse_uploaded_content("metrics.csv", content)
    assert "name: A | metric: 盈利能力" in text
    assert "name: B | metric: 现金流" in text


def test_parse_uploaded_content_for_pdf(monkeypatch: pytest.MonkeyPatch):
    class FakePage:
        def __init__(self, page: int, text: str) -> None:
            self.page = page
            self.text = text

    class FakeResult:
        parser = "pdfplumber"
        pages = [FakePage(1, "第一页内容"), FakePage(2, "第二页内容")]

    monkeypatch.setattr("app.services.knowledge_pipeline.extract_pdf_pages", lambda *_: FakeResult())

    text = parse_uploaded_content("report.pdf", b"%PDF-1.4")

    assert "[Page 1]" in text
    assert "第一页内容" in text
    assert "第二页内容" in text


def test_chunk_text_splits_long_text():
    text = ("第一段内容。" * 100) + "\n\n" + ("第二段内容。" * 100)
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=20)
    assert len(chunks) >= 2
    assert all(chunk.strip() for chunk in chunks)


@pytest.mark.asyncio
async def test_ingest_bytes_creates_kb_index_and_manifest(tmp_path: Path):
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

    result = await service.ingest_bytes(
        filename="report.md",
        content=(
            "# 财务总结\n\n"
            "## 盈利能力\n盈利能力改善，利润率回升。\n\n"
            "## 现金流\n现金流持续优化，经营现金净额改善。"
        ).encode("utf-8"),
        trace_context=TraceContext.new(session_id="ingest-test"),
        extra_metadata={"uploaded_by": "test-user"},
    )

    assert result["chunk_count"] >= 1
    assert Path(result["kb_path"]).exists()
    assert Path(result["index_path"]).exists()
    assert Path(result["vector_db_path"]).exists()
    assert Path(result["stored_path"]).exists()
    sources = service.list_sources()
    assert len(sources) == 1
    assert sources[0]["filename"] == "report.md"


@pytest.mark.asyncio
async def test_replace_and_delete_source_updates_manifest_and_index(tmp_path: Path):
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

    initial = await service.ingest_bytes(
        filename="report.md",
        content="盈利能力改善。".encode("utf-8"),
        trace_context=TraceContext.new(session_id="ingest-initial"),
    )
    source_id = initial["source_id"]

    replace_file = SpooledTemporaryFile()
    replace_file.write("现金流显著改善。".encode("utf-8"))
    replace_file.seek(0)
    replaced = await service.replace_source(
        source_id=source_id,
        upload_file=UploadFile(filename="replacement.md", file=replace_file),
        trace_context=TraceContext.new(session_id="replace-source"),
    )

    assert replaced["source_id"] == source_id
    assert replaced["filename"] == "replacement.md"
    sources = service.list_sources()
    assert len(sources) == 1
    assert sources[0]["filename"] == "replacement.md"

    deleted = await service.delete_source(
        source_id=source_id,
        trace_context=TraceContext.new(session_id="delete-source"),
    )
    assert deleted["deleted"] is True
    assert deleted["document_count"] == 0
    assert service.list_sources() == []


@pytest.mark.asyncio
async def test_ingest_pdf_bytes_preserves_page_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    class FakePage:
        def __init__(self, page: int, text: str) -> None:
            self.page = page
            self.text = text

    class FakeResult:
        parser = "pdfplumber"
        pages = [
            FakePage(1, "第一页关于盈利能力分析。"),
            FakePage(2, "第二页关于现金流分析。"),
        ]

    monkeypatch.setattr("app.services.knowledge_pipeline.extract_pdf_pages", lambda *_: FakeResult())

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

    result = await service.ingest_bytes(
        filename="report.pdf",
        content=b"%PDF-1.4",
        trace_context=TraceContext.new(session_id="pdf-ingest-test"),
    )

    kb_lines = (tmp_path / "knowledge_base.jsonl").read_text(encoding="utf-8").splitlines()
    assert result["parser"] == "pdfplumber"
    assert result["chunk_count"] >= 2
    assert any('"doc_type": "pdf"' in line for line in kb_lines)
    assert any('"page": 1' in line for line in kb_lines)
    assert any('"page": 2' in line for line in kb_lines)
