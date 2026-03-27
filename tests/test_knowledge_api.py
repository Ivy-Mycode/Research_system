from pathlib import Path
from tempfile import SpooledTemporaryFile

import pytest
from starlette.datastructures import UploadFile

from app.api import knowledge as knowledge_module
from app.services.knowledge_pipeline import KnowledgeIngestionService


class FakeUser:
    id = "user-1"
    username = "tester"


class FakeUpload:
    def __init__(self, filename: str, content_type: str) -> None:
        self.filename = filename
        self.content_type = content_type


def make_upload_file(filename: str, content: str) -> UploadFile:
    file_obj = SpooledTemporaryFile()
    file_obj.write(content.encode("utf-8"))
    file_obj.seek(0)
    return UploadFile(filename=filename, file=file_obj)


@pytest.mark.asyncio
async def test_upload_list_and_reindex_knowledge_api(tmp_path: Path, monkeypatch):
    def service_factory() -> KnowledgeIngestionService:
        return KnowledgeIngestionService(
            kb_path=tmp_path / "knowledge_base.jsonl",
            index_path=tmp_path / "retrieval_index.json",
            manifest_path=tmp_path / "knowledge_manifest.json",
            uploads_dir=tmp_path / "uploads",
            vector_db_path=tmp_path / "knowledge_vectors.sqlite3",
            chunk_size=40,
            chunk_overlap=8,
            max_chunk_size=60,
        )

    monkeypatch.setattr(knowledge_module, "KnowledgeIngestionService", service_factory)

    upload_response = await knowledge_module.upload_knowledge_file(
        file=make_upload_file("research.md", "盈利能力改善。\n\n现金流改善。"),
        user=FakeUser(),
    )
    assert upload_response.filename == "research.md"
    assert upload_response.chunk_count >= 1
    assert upload_response.vector_db_path

    list_response = await knowledge_module.list_knowledge_sources(user=FakeUser())
    assert len(list_response) == 1
    assert list_response[0].filename == "research.md"

    reindex_response = await knowledge_module.rebuild_knowledge_index(user=FakeUser())
    assert reindex_response.document_count >= 1
    assert reindex_response.vector_db_path

    replaced = await knowledge_module.replace_knowledge_file(
        source_id=upload_response.source_id,
        file=make_upload_file("replacement.md", "估值指标回落。\n\n利润率回升。"),
        user=FakeUser(),
    )
    assert replaced.source_id == upload_response.source_id
    assert replaced.filename == "replacement.md"

    list_response_after_replace = await knowledge_module.list_knowledge_sources(user=FakeUser())
    assert len(list_response_after_replace) == 1
    assert list_response_after_replace[0].filename == "replacement.md"

    deleted = await knowledge_module.delete_knowledge_source(
        source_id=upload_response.source_id,
        user=FakeUser(),
    )
    assert deleted.deleted is True
    assert deleted.document_count == 0


@pytest.mark.asyncio
async def test_upload_pdf_file_is_allowed(tmp_path: Path, monkeypatch):
    def service_factory() -> KnowledgeIngestionService:
        return KnowledgeIngestionService(
            kb_path=tmp_path / "knowledge_base.jsonl",
            index_path=tmp_path / "retrieval_index.json",
            manifest_path=tmp_path / "knowledge_manifest.json",
            uploads_dir=tmp_path / "uploads",
            vector_db_path=tmp_path / "knowledge_vectors.sqlite3",
            chunk_size=40,
            chunk_overlap=8,
            max_chunk_size=60,
        )

    class FakePage:
        def __init__(self, page: int, text: str) -> None:
            self.page = page
            self.text = text

    class FakeResult:
        parser = "pdfplumber"
        pages = [FakePage(1, "第一页 PDF 内容")]

    monkeypatch.setattr(knowledge_module, "KnowledgeIngestionService", service_factory)
    monkeypatch.setattr("app.services.knowledge_pipeline.extract_pdf_pages", lambda *_: FakeResult())

    upload = make_upload_file("research.pdf", "%PDF-1.4 fake")
    response = await knowledge_module.upload_knowledge_file(file=upload, user=FakeUser())

    assert response.filename == "research.pdf"
    assert response.parser == "pdfplumber"


def test_validate_upload_file_accepts_application_pdf():
    knowledge_module._validate_upload_file(FakeUpload("research.pdf", "application/pdf"))
