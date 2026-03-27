import csv
import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastapi import UploadFile
else:
    UploadFile = Any

from app.core.retrievers.indexer import build_index
from app.core.retrievers.knowledge_base import DEFAULT_INDEX_PATH, DEFAULT_KB_PATH
from app.core.schemas import TraceContext
from app.core.tracing import trace_async_operation
from app.services.knowledge import (
    EmbeddingService,
    SQLiteVectorStore,
    VectorRecord,
    chunk_document_text,
)
from app.services.knowledge.chunking import (
    DEFAULT_CHUNK_OVERLAP_TOKENS,
    DEFAULT_MAX_CHUNK_TOKENS,
    DEFAULT_TARGET_CHUNK_TOKENS,
)
from app.services.knowledge.pdf_parser import extract_pdf_pages
from app.services.knowledge.retrieval_service import DEFAULT_VECTOR_DB_PATH

logger = logging.getLogger(__name__)

DEFAULT_MANIFEST_PATH = DEFAULT_KB_PATH.parent / "knowledge_manifest.json"
DEFAULT_UPLOADS_DIR = DEFAULT_KB_PATH.parent / "uploads"
SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".csv", ".json", ".jsonl", ".pdf"}


class KnowledgeIngestionService:
    """Small local RAG ingestion pipeline.

    Responsibilities:
    - persist uploaded raw files
    - parse supported text-like formats
    - split parsed content into retrieval chunks
    - write chunks into the local knowledge base jsonl
    - rebuild the local retrieval index
    """

    def __init__(
        self,
        kb_path: Path | None = None,
        index_path: Path | None = None,
        manifest_path: Path | None = None,
        uploads_dir: Path | None = None,
        vector_db_path: Path | None = None,
        chunk_size: int = DEFAULT_TARGET_CHUNK_TOKENS,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
        max_chunk_size: int = DEFAULT_MAX_CHUNK_TOKENS,
    ) -> None:
        self.kb_path = Path(kb_path or DEFAULT_KB_PATH)
        self.index_path = Path(index_path or DEFAULT_INDEX_PATH)
        self.manifest_path = Path(manifest_path or DEFAULT_MANIFEST_PATH)
        self.uploads_dir = Path(uploads_dir or DEFAULT_UPLOADS_DIR)
        self.vector_db_path = Path(vector_db_path or DEFAULT_VECTOR_DB_PATH)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_chunk_size = max_chunk_size
        self.embedding_service = EmbeddingService()
        self.vector_store = SQLiteVectorStore(self.vector_db_path)

        self.kb_path.parent.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    async def ingest_upload(
        self,
        upload_file: UploadFile,
        trace_context: TraceContext | None = None,
        extra_metadata: dict[str, Any] | None = None,
        source_id: str | None = None,
    ) -> dict[str, Any]:
        file_bytes = await upload_file.read()
        return await self.ingest_bytes(
            filename=upload_file.filename or "upload.txt",
            content=file_bytes,
            trace_context=trace_context,
            extra_metadata=extra_metadata,
            source_id=source_id,
        )

    async def ingest_bytes(
        self,
        filename: str,
        content: bytes,
        trace_context: TraceContext | None = None,
        extra_metadata: dict[str, Any] | None = None,
        source_id: str | None = None,
    ) -> dict[str, Any]:
        async def _ingest() -> dict[str, Any]:
            suffix = Path(filename).suffix.lower()
            if suffix not in SUPPORTED_EXTENSIONS:
                raise ValueError(
                    f"暂不支持该文件类型: {suffix or 'unknown'}，"
                    f"当前支持: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
                )

            file_sha256 = hashlib.sha256(content).hexdigest()
            target_source_id = source_id or file_sha256[:16]
            parser_name = suffix.lstrip(".") or "text"
            stored_filename = f"{target_source_id}_{sanitize_filename(filename)}"
            stored_path = self.uploads_dir / stored_filename
            stored_path.write_bytes(content)

            if suffix == ".pdf":
                pdf_result = extract_pdf_pages(filename, content)
                parser_name = pdf_result.parser
                chunk_documents = self._build_pdf_chunk_documents(
                    filename=filename,
                    source_id=target_source_id,
                    stored_path=stored_path,
                    parser_name=parser_name,
                    pages=pdf_result.pages,
                    extra_metadata=extra_metadata,
                )
            else:
                parsed_text = parse_uploaded_content(filename, content)
                if not parsed_text.strip():
                    raise ValueError("文件解析后为空，无法建立检索索引")

                structured_chunks = chunk_document_text(
                    parsed_text,
                    source_name=filename,
                    target_chunk_tokens=self.chunk_size,
                    max_chunk_tokens=self.max_chunk_size,
                    chunk_overlap_tokens=self.chunk_overlap,
                )
                if not structured_chunks:
                    raise ValueError("文件切块后为空，无法建立检索索引")

                chunk_documents = [
                    {
                        "doc_id": f"{target_source_id}_chunk_{chunk.chunk_index + 1}",
                        "content": chunk.content,
                        "source": f"upload:{filename}",
                        "timestamp": current_timestamp(),
                        "metadata": {
                            "chunk_id": f"{target_source_id}_chunk_{chunk.chunk_index + 1}",
                            "doc_id": target_source_id,
                            "source_id": target_source_id,
                            "source_name": filename,
                            "filename": filename,
                            "stored_path": str(stored_path),
                            "parser": parser_name,
                            "title": chunk.title,
                            "section_path": chunk.section_path,
                            "chunk_index": chunk.chunk_index,
                            "chunk_count": len(structured_chunks),
                            "token_count": chunk.token_count,
                            **(extra_metadata or {}),
                        },
                    }
                    for chunk in structured_chunks
                ]
            if not chunk_documents:
                raise ValueError("文件切块后为空，无法建立检索索引")

            self._upsert_documents(source_id=target_source_id, new_documents=chunk_documents)
            self._upsert_vector_records(source_id=target_source_id, documents=chunk_documents)
            manifest_entry = {
                "source_id": target_source_id,
                "filename": filename,
                "stored_path": str(stored_path),
                "file_sha256": file_sha256,
                "byte_size": len(content),
                "parser": parser_name,
                "chunk_count": len(chunk_documents),
                "uploaded_at": current_timestamp(),
                "metadata": extra_metadata or {},
            }
            self._upsert_manifest_entry(manifest_entry)
            index_output = build_index(
                kb_path=str(self.kb_path),
                output_path=str(self.index_path),
            )

            return {
                "source_id": target_source_id,
                "filename": filename,
                "stored_path": str(stored_path),
                "kb_path": str(self.kb_path),
                "index_path": str(index_output),
                "vector_db_path": str(self.vector_db_path),
                "chunk_count": len(chunk_documents),
                "byte_size": len(content),
                "parser": parser_name,
            }

        return await trace_async_operation(
            component_name="knowledge.ingest",
            trace_context=trace_context,
            input_summary=f"filename={filename} bytes={len(content)}",
            operation=_ingest(),
        )

    async def delete_source(
        self,
        source_id: str,
        trace_context: TraceContext | None = None,
    ) -> dict[str, Any]:
        async def _delete() -> dict[str, Any]:
            source = self.get_source(source_id)
            if source is None:
                raise KeyError(f"知识库文档源不存在: {source_id}")

            self._delete_stored_file(source)
            self._remove_documents(source_id)
            self._remove_manifest_entry(source_id)
            self.vector_store.delete_by_doc(source_id)
            index_output = build_index(
                kb_path=str(self.kb_path),
                output_path=str(self.index_path),
            )
            return {
                "source_id": source_id,
                "deleted": True,
                "index_path": str(index_output),
                "vector_db_path": str(self.vector_db_path),
                "document_count": len(self._load_kb_documents()),
            }

        return await trace_async_operation(
            component_name="knowledge.delete",
            trace_context=trace_context,
            input_summary=f"source_id={source_id}",
            operation=_delete(),
        )

    async def replace_source(
        self,
        source_id: str,
        upload_file: UploadFile,
        trace_context: TraceContext | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        source = self.get_source(source_id)
        if source is None:
            raise KeyError(f"知识库文档源不存在: {source_id}")

        old_stored_path = source.get("stored_path")
        result = await self.ingest_upload(
            upload_file=upload_file,
            trace_context=trace_context,
            extra_metadata=extra_metadata,
            source_id=source_id,
        )
        if isinstance(old_stored_path, str) and old_stored_path and old_stored_path != result["stored_path"]:
            old_path = Path(old_stored_path)
            if old_path.exists():
                old_path.unlink()
        return result

    async def rebuild_index(self, trace_context: TraceContext | None = None) -> dict[str, Any]:
        async def _rebuild() -> dict[str, Any]:
            output = build_index(kb_path=str(self.kb_path), output_path=str(self.index_path))
            documents = self._load_kb_documents()
            self._rebuild_vector_store(documents)
            return {
                "kb_path": str(self.kb_path),
                "index_path": str(output),
                "vector_db_path": str(self.vector_db_path),
                "document_count": len(documents),
            }

        return await trace_async_operation(
            component_name="knowledge.reindex",
            trace_context=trace_context,
            input_summary=f"kb_path={self.kb_path}",
            operation=_rebuild(),
        )

    def list_sources(self) -> list[dict[str, Any]]:
        if not self.manifest_path.exists():
            return []
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            return []
        return payload

    def get_source(self, source_id: str) -> dict[str, Any] | None:
        for entry in self.list_sources():
            if entry.get("source_id") == source_id:
                return entry
        return None

    def _upsert_documents(self, source_id: str, new_documents: list[dict[str, Any]]) -> None:
        existing_documents = self._load_kb_documents()
        filtered = [
            document
            for document in existing_documents
            if str(document.get("metadata", {}).get("source_id", "")) != source_id
        ]
        filtered.extend(new_documents)
        self.kb_path.write_text(
            "\n".join(json.dumps(document, ensure_ascii=False) for document in filtered) + "\n",
            encoding="utf-8",
        )

    def _load_kb_documents(self) -> list[dict[str, Any]]:
        if not self.kb_path.exists():
            return []
        return [
            json.loads(line)
            for line in self.kb_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def _remove_documents(self, source_id: str) -> None:
        existing_documents = self._load_kb_documents()
        filtered = [
            document
            for document in existing_documents
            if str(document.get("metadata", {}).get("source_id", "")) != source_id
        ]
        if filtered:
            self.kb_path.write_text(
                "\n".join(json.dumps(document, ensure_ascii=False) for document in filtered) + "\n",
                encoding="utf-8",
            )
        elif self.kb_path.exists():
            self.kb_path.write_text("", encoding="utf-8")

    def _upsert_manifest_entry(self, new_entry: dict[str, Any]) -> None:
        entries = self.list_sources()
        entries = [entry for entry in entries if entry.get("source_id") != new_entry["source_id"]]
        entries.append(new_entry)
        entries.sort(key=lambda item: item.get("uploaded_at", ""), reverse=True)
        self.manifest_path.write_text(
            json.dumps(entries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _remove_manifest_entry(self, source_id: str) -> None:
        entries = [entry for entry in self.list_sources() if entry.get("source_id") != source_id]
        self.manifest_path.write_text(
            json.dumps(entries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _delete_stored_file(self, source: dict[str, Any]) -> None:
        stored_path = source.get("stored_path")
        if not isinstance(stored_path, str) or not stored_path:
            return
        path = Path(stored_path)
        if path.exists():
            path.unlink()

    def _build_pdf_chunk_documents(
        self,
        *,
        filename: str,
        source_id: str,
        stored_path: Path,
        parser_name: str,
        pages: list[Any],
        extra_metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        documents: list[dict[str, Any]] = []
        total_chunks = 0
        pending_chunks: list[tuple[int, Any]] = []
        for page in pages:
            page_chunks = chunk_document_text(
                page.text,
                source_name=filename,
                target_chunk_tokens=self.chunk_size,
                max_chunk_tokens=self.max_chunk_size,
                chunk_overlap_tokens=self.chunk_overlap,
            )
            for chunk in page_chunks:
                pending_chunks.append((page.page, chunk))

        total_chunks = len(pending_chunks)
        for global_index, (page_number, chunk) in enumerate(pending_chunks):
            chunk_id = f"{source_id}_p{page_number}_chunk_{global_index + 1}"
            documents.append(
                {
                    "doc_id": chunk_id,
                    "content": chunk.content,
                    "source": f"upload:{filename}",
                    "timestamp": current_timestamp(),
                    "metadata": {
                        "chunk_id": chunk_id,
                        "doc_id": source_id,
                        "source_id": source_id,
                        "source_name": filename,
                        "filename": filename,
                        "stored_path": str(stored_path),
                        "parser": parser_name,
                        "doc_type": "pdf",
                        "page": page_number,
                        "title": chunk.title or f"Page {page_number}",
                        "section_path": chunk.section_path or f"Page {page_number}",
                        "chunk_index": global_index,
                        "chunk_count": total_chunks,
                        "token_count": chunk.token_count,
                        **(extra_metadata or {}),
                    },
                }
            )
        return documents

    def _upsert_vector_records(self, source_id: str, documents: list[dict[str, Any]]) -> None:
        self.vector_store.delete_by_doc(source_id)
        formatted_texts = [
            self.embedding_service.format_text(
                title=str(document.get("metadata", {}).get("title", "")),
                section_path=str(document.get("metadata", {}).get("section_path", "")),
                content=str(document.get("content", "")),
            )
            for document in documents
        ]
        embeddings = self.embedding_service.embed_documents(formatted_texts)
        records = [
            VectorRecord(
                chunk_id=str(document.get("metadata", {}).get("chunk_id") or document.get("doc_id")),
                doc_id=str(document.get("metadata", {}).get("doc_id") or source_id),
                content=str(document.get("content", "")),
                embedding=embedding,
                source_name=str(document.get("metadata", {}).get("source_name") or document.get("source", "")),
                title=str(document.get("metadata", {}).get("title", "")),
                section_path=str(document.get("metadata", {}).get("section_path", "")),
                metadata=dict(document.get("metadata", {})),
            )
            for document, embedding in zip(documents, embeddings)
        ]
        self.vector_store.upsert(records)

    def _rebuild_vector_store(self, documents: list[dict[str, Any]]) -> None:
        if self.vector_db_path.exists():
            self.vector_db_path.unlink()
        self.vector_store = SQLiteVectorStore(self.vector_db_path)
        grouped: dict[str, list[dict[str, Any]]] = {}
        for document in documents:
            source_id = str(document.get("metadata", {}).get("doc_id") or document.get("metadata", {}).get("source_id", ""))
            grouped.setdefault(source_id, []).append(document)
        for source_id, source_documents in grouped.items():
            self._upsert_vector_records(source_id=source_id, documents=source_documents)


def sanitize_filename(filename: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", filename).strip("._")
    return cleaned or "upload.txt"


def current_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_uploaded_content(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md", ".markdown"}:
        return content.decode("utf-8", errors="ignore")
    if suffix == ".csv":
        text = content.decode("utf-8", errors="ignore")
        reader = csv.DictReader(StringIO(text))
        rows = []
        for row in reader:
            row_text = " | ".join(f"{key}: {value}" for key, value in row.items())
            rows.append(row_text)
        return "\n".join(rows)
    if suffix == ".json":
        payload = json.loads(content.decode("utf-8", errors="ignore"))
        return json.dumps(payload, ensure_ascii=False, indent=2)
    if suffix == ".jsonl":
        lines = []
        for line in content.decode("utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                lines.append(line)
                continue
            lines.append(json.dumps(payload, ensure_ascii=False))
        return "\n".join(lines)
    if suffix == ".pdf":
        pdf_result = extract_pdf_pages(filename, content)
        return "\n\n".join(
            f"[Page {page.page}]\n{page.text}"
            for page in pdf_result.pages
            if page.text.strip()
        )
    raise ValueError(f"unsupported file type: {suffix}")


def chunk_text(text: str, chunk_size: int = DEFAULT_TARGET_CHUNK_TOKENS, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP_TOKENS) -> list[str]:
    """Backward-compatible wrapper returning only chunk text."""

    return [
        chunk.content
        for chunk in chunk_document_text(
            text,
            source_name="document",
            target_chunk_tokens=chunk_size,
            chunk_overlap_tokens=chunk_overlap,
        )
    ]


def split_large_block(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    return chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
