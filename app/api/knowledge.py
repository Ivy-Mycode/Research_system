import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.api.auth import get_current_user
from app.core.schemas import TraceContext
from app.services.knowledge_pipeline import KnowledgeIngestionService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/knowledge", tags=["knowledge"])

ALLOWED_UPLOAD_EXTENSIONS = {".txt", ".md", ".markdown", ".csv", ".json", ".jsonl", ".pdf"}
ALLOWED_UPLOAD_CONTENT_TYPES = {
    "text/plain",
    "text/markdown",
    "text/csv",
    "application/json",
    "application/x-ndjson",
    "application/pdf",
    "",
}


class UploadKnowledgeResponse(BaseModel):
    source_id: str
    filename: str
    stored_path: str
    kb_path: str
    index_path: str
    vector_db_path: str | None = None
    chunk_count: int
    byte_size: int
    parser: str


class SourceItemResponse(BaseModel):
    source_id: str
    filename: str
    stored_path: str
    file_sha256: str
    byte_size: int
    parser: str
    chunk_count: int
    uploaded_at: str
    metadata: dict[str, Any]


class ReindexResponse(BaseModel):
    kb_path: str
    index_path: str
    vector_db_path: str | None = None
    document_count: int


class DeleteKnowledgeResponse(BaseModel):
    source_id: str
    deleted: bool
    index_path: str
    vector_db_path: str | None = None
    document_count: int


def _validate_upload_file(file: UploadFile) -> None:
    suffix = Path(file.filename or "").suffix.lower()
    content_type = (file.content_type or "").lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型: {suffix or 'unknown'}，当前支持: {', '.join(sorted(ALLOWED_UPLOAD_EXTENSIONS))}",
        )
    if content_type not in ALLOWED_UPLOAD_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的内容类型: {content_type}",
        )


@router.post("/upload", response_model=UploadKnowledgeResponse)
async def upload_knowledge_file(
    file: UploadFile = File(...),
    user=Depends(get_current_user),
):
    _validate_upload_file(file)
    trace_context = TraceContext.new(
        session_id=f"knowledge-upload-{user.id}",
        metadata={"username": user.username, "filename": file.filename or ""},
    )
    service = KnowledgeIngestionService()
    result = await service.ingest_upload(
        upload_file=file,
        trace_context=trace_context,
        extra_metadata={"uploaded_by": str(user.id), "username": user.username},
    )
    logger.info(
        "[knowledge] uploaded filename=%s source_id=%s chunk_count=%s",
        result["filename"],
        result["source_id"],
        result["chunk_count"],
    )
    return UploadKnowledgeResponse(**result)


@router.post("/replace/{source_id}", response_model=UploadKnowledgeResponse)
async def replace_knowledge_file(
    source_id: str,
    file: UploadFile = File(...),
    user=Depends(get_current_user),
):
    _validate_upload_file(file)
    trace_context = TraceContext.new(
        session_id=f"knowledge-replace-{user.id}",
        metadata={"username": user.username, "filename": file.filename or "", "source_id": source_id},
    )
    service = KnowledgeIngestionService()
    try:
        result = await service.replace_source(
            source_id=source_id,
            upload_file=file,
            trace_context=trace_context,
            extra_metadata={"uploaded_by": str(user.id), "username": user.username},
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    logger.info(
        "[knowledge] replaced source_id=%s filename=%s chunk_count=%s",
        result["source_id"],
        result["filename"],
        result["chunk_count"],
    )
    return UploadKnowledgeResponse(**result)


@router.get("/sources", response_model=list[SourceItemResponse])
async def list_knowledge_sources(user=Depends(get_current_user)):
    service = KnowledgeIngestionService()
    items = service.list_sources()
    return [SourceItemResponse(**item) for item in items]


@router.post("/reindex", response_model=ReindexResponse)
async def rebuild_knowledge_index(user=Depends(get_current_user)):
    service = KnowledgeIngestionService()
    trace_context = TraceContext.new(
        session_id=f"knowledge-reindex-{user.id}",
        metadata={"username": user.username},
    )
    result = await service.rebuild_index(trace_context=trace_context)
    return ReindexResponse(**result)


@router.delete("/sources/{source_id}", response_model=DeleteKnowledgeResponse)
async def delete_knowledge_source(source_id: str, user=Depends(get_current_user)):
    service = KnowledgeIngestionService()
    trace_context = TraceContext.new(
        session_id=f"knowledge-delete-{user.id}",
        metadata={"username": user.username, "source_id": source_id},
    )
    try:
        result = await service.delete_source(source_id=source_id, trace_context=trace_context)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return DeleteKnowledgeResponse(**result)
