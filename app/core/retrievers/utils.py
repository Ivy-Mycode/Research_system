import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from app.core.schemas import Evidence

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")


@dataclass(slots=True)
class RetrievalDocument:
    """Normalized retrieval document used by dense / sparse / hybrid retrievers."""

    doc_id: str
    content: str
    source: str
    timestamp: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def normalize_text(text: str) -> str:
    return " ".join((text or "").lower().strip().split())


def tokenize(text: str) -> list[str]:
    """Tokenize mixed Chinese / English text for lightweight retrieval."""

    normalized = normalize_text(text)
    tokens: list[str] = []
    for chunk in TOKEN_PATTERN.findall(normalized):
        if re.fullmatch(r"[\u4e00-\u9fff]+", chunk):
            tokens.extend(list(chunk))
            if len(chunk) > 1:
                tokens.extend(chunk[index : index + 2] for index in range(len(chunk) - 1))
        else:
            tokens.append(chunk)
    return [token for token in tokens if token]


def char_ngrams(text: str, min_n: int = 2, max_n: int = 3) -> list[str]:
    compact = normalize_text(text).replace(" ", "")
    grams: list[str] = []
    for n in range(min_n, max_n + 1):
        grams.extend(compact[index : index + n] for index in range(max(0, len(compact) - n + 1)))
    return [gram for gram in grams if gram]


def stable_hash(value: str) -> str:
    return hashlib.md5(value.encode("utf-8")).hexdigest()


def dedup_key(source: str, content: str) -> str:
    return stable_hash(f"{normalize_text(source)}::{normalize_text(content)}")


def build_documents(context: dict[str, Any] | None) -> list[RetrievalDocument]:
    """Build a retrieval corpus from the current execution context.

    Supported inputs:
    - context["documents"]: list[str | dict | Evidence | RetrievalDocument]
    - context["tool_calls"] / context["tool_history"]: legacy worker outputs
    """

    payload = dict(context or {})
    raw_documents = payload.get("documents")
    if raw_documents is None:
        raw_documents = payload.get("tool_calls") or payload.get("tool_history") or []

    documents: list[RetrievalDocument] = []
    for index, item in enumerate(raw_documents):
        if isinstance(item, RetrievalDocument):
            documents.append(item)
            continue

        if isinstance(item, Evidence):
            doc_source = item.source or "evidence"
            doc_content = item.content
            doc_metadata = dict(item.metadata)
            documents.append(
                RetrievalDocument(
                    doc_id=doc_metadata.get("doc_id") or dedup_key(doc_source, doc_content),
                    content=doc_content,
                    source=doc_source,
                    timestamp=item.timestamp,
                    metadata=doc_metadata,
                )
            )
            continue

        if isinstance(item, str):
            documents.append(
                RetrievalDocument(
                    doc_id=dedup_key("inline_document", item),
                    content=item,
                    source="inline_document",
                    metadata={"rank": index + 1},
                )
            )
            continue

        if not isinstance(item, dict):
            continue

        if "content" in item:
            doc_content = str(item.get("content", "")).strip()
            doc_source = str(item.get("source", "")).strip() or "inline_document"
            doc_metadata = dict(item.get("metadata", {}))
            documents.append(
                RetrievalDocument(
                    doc_id=str(item.get("doc_id") or dedup_key(doc_source, doc_content)),
                    content=doc_content,
                    source=doc_source,
                    timestamp=item.get("timestamp"),
                    metadata=doc_metadata,
                )
            )
            continue

        doc_content = str(item.get("output", "")).strip()
        doc_source = str(item.get("tool_name", "")).strip() or "unknown_tool"
        documents.append(
            RetrievalDocument(
                doc_id=dedup_key(doc_source, doc_content or str(index)),
                content=doc_content,
                source=doc_source,
                timestamp=item.get("timestamp"),
                metadata={
                    "task_id": item.get("task_id", ""),
                    "arguments": item.get("arguments", "{}"),
                    "rank": index + 1,
                },
            )
        )
    return [document for document in documents if document.content]


def document_search_text(document: RetrievalDocument) -> str:
    arguments = str(document.metadata.get("arguments", "")).strip()
    return " ".join(part for part in [document.source, arguments, document.content] if part)
