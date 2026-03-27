import json
import os
from pathlib import Path
from typing import Any

from app.core.retrievers.utils import RetrievalDocument, build_documents, dedup_key

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_KB_PATH = PROJECT_ROOT / "data" / "knowledge_base.jsonl"
DEFAULT_INDEX_PATH = PROJECT_ROOT / "data" / "retrieval_index.json"
SAMPLE_KB_PATH = PROJECT_ROOT / "data" / "knowledge_base.sample.jsonl"


class LocalKnowledgeBase:
    """Lightweight local knowledge base loader for hybrid retrieval."""

    def __init__(
        self,
        kb_path: str | None = None,
        index_path: str | None = None,
    ) -> None:
        self.explicit_kb_path = kb_path is not None
        self.explicit_index_path = index_path is not None
        self.kb_path = Path(kb_path) if kb_path else Path(os.getenv("RETRIEVER_KB_PATH", DEFAULT_KB_PATH))
        self.index_path = Path(index_path) if index_path else Path(os.getenv("RETRIEVER_INDEX_PATH", DEFAULT_INDEX_PATH))

    def load_documents(self) -> list[RetrievalDocument]:
        if self.explicit_index_path and self.index_path.exists():
            return self._load_json_documents(self.index_path)
        if self.explicit_kb_path and self.kb_path.exists():
            return self._load_json_documents(self.kb_path)
        if self.index_path.exists():
            return self._load_json_documents(self.index_path)
        if self.kb_path.exists():
            return self._load_json_documents(self.kb_path)
        if SAMPLE_KB_PATH.exists():
            return self._load_json_documents(SAMPLE_KB_PATH)
        return []

    def load_raw_documents(self) -> list[RetrievalDocument]:
        if self.kb_path.exists():
            return self._load_json_documents(self.kb_path)
        if SAMPLE_KB_PATH.exists():
            return self._load_json_documents(SAMPLE_KB_PATH)
        return []

    def _load_json_documents(self, path: Path) -> list[RetrievalDocument]:
        if path.suffix.lower() == ".jsonl":
            items = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
            items = payload if isinstance(payload, list) else payload.get("documents", [])

        documents: list[RetrievalDocument] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content", "")).strip()
            source = str(item.get("source", "")).strip() or "local_kb"
            metadata = dict(item.get("metadata", {}))
            if "dense_terms" in item:
                metadata["dense_terms"] = list(item.get("dense_terms") or [])
            if "sparse_terms" in item:
                metadata["sparse_terms"] = list(item.get("sparse_terms") or [])

            documents.append(
                RetrievalDocument(
                    doc_id=str(item.get("doc_id") or dedup_key(source, content)),
                    content=content,
                    source=source,
                    timestamp=item.get("timestamp"),
                    metadata=metadata,
                )
            )
        return [document for document in documents if document.content]


def resolve_documents(context: dict[str, Any] | None) -> list[RetrievalDocument]:
    payload = dict(context or {})
    documents = build_documents(payload)

    use_local_kb = bool(payload.get("kb_path") or payload.get("index_path"))
    if not use_local_kb:
        use_local_kb = os.getenv("RETRIEVER_ENABLE_LOCAL_KB", "0") == "1"

    local_documents: list[RetrievalDocument] = []
    if use_local_kb:
        loader = LocalKnowledgeBase(
            kb_path=payload.get("kb_path"),
            index_path=payload.get("index_path"),
        )
        local_documents = loader.load_documents()

    if documents and not payload.get("merge_local_kb"):
        return documents
    if documents and local_documents:
        merged: dict[str, RetrievalDocument] = {document.doc_id: document for document in documents}
        for document in local_documents:
            merged.setdefault(document.doc_id, document)
        return list(merged.values())
    if documents:
        return documents

    return local_documents
