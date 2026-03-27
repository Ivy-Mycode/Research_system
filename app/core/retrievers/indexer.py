import json
from pathlib import Path

from app.core.retrievers.dense import build_dense_features
from app.core.retrievers.knowledge_base import LocalKnowledgeBase
from app.core.retrievers.sparse import build_sparse_terms


def build_index(
    kb_path: str | None = None,
    output_path: str | None = None,
) -> Path:
    loader = LocalKnowledgeBase(kb_path=kb_path)
    documents = loader.load_raw_documents()
    if output_path is None:
        if kb_path is not None:
            target = Path(kb_path).with_name("retrieval_index.json")
        else:
            target = Path(loader.index_path)
    else:
        target = Path(output_path)

    indexed_documents = []
    for document in documents:
        metadata = dict(document.metadata)
        search_text = _document_embedding_text(document.content, metadata)
        indexed_documents.append(
            {
                "doc_id": document.doc_id,
                "content": document.content,
                "source": document.source,
                "timestamp": document.timestamp,
                "metadata": metadata,
                "dense_terms": build_dense_features(search_text),
                "sparse_terms": build_sparse_terms(search_text),
            }
        )

    target.write_text(
        json.dumps({"documents": indexed_documents}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target


def _document_embedding_text(content: str, metadata: dict) -> str:
    parts = []
    title = str(metadata.get("title", "")).strip()
    section_path = str(metadata.get("section_path", "")).strip()
    if title:
        parts.append(title)
    if section_path:
        parts.append(section_path)
    parts.append(content)
    return "\n".join(part for part in parts if part)
