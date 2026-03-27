from __future__ import annotations

import json
import math
import sqlite3
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class VectorRecord:
    chunk_id: str
    doc_id: str
    content: str
    embedding: list[float]
    source_name: str
    title: str = ""
    section_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class VectorSearchResult:
    chunk_id: str
    doc_id: str
    content: str
    score: float
    source_name: str
    title: str = ""
    section_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseVectorStore(ABC):
    @abstractmethod
    def upsert(self, records: list[VectorRecord]) -> None:
        """Insert or update vector records."""

    @abstractmethod
    def delete_by_doc(self, doc_id: str) -> None:
        """Delete all chunk rows that belong to one logical document."""

    @abstractmethod
    def similarity_search(
        self,
        query_vector: list[float],
        *,
        top_k: int = 20,
    ) -> list[VectorSearchResult]:
        """Return the most similar chunks for the given query vector."""


class SQLiteVectorStore(BaseVectorStore):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        with sqlite3.connect(self.path) as conn:
            conn.executemany(
                """
                INSERT INTO knowledge_vectors (
                    chunk_id, doc_id, source_name, title, section_path, content, embedding_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    doc_id=excluded.doc_id,
                    source_name=excluded.source_name,
                    title=excluded.title,
                    section_path=excluded.section_path,
                    content=excluded.content,
                    embedding_json=excluded.embedding_json,
                    metadata_json=excluded.metadata_json
                """,
                [
                    (
                        record.chunk_id,
                        record.doc_id,
                        record.source_name,
                        record.title,
                        record.section_path,
                        record.content,
                        json.dumps(record.embedding),
                        json.dumps(record.metadata, ensure_ascii=False),
                    )
                    for record in records
                ],
            )
            conn.commit()

    def delete_by_doc(self, doc_id: str) -> None:
        with sqlite3.connect(self.path) as conn:
            conn.execute("DELETE FROM knowledge_vectors WHERE doc_id = ?", (doc_id,))
            conn.commit()

    def similarity_search(
        self,
        query_vector: list[float],
        *,
        top_k: int = 20,
    ) -> list[VectorSearchResult]:
        if not query_vector:
            return []

        with sqlite3.connect(self.path) as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, doc_id, source_name, title, section_path, content, embedding_json, metadata_json
                FROM knowledge_vectors
                """
            ).fetchall()

        scored: list[VectorSearchResult] = []
        for chunk_id, doc_id, source_name, title, section_path, content, embedding_json, metadata_json in rows:
            vector = json.loads(embedding_json)
            score = _cosine_similarity(query_vector, vector)
            if score <= 0:
                continue
            scored.append(
                VectorSearchResult(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    content=content,
                    score=score,
                    source_name=source_name,
                    title=title or "",
                    section_path=section_path or "",
                    metadata=json.loads(metadata_json or "{}"),
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def _initialize(self) -> None:
        with sqlite3.connect(self.path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS knowledge_vectors (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    title TEXT,
                    section_path TEXT,
                    content TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    metadata_json TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_knowledge_vectors_doc_id ON knowledge_vectors(doc_id)"
            )
            conn.commit()


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(left_value * right_value for left_value, right_value in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    return dot / (left_norm * right_norm)
