from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable

from app.core.retrievers.utils import char_ngrams, tokenize


class EmbeddingService:
    """Small deterministic embedding service for local MVP retrieval.

    The implementation uses hashed lexical-semantic features so the project can
    run end-to-end without adding heavyweight local model dependencies.
    """

    def __init__(self, dimension: int = 256) -> None:
        self.dimension = max(64, int(dimension))

    def format_text(
        self,
        *,
        title: str = "",
        section_path: str = "",
        content: str,
    ) -> str:
        parts = []
        if title.strip():
            parts.append(f"Title: {title.strip()}")
        if section_path.strip():
            parts.append(f"Section: {section_path.strip()}")
        parts.append(f"Content:\n{content.strip()}")
        return "\n".join(parts)

    def embed_text(self, text: str) -> list[float]:
        features = tokenize(text)
        features.extend(char_ngrams(text, min_n=2, max_n=3))
        if not features:
            return [0.0] * self.dimension

        vector = [0.0] * self.dimension
        for feature in features:
            digest = hashlib.sha1(feature.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm <= 0:
            return vector
        return [value / norm for value in vector]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_text(query)

    def embed_documents(self, texts: Iterable[str]) -> list[list[float]]:
        return [self.embed_text(text) for text in texts]
