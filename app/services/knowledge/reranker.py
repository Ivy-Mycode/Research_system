from __future__ import annotations

import re
from typing import Protocol

from app.core.retrievers.utils import normalize_text, tokenize


class _ChunkCandidate(Protocol):
    chunk_id: str
    text: str
    title: str
    section_path: str
    vector_score: float
    sparse_score: float
    metadata: dict


class KnowledgeReranker:
    """Heuristic reranker for local knowledge retrieval candidates."""

    def rerank(
        self,
        query: str,
        candidates: list[_ChunkCandidate],
        *,
        top_k: int,
        supporting_queries: list[str] | None = None,
    ) -> list[_ChunkCandidate]:
        if not candidates:
            return []

        query_tokens = set(tokenize(query))
        normalized_query = normalize_text(query)
        supporting_query_tokens = [set(tokenize(item)) for item in (supporting_queries or []) if item.strip()]
        scored: list[tuple[float, _ChunkCandidate]] = []
        for candidate in candidates:
            lexical_overlap = self._lexical_overlap(query_tokens, candidate)
            phrase_bonus = self._phrase_bonus(normalized_query, candidate)
            title_bonus = self._title_bonus(query_tokens, candidate)
            multi_query_bonus = self._multi_query_bonus(supporting_query_tokens, candidate)
            route_bonus = self._route_bonus(candidate)
            rerank_score = (
                candidate.vector_score * 0.55
                + candidate.sparse_score * 0.20
                + lexical_overlap * 0.20
                + phrase_bonus
                + title_bonus
                + multi_query_bonus
                + route_bonus
            )
            candidate.metadata["rerank_score"] = rerank_score
            scored.append((rerank_score, candidate))

        scored.sort(key=lambda item: item[0], reverse=True)
        deduped: list[_ChunkCandidate] = []
        seen_signatures: set[str] = set()
        for _, candidate in scored:
            signature = self._dedupe_signature(candidate)
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            deduped.append(candidate)
            if len(deduped) >= top_k:
                break
        return deduped

    def _lexical_overlap(self, query_tokens: set[str], candidate: _ChunkCandidate) -> float:
        if not query_tokens:
            return 0.0
        candidate_tokens = set(tokenize("\n".join([candidate.title, candidate.section_path, candidate.text])))
        if not candidate_tokens:
            return 0.0
        return len(query_tokens & candidate_tokens) / max(len(query_tokens), 1)

    def _phrase_bonus(self, normalized_query: str, candidate: _ChunkCandidate) -> float:
        if not normalized_query:
            return 0.0
        haystack = normalize_text(" ".join([candidate.title, candidate.section_path, candidate.text]))
        condensed_query = normalized_query.replace(" ", "")
        condensed_haystack = haystack.replace(" ", "")
        if condensed_query and condensed_query in condensed_haystack:
            return 0.18
        return 0.0

    def _title_bonus(self, query_tokens: set[str], candidate: _ChunkCandidate) -> float:
        title_tokens = set(tokenize(candidate.title))
        if not title_tokens:
            return 0.0
        overlap = len(query_tokens & title_tokens)
        return min(0.12, overlap * 0.04)

    def _multi_query_bonus(self, supporting_query_tokens: list[set[str]], candidate: _ChunkCandidate) -> float:
        if not supporting_query_tokens:
            return 0.0
        candidate_tokens = set(tokenize("\n".join([candidate.title, candidate.section_path, candidate.text])))
        if not candidate_tokens:
            return 0.0
        best_overlap = 0.0
        for query_tokens in supporting_query_tokens:
            if not query_tokens:
                continue
            overlap = len(query_tokens & candidate_tokens) / max(len(query_tokens), 1)
            if overlap > best_overlap:
                best_overlap = overlap
        return min(0.10, best_overlap * 0.12)

    def _route_bonus(self, candidate: _ChunkCandidate) -> float:
        matched_routes = candidate.metadata.get("matched_routes") or []
        matched_queries = candidate.metadata.get("matched_queries") or []
        route_bonus = min(0.06, max(0, len(set(str(item) for item in matched_routes)) - 1) * 0.03)
        query_bonus = min(0.08, max(0, len(matched_queries) - 1) * 0.02)
        return route_bonus + query_bonus

    def _dedupe_signature(self, candidate: _ChunkCandidate) -> str:
        normalized = normalize_text(re.sub(r"\s+", " ", candidate.text))
        return normalized[:180]
