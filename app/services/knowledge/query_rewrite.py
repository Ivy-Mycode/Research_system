from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from app.core.retrievers.dense import DEFAULT_SEMANTIC_ALIASES
from app.core.retrievers.utils import normalize_text, tokenize

DEFAULT_MAX_QUERY_VARIANTS = 8
STRATEGY_PRIORITY = {
    "original": 0,
    "task_focus": 1,
    "root_context": 2,
    "decomposition": 3,
    "synonym_expansion": 4,
    "constraint_focus": 5,
    "hyde": 6,
    "entity_terms": 7,
}

CHINESE_PHRASE_PATTERN = re.compile(r"[\u4e00-\u9fff]{2,12}")
LATIN_ENTITY_PATTERN = re.compile(r"\b[A-Za-z][A-Za-z0-9_.:/+-]{1,}\b")
NUMBER_ENTITY_PATTERN = re.compile(r"\b\d{4,6}\b")
CLAUSE_SPLIT_PATTERN = re.compile(r"(?:[;；。]|以及|并且|同时|另外|此外|分别|对比|比较|并|且)")
CONSTRAINT_PATTERN = re.compile(
    r"(近[一二三四五六七八九十两0-9]+年|20\d{2}(?:年|[-/]\d{1,2}(?:[-/]\d{1,2})?)?|同比|环比|按(?:地区|季度|月份|产品|业务|渠道|客户)"
    r"|只看[^，。；,;]{1,18}|仅看[^，。；,;]{1,18}|限定[^，。；,;]{1,18}|排除[^，。；,;]{1,18})"
)

STOPWORDS = {
    "什么",
    "怎么",
    "如何",
    "哪些",
    "哪个",
    "一下",
    "分析",
    "比较",
    "对比",
    "研究",
    "说明",
    "情况",
    "问题",
    "原因",
    "影响",
    "是否",
    "以及",
    "并且",
    "同时",
    "继续",
    "用户",
    "我们",
    "需要",
    "关于",
}


@dataclass(slots=True)
class QueryVariant:
    text: str
    strategy: str
    weight: float = 1.0
    for_vector: bool = True
    for_sparse: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class QueryPlan:
    original_query: str
    variants: list[QueryVariant]
    root_query: str = ""
    task_query: str = ""

    def vector_variants(self) -> list[QueryVariant]:
        return [variant for variant in self.variants if variant.for_vector]

    def sparse_variants(self) -> list[QueryVariant]:
        return [variant for variant in self.variants if variant.for_sparse]

    def supporting_queries(self) -> list[str]:
        return [
            variant.text
            for variant in self.variants
            if variant.strategy != "original" and variant.text.strip()
        ]


class QueryRewriteService:
    """Build lightweight multi-query plans for KB retrieval.

    The implementation stays deterministic and local so the retrieval stack can
    benefit from query decomposition / expansion without adding a new online
    dependency to the hot path.
    """

    def __init__(
        self,
        *,
        semantic_aliases: Mapping[str, list[str]] | None = None,
        max_variants: int = DEFAULT_MAX_QUERY_VARIANTS,
        enable_multi_query: bool = True,
        enable_hyde: bool = True,
        enable_decomposition: bool = True,
    ) -> None:
        self.semantic_aliases = dict(semantic_aliases or DEFAULT_SEMANTIC_ALIASES)
        self.max_variants = max(1, int(max_variants))
        self.enable_multi_query = enable_multi_query
        self.enable_hyde = enable_hyde
        self.enable_decomposition = enable_decomposition

    def build_query_plan(
        self,
        query: str,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> QueryPlan:
        normalized_query = self._normalize(query)
        if not normalized_query:
            return QueryPlan(original_query="", variants=[])

        payload = dict(context or {})
        task_query = self._normalize(str(payload.get("task_description") or payload.get("task_query") or query))
        root_query = self._normalize(str(payload.get("root_query") or payload.get("user_input") or query))

        variants: list[QueryVariant] = [
            QueryVariant(text=normalized_query, strategy="original", weight=1.0),
        ]

        if not self.enable_multi_query:
            return QueryPlan(
                original_query=normalized_query,
                variants=variants,
                root_query=root_query,
                task_query=task_query,
            )

        seed_queries = self._collect_seed_queries(
            normalized_query,
            task_query=task_query,
            root_query=root_query,
            payload=payload,
        )

        if task_query and task_query != normalized_query:
            variants.append(
                QueryVariant(
                    text=task_query,
                    strategy="task_focus",
                    weight=0.97,
                )
            )

        if root_query and root_query not in {normalized_query, task_query}:
            variants.append(
                QueryVariant(
                    text=f"{task_query or normalized_query} | 总问题：{root_query}",
                    strategy="root_context",
                    weight=0.92,
                )
            )

        decomposed = self._dedupe_texts(
            text
            for seed in seed_queries
            for text in self._decompose(seed)
        )
        for text in decomposed[:3]:
            variants.append(
                QueryVariant(
                    text=text,
                    strategy="decomposition",
                    weight=0.9,
                )
            )

        synonym_queries = self._dedupe_texts(
            text
            for seed in seed_queries
            for text in self._expand_semantic_aliases(seed)
        )
        for text in synonym_queries[:2]:
            variants.append(
                QueryVariant(
                    text=text,
                    strategy="synonym_expansion",
                    weight=0.86,
                )
            )

        entities = self._extract_entities(" ".join(seed_queries))
        if entities:
            variants.append(
                QueryVariant(
                    text=" ".join(entities[:6]),
                    strategy="entity_terms",
                    weight=0.82,
                )
            )

        constraints = self._extract_constraints(" ".join(seed_queries))
        if constraints:
            constraint_query = " ".join(entities[:4] + constraints[:3]).strip()
            if constraint_query:
                variants.append(
                    QueryVariant(
                        text=constraint_query,
                        strategy="constraint_focus",
                        weight=0.84,
                    )
                )

        if self.enable_hyde:
            hyde_query = self._build_hyde(
                base_query=normalized_query,
                root_query=root_query,
                task_query=task_query,
                decomposed=decomposed,
                entities=entities,
                constraints=constraints,
                synonym_queries=synonym_queries,
            )
            if hyde_query:
                variants.append(
                    QueryVariant(
                        text=hyde_query,
                        strategy="hyde",
                        weight=0.78,
                        for_sparse=False,
                    )
                )

        deduped = self._dedupe_variants(variants)
        deduped.sort(key=lambda item: (STRATEGY_PRIORITY.get(item.strategy, 99), -item.weight))
        return QueryPlan(
            original_query=normalized_query,
            variants=deduped[: self.max_variants],
            root_query=root_query,
            task_query=task_query,
        )

    def _collect_seed_queries(
        self,
        query: str,
        *,
        task_query: str,
        root_query: str,
        payload: dict[str, Any],
    ) -> list[str]:
        raw_queries: list[str] = [query]
        if task_query:
            raw_queries.append(task_query)
        if root_query:
            raw_queries.append(root_query)
        for item in payload.get("task_queries") or []:
            if isinstance(item, str):
                raw_queries.append(item)
        for item in payload.get("dependency_queries") or []:
            if isinstance(item, str):
                raw_queries.append(item)
        return self._dedupe_texts(raw_queries)

    def _decompose(self, text: str) -> list[str]:
        if not self.enable_decomposition:
            return []
        parts = [part.strip(" ，,;；。") for part in CLAUSE_SPLIT_PATTERN.split(text or "")]
        return [part for part in parts if len(tokenize(part)) >= 3 and part != self._normalize(text)]

    def _expand_semantic_aliases(self, text: str) -> list[str]:
        normalized = self._normalize(text)
        if not normalized:
            return []
        lowered = normalized.lower()
        expansions: list[str] = []
        for canonical, aliases in self.semantic_aliases.items():
            canonical_lower = canonical.lower()
            alias_lowers = [alias.lower() for alias in aliases]
            has_canonical = canonical_lower in lowered
            matched_aliases = [alias for alias, alias_lower in zip(aliases, alias_lowers) if alias_lower in lowered]
            if has_canonical:
                expansions.append(f"{normalized} {' '.join(aliases)}".strip())
            elif matched_aliases:
                expansions.append(f"{normalized} {canonical} {' '.join(aliases)}".strip())
        return self._dedupe_texts(expansions)

    def _extract_entities(self, text: str) -> list[str]:
        normalized = self._normalize(text)
        entities: list[str] = []
        entities.extend(NUMBER_ENTITY_PATTERN.findall(normalized))
        entities.extend(LATIN_ENTITY_PATTERN.findall(normalized))
        entities.extend(
            phrase
            for phrase in CHINESE_PHRASE_PATTERN.findall(normalized)
            if phrase not in STOPWORDS and len(phrase) >= 2
        )
        deduped: list[str] = []
        seen: set[str] = set()
        for item in entities:
            cleaned = item.strip()
            if not cleaned:
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            deduped.append(cleaned)
        return deduped

    def _extract_constraints(self, text: str) -> list[str]:
        normalized = self._normalize(text)
        constraints = [match.group(0).strip() for match in CONSTRAINT_PATTERN.finditer(normalized)]
        return self._dedupe_texts(constraints)

    def _build_hyde(
        self,
        *,
        base_query: str,
        root_query: str,
        task_query: str,
        decomposed: list[str],
        entities: list[str],
        constraints: list[str],
        synonym_queries: list[str],
    ) -> str:
        parts = [f"目标问题：{task_query or base_query}。"]
        if root_query and root_query not in {base_query, task_query}:
            parts.append(f"整体研究目标：{root_query}。")
        if decomposed:
            parts.append(f"可能的子问题：{'；'.join(decomposed[:3])}。")
        if entities:
            parts.append(f"关键实体：{', '.join(entities[:6])}。")
        if constraints:
            parts.append(f"约束条件：{', '.join(constraints[:4])}。")
        if synonym_queries:
            parts.append(f"相关主题：{'；'.join(synonym_queries[:2])}。")
        parts.append("相关资料通常会给出定义、关键结论、指标口径、约束条件和执行步骤。")
        hyde_text = "".join(parts).strip()
        return hyde_text if len(tokenize(hyde_text)) >= 8 else ""

    def _dedupe_variants(self, variants: list[QueryVariant]) -> list[QueryVariant]:
        deduped: list[QueryVariant] = []
        seen: set[str] = set()
        for variant in variants:
            normalized = self._normalize(variant.text)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            variant.text = normalized
            deduped.append(variant)
        return deduped

    def _dedupe_texts(self, values: list[str] | Any) -> list[str]:
        deduped: list[str] = []
        seen: set[str] = set()
        for value in values:
            normalized = self._normalize(str(value))
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            deduped.append(normalized)
        return deduped

    def _normalize(self, text: str) -> str:
        return normalize_text(text)
