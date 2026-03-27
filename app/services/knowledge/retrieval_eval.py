from __future__ import annotations

import asyncio
import json
import math
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from app.services.knowledge.query_rewrite import QueryRewriteService
from app.services.knowledge.retrieval_service import KnowledgeRetrievalService
from app.services.knowledge_pipeline import KnowledgeIngestionService


DEFAULT_EVAL_TOP_K = 8


@dataclass(slots=True)
class GoldTarget:
    source_name: str = ""
    section_path: str = ""
    contains: str = ""
    page: int | None = None
    title: str = ""
    relevance: int = 1


@dataclass(slots=True)
class BenchmarkCase:
    case_id: str
    query: str
    gold: list[GoldTarget]
    context: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SystemVariant:
    name: str
    description: str
    service: KnowledgeRetrievalService


@dataclass(slots=True)
class RetrievedRow:
    rank: int
    chunk_id: str
    doc_id: str
    source: str
    title: str
    section_path: str
    score: float
    metadata: dict[str, Any]


@dataclass(slots=True)
class CaseEvaluation:
    case_id: str
    query: str
    tags: list[str]
    system: str
    gold_chunk_ids: list[str]
    predicted_chunk_ids: list[str]
    recall_at_3: float
    recall_at_5: float
    recall_at_8: float
    mrr_at_8: float
    ndcg_at_8: float
    first_relevant_rank: int | None
    results: list[RetrievedRow]


@dataclass(slots=True)
class SystemSummary:
    system: str
    description: str
    recall_at_3: float
    recall_at_5: float
    recall_at_8: float
    mrr_at_8: float
    ndcg_at_8: float
    evaluated_cases: int


@dataclass(slots=True)
class RetrievalEvalReport:
    corpus_dir: str
    benchmark_path: str
    runtime_dir: str
    top_k: int
    chunk_count: int
    systems: list[SystemSummary]
    tag_breakdown: list[dict[str, Any]]
    case_results: list[CaseEvaluation]

    def to_dict(self) -> dict[str, Any]:
        return {
            "corpus_dir": self.corpus_dir,
            "benchmark_path": self.benchmark_path,
            "runtime_dir": self.runtime_dir,
            "top_k": self.top_k,
            "chunk_count": self.chunk_count,
            "systems": [asdict(item) for item in self.systems],
            "tag_breakdown": self.tag_breakdown,
            "case_results": [self._case_to_dict(item) for item in self.case_results],
        }

    def _case_to_dict(self, item: CaseEvaluation) -> dict[str, Any]:
        payload = asdict(item)
        payload["results"] = [asdict(row) for row in item.results]
        return payload


def load_benchmark_cases(path: str | Path) -> list[BenchmarkCase]:
    benchmark_path = Path(path)
    lines = benchmark_path.read_text(encoding="utf-8").splitlines()
    cases: list[BenchmarkCase] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        item = json.loads(line)
        cases.append(
            BenchmarkCase(
                case_id=str(item["id"]),
                query=str(item["query"]),
                context=dict(item.get("context") or {}),
                tags=[str(tag) for tag in item.get("tags") or []],
                gold=[
                    GoldTarget(
                        source_name=str(target.get("source_name", "")),
                        section_path=str(target.get("section_path", "")),
                        contains=str(target.get("contains", "")),
                        page=target.get("page"),
                        title=str(target.get("title", "")),
                        relevance=int(target.get("relevance", 1)),
                    )
                    for target in item.get("gold") or []
                ],
            )
        )
    return cases


def default_system_variants(
    *,
    kb_path: Path,
    vector_db_path: Path,
    top_k: int,
) -> list[SystemVariant]:
    return [
        SystemVariant(
            name="baseline",
            description="Original query only, no query rewrite.",
            service=KnowledgeRetrievalService(
                kb_path=kb_path,
                vector_db_path=vector_db_path,
                final_top_k=top_k,
                vector_top_k=max(20, top_k * 3),
                enable_query_rewrite=False,
                enable_vector=True,
                enable_sparse=True,
                enable_rerank=True,
            ),
        ),
        SystemVariant(
            name="rewrite",
            description="Original query plus synonym/entity/constraint rewrites.",
            service=KnowledgeRetrievalService(
                kb_path=kb_path,
                vector_db_path=vector_db_path,
                final_top_k=top_k,
                vector_top_k=max(20, top_k * 3),
                enable_query_rewrite=True,
                enable_vector=True,
                enable_sparse=True,
                enable_rerank=True,
                query_rewriter=QueryRewriteService(
                    max_variants=8,
                    enable_multi_query=True,
                    enable_decomposition=False,
                    enable_hyde=False,
                ),
            ),
        ),
        SystemVariant(
            name="multi_query",
            description="Rewrite plus decomposition, task queries, and HyDE expansion.",
            service=KnowledgeRetrievalService(
                kb_path=kb_path,
                vector_db_path=vector_db_path,
                final_top_k=top_k,
                vector_top_k=max(20, top_k * 3),
                enable_query_rewrite=True,
                enable_vector=True,
                enable_sparse=True,
                enable_rerank=True,
                query_rewriter=QueryRewriteService(
                    max_variants=8,
                    enable_multi_query=True,
                    enable_decomposition=True,
                    enable_hyde=True,
                ),
            ),
        ),
    ]


async def run_retrieval_eval(
    *,
    corpus_dir: str | Path,
    benchmark_path: str | Path,
    runtime_dir: str | Path,
    top_k: int = DEFAULT_EVAL_TOP_K,
    systems: list[SystemVariant] | None = None,
) -> RetrievalEvalReport:
    corpus_path = Path(corpus_dir)
    benchmark_file = Path(benchmark_path)
    runtime_path = Path(runtime_dir)
    runtime_path.mkdir(parents=True, exist_ok=True)

    kb_path = runtime_path / "knowledge_base.jsonl"
    index_path = runtime_path / "retrieval_index.json"
    manifest_path = runtime_path / "knowledge_manifest.json"
    uploads_dir = runtime_path / "uploads"
    vector_db_path = runtime_path / "knowledge_vectors.sqlite3"
    _prepare_runtime_artifacts(
        kb_path=kb_path,
        index_path=index_path,
        manifest_path=manifest_path,
        uploads_dir=uploads_dir,
        vector_db_path=vector_db_path,
    )

    ingestion = KnowledgeIngestionService(
        kb_path=kb_path,
        index_path=index_path,
        manifest_path=manifest_path,
        uploads_dir=uploads_dir,
        vector_db_path=vector_db_path,
    )
    await _ingest_corpus(ingestion=ingestion, corpus_dir=corpus_path)
    kb_documents = ingestion._load_kb_documents()
    cases = load_benchmark_cases(benchmark_file)
    resolved_gold = resolve_gold_targets(cases=cases, kb_documents=kb_documents)
    active_systems = systems or default_system_variants(kb_path=kb_path, vector_db_path=vector_db_path, top_k=top_k)

    case_results: list[CaseEvaluation] = []
    for system in active_systems:
        for case in cases:
            gold_ids = resolved_gold[case.case_id]
            results = await system.service.retrieve_knowledge_context(
                case.query,
                top_k=top_k,
                context=case.context,
            )
            rows = [
                RetrievedRow(
                    rank=index + 1,
                    chunk_id=item.chunk_id,
                    doc_id=item.doc_id,
                    source=item.source,
                    title=item.title,
                    section_path=item.section_path,
                    score=item.score,
                    metadata=dict(item.metadata),
                )
                for index, item in enumerate(results)
            ]
            predicted_ids = [row.chunk_id for row in rows]
            relevance = {chunk_id: 1 for chunk_id in gold_ids}
            case_results.append(
                CaseEvaluation(
                    case_id=case.case_id,
                    query=case.query,
                    tags=case.tags,
                    system=system.name,
                    gold_chunk_ids=gold_ids,
                    predicted_chunk_ids=predicted_ids,
                    recall_at_3=recall_at_k(predicted_ids, gold_ids, 3),
                    recall_at_5=recall_at_k(predicted_ids, gold_ids, 5),
                    recall_at_8=recall_at_k(predicted_ids, gold_ids, 8),
                    mrr_at_8=mrr_at_k(predicted_ids, gold_ids, 8),
                    ndcg_at_8=ndcg_at_k(predicted_ids, relevance, 8),
                    first_relevant_rank=first_relevant_rank(predicted_ids, gold_ids),
                    results=rows,
                )
            )

    report = RetrievalEvalReport(
        corpus_dir=str(corpus_path),
        benchmark_path=str(benchmark_file),
        runtime_dir=str(runtime_path),
        top_k=top_k,
        chunk_count=len(kb_documents),
        systems=summarize_systems(case_results, active_systems),
        tag_breakdown=summarize_tags(case_results),
        case_results=case_results,
    )
    return report


async def _ingest_corpus(*, ingestion: KnowledgeIngestionService, corpus_dir: Path) -> None:
    files = sorted(path for path in corpus_dir.rglob("*") if path.is_file())
    for file_path in files:
        await ingestion.ingest_bytes(
            filename=file_path.name,
            content=file_path.read_bytes(),
        )


def resolve_gold_targets(
    *,
    cases: list[BenchmarkCase],
    kb_documents: list[dict[str, Any]],
) -> dict[str, list[str]]:
    resolved: dict[str, list[str]] = {}
    for case in cases:
        matches: list[str] = []
        for target in case.gold:
            target_matches = [
                str(document.get("doc_id") or document.get("metadata", {}).get("chunk_id") or "")
                for document in kb_documents
                if _matches_target(document, target)
            ]
            if not target_matches:
                raise ValueError(f"benchmark case {case.case_id} has unresolved gold target: {target}")
            for chunk_id in target_matches:
                if chunk_id not in matches:
                    matches.append(chunk_id)
        resolved[case.case_id] = matches
    return resolved


def _prepare_runtime_artifacts(
    *,
    kb_path: Path,
    index_path: Path,
    manifest_path: Path,
    uploads_dir: Path,
    vector_db_path: Path,
) -> None:
    for file_path in (kb_path, index_path, manifest_path, vector_db_path):
        if file_path.exists():
            file_path.unlink()
    if uploads_dir.exists():
        shutil.rmtree(uploads_dir)


def _matches_target(document: dict[str, Any], target: GoldTarget) -> bool:
    metadata = dict(document.get("metadata") or {})
    content = str(document.get("content", ""))
    source_name = str(metadata.get("source_name", ""))
    section_path = str(metadata.get("section_path", ""))
    title = str(metadata.get("title", ""))
    page = metadata.get("page")

    if target.source_name and target.source_name != source_name:
        return False
    if target.section_path and target.section_path != section_path:
        return False
    if target.title and target.title != title:
        return False
    if target.page is not None and target.page != page:
        return False
    if target.contains and target.contains not in content:
        return False
    return True


def recall_at_k(predicted_ids: list[str], gold_ids: list[str], k: int) -> float:
    if not gold_ids:
        return 0.0
    top_ids = set(predicted_ids[:k])
    hits = sum(1 for chunk_id in gold_ids if chunk_id in top_ids)
    return hits / len(gold_ids)


def mrr_at_k(predicted_ids: list[str], gold_ids: list[str], k: int) -> float:
    gold_set = set(gold_ids)
    for index, chunk_id in enumerate(predicted_ids[:k], start=1):
        if chunk_id in gold_set:
            return 1.0 / index
    return 0.0


def first_relevant_rank(predicted_ids: list[str], gold_ids: list[str]) -> int | None:
    gold_set = set(gold_ids)
    for index, chunk_id in enumerate(predicted_ids, start=1):
        if chunk_id in gold_set:
            return index
    return None


def ndcg_at_k(predicted_ids: list[str], relevance: dict[str, int], k: int) -> float:
    dcg = 0.0
    for index, chunk_id in enumerate(predicted_ids[:k], start=1):
        rel = max(0, int(relevance.get(chunk_id, 0)))
        if rel <= 0:
            continue
        dcg += (2**rel - 1) / _log2(index + 1)

    ideal_rels = sorted((max(0, int(value)) for value in relevance.values()), reverse=True)[:k]
    idcg = 0.0
    for index, rel in enumerate(ideal_rels, start=1):
        if rel <= 0:
            continue
        idcg += (2**rel - 1) / _log2(index + 1)
    if idcg <= 0:
        return 0.0
    return dcg / idcg


def _log2(value: int) -> float:
    return value.bit_length() - 1 if value > 0 and value & (value - 1) == 0 else math.log2(value)


def summarize_systems(case_results: list[CaseEvaluation], systems: list[SystemVariant]) -> list[SystemSummary]:
    summaries: list[SystemSummary] = []
    for system in systems:
        items = [row for row in case_results if row.system == system.name]
        summaries.append(
            SystemSummary(
                system=system.name,
                description=system.description,
                recall_at_3=_average(row.recall_at_3 for row in items),
                recall_at_5=_average(row.recall_at_5 for row in items),
                recall_at_8=_average(row.recall_at_8 for row in items),
                mrr_at_8=_average(row.mrr_at_8 for row in items),
                ndcg_at_8=_average(row.ndcg_at_8 for row in items),
                evaluated_cases=len(items),
            )
        )
    return summaries


def summarize_tags(case_results: list[CaseEvaluation]) -> list[dict[str, Any]]:
    tag_names = sorted({tag for row in case_results for tag in row.tags})
    breakdown: list[dict[str, Any]] = []
    for tag in tag_names:
        tagged = [row for row in case_results if tag in row.tags]
        for system_name in sorted({row.system for row in tagged}):
            rows = [row for row in tagged if row.system == system_name]
            breakdown.append(
                {
                    "tag": tag,
                    "system": system_name,
                    "cases": len(rows),
                    "recall_at_8": _average(row.recall_at_8 for row in rows),
                    "mrr_at_8": _average(row.mrr_at_8 for row in rows),
                    "ndcg_at_8": _average(row.ndcg_at_8 for row in rows),
                }
            )
    return breakdown


def render_markdown_report(report: RetrievalEvalReport) -> str:
    lines = [
        "# Retrieval Eval Report",
        "",
        "## Setup",
        f"- Corpus: `{report.corpus_dir}`",
        f"- Benchmark: `{report.benchmark_path}`",
        f"- Runtime Dir: `{report.runtime_dir}`",
        f"- Top K: `{report.top_k}`",
        f"- Indexed Chunks: `{report.chunk_count}`",
        "",
        "## Overall Metrics",
        "| System | Recall@3 | Recall@5 | Recall@8 | MRR@8 | nDCG@8 | Cases |",
        "|--------|----------|----------|----------|-------|--------|-------|",
    ]
    for item in report.systems:
        lines.append(
            f"| {item.system} | {item.recall_at_3:.4f} | {item.recall_at_5:.4f} | "
            f"{item.recall_at_8:.4f} | {item.mrr_at_8:.4f} | {item.ndcg_at_8:.4f} | {item.evaluated_cases} |"
        )

    lines.extend(
        [
            "",
            "## Breakdown By Tag",
            "| Tag | System | Cases | Recall@8 | MRR@8 | nDCG@8 |",
            "|-----|--------|-------|----------|-------|--------|",
        ]
    )
    for row in report.tag_breakdown:
        lines.append(
            f"| {row['tag']} | {row['system']} | {row['cases']} | {row['recall_at_8']:.4f} | "
            f"{row['mrr_at_8']:.4f} | {row['ndcg_at_8']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Query-Level Diff",
            "| Case | Tags | Baseline Rank | Rewrite Rank | Multi Rank |",
            "|------|------|---------------|--------------|------------|",
        ]
    )
    diff_rows = _build_diff_rows(report.case_results)
    for row in diff_rows:
        lines.append(
            f"| {row['case_id']} | {row['tags']} | {row['baseline']} | {row['rewrite']} | {row['multi_query']} |"
        )

    lines.extend(["", "## Failure Cases"])
    failures = _build_failure_rows(report.case_results)
    if not failures:
        lines.append("- None")
    else:
        for item in failures:
            lines.append(
                f"- `{item['case_id']}` `{item['system']}` missed all gold chunks for query: {item['query']}"
            )

    return "\n".join(lines) + "\n"


def write_report_files(
    *,
    report: RetrievalEvalReport,
    output_md: str | Path,
    output_json: str | Path,
) -> None:
    output_md_path = Path(output_md)
    output_json_path = Path(output_json)
    output_md_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_md_path.write_text(render_markdown_report(report), encoding="utf-8")
    output_json_path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def _average(values: Any) -> float:
    items = list(values)
    if not items:
        return 0.0
    return mean(items)


def _build_diff_rows(case_results: list[CaseEvaluation]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, CaseEvaluation]] = {}
    for row in case_results:
        grouped.setdefault(row.case_id, {})[row.system] = row

    rows: list[dict[str, Any]] = []
    for case_id in sorted(grouped):
        case_group = grouped[case_id]
        sample = next(iter(case_group.values()))
        rows.append(
            {
                "case_id": case_id,
                "tags": ", ".join(sample.tags),
                "baseline": _format_rank(case_group.get("baseline")),
                "rewrite": _format_rank(case_group.get("rewrite")),
                "multi_query": _format_rank(case_group.get("multi_query")),
            }
        )
    return rows


def _build_failure_rows(case_results: list[CaseEvaluation]) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    for row in case_results:
        if row.first_relevant_rank is None:
            failures.append(
                {
                    "case_id": row.case_id,
                    "system": row.system,
                    "query": row.query,
                }
            )
    return failures


def _format_rank(row: CaseEvaluation | None) -> str:
    if row is None or row.first_relevant_rank is None:
        return "miss"
    return str(row.first_relevant_rank)


def run_retrieval_eval_sync(**kwargs: Any) -> RetrievalEvalReport:
    return asyncio.run(run_retrieval_eval(**kwargs))
