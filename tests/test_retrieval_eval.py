from pathlib import Path

import pytest

from app.services.knowledge.retrieval_eval import (
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    render_markdown_report,
    run_retrieval_eval,
    write_report_files,
)


def test_retrieval_eval_metrics():
    predicted = ["a", "b", "c", "d"]
    gold = ["c", "d"]

    assert recall_at_k(predicted, gold, 2) == 0.0
    assert recall_at_k(predicted, gold, 4) == 1.0
    assert mrr_at_k(predicted, gold, 4) == pytest.approx(1 / 3)
    assert ndcg_at_k(predicted, {"c": 1, "d": 1}, 4) > 0


@pytest.mark.asyncio
async def test_run_retrieval_eval_end_to_end(tmp_path: Path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir(parents=True)
    (corpus_dir / "memory.md").write_text(
        """
# Memory Design

## Structured Memory
Structured memory stores durable user facts such as email and stock code.

## Retrieval Context
Retrieved memories and knowledge evidence are injected into the prompt.
""".strip(),
        encoding="utf-8",
    )
    (corpus_dir / "rag.md").write_text(
        """
# RAG Upgrade

## Query Rewrite
Query rewrite expands the original query with synonyms and constraints.
""".strip(),
        encoding="utf-8",
    )

    benchmark_path = tmp_path / "benchmark.jsonl"
    benchmark_path.write_text(
        "\n".join(
            [
                '{"id":"case_1","query":"durable user facts","gold":[{"source_name":"memory.md","section_path":"Memory Design > Structured Memory","contains":"durable user facts"}],"tags":["memory","rewrite"]}',
                '{"id":"case_2","query":"query rewrite","gold":[{"source_name":"rag.md","section_path":"RAG Upgrade > Query Rewrite","contains":"synonyms and constraints"}],"tags":["rag"]}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = await run_retrieval_eval(
        corpus_dir=corpus_dir,
        benchmark_path=benchmark_path,
        runtime_dir=tmp_path / "runtime",
        top_k=4,
    )

    markdown = render_markdown_report(report)
    assert report.systems
    assert any(item.system == "baseline" for item in report.systems)
    assert any(row.case_id == "case_1" for row in report.case_results)
    assert "Overall Metrics" in markdown

    output_md = tmp_path / "reports" / "eval.md"
    output_json = tmp_path / "reports" / "eval.json"
    write_report_files(report=report, output_md=output_md, output_json=output_json)
    assert output_md.exists()
    assert output_json.exists()
