import asyncio
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.retrievers import DenseRetriever, HybridRetriever, SparseRetriever
from app.core.schemas import TraceContext


TEST_DOCUMENTS = [
    {
        "doc_id": "doc_exact",
        "content": "公司盈利能力改善，盈利能力提升明显，现金流保持稳定。",
        "source": "finance_report",
        "metadata": {"section": "summary"},
    },
    {
        "doc_id": "doc_alias",
        "content": "本季度毛利率持续走高，经营现金净额显著改善。",
        "source": "analysis_note",
        "metadata": {"section": "analysis"},
    },
    {
        "doc_id": "doc_noise",
        "content": "门店数量维持稳定，组织结构未发生重大变化。",
        "source": "other_note",
        "metadata": {"section": "noise"},
    },
]


async def main() -> None:
    query = "盈利能力改善"
    trace_context = TraceContext.new(session_id="script-demo")

    dense = await DenseRetriever(top_k=3).retrieve(
        query=query,
        context={"documents": TEST_DOCUMENTS, "top_k": 3, "debug": True},
        trace_context=trace_context,
    )
    sparse = await SparseRetriever(top_k=3).retrieve(
        query=query,
        context={"documents": TEST_DOCUMENTS, "top_k": 3, "debug": True},
        trace_context=trace_context,
    )
    hybrid = await HybridRetriever(top_k=3).retrieve(
        query=query,
        context={"documents": TEST_DOCUMENTS, "top_k": 3, "debug": True},
        trace_context=trace_context,
    )

    for label, results in [("dense", dense), ("sparse", sparse), ("hybrid", hybrid)]:
        print(f"\n=== {label.upper()} ===")
        print(
            json.dumps(
                [
                    {
                        "doc_id": item.metadata.get("doc_id"),
                        "source": item.source,
                        "score": round(item.score, 4),
                        "route": item.route,
                    }
                    for item in results
                ],
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    asyncio.run(main())
