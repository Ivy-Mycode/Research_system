import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.knowledge.retrieval_eval import run_retrieval_eval_sync, write_report_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run offline retrieval evaluation.")
    parser.add_argument(
        "--benchmark",
        default=str(PROJECT_ROOT / "benchmarks" / "retrieval" / "benchmark.jsonl"),
        help="Path to benchmark jsonl file.",
    )
    parser.add_argument(
        "--corpus-dir",
        default=str(PROJECT_ROOT / "benchmarks" / "retrieval" / "corpus"),
        help="Directory containing evaluation corpus files.",
    )
    parser.add_argument(
        "--runtime-dir",
        default=str(PROJECT_ROOT / "tmp" / "retrieval_eval_runtime"),
        help="Directory used for temporary KB/vector artifacts.",
    )
    parser.add_argument(
        "--output-md",
        default=str(PROJECT_ROOT / "reports" / "retrieval" / "retrieval_eval.md"),
        help="Markdown report output path.",
    )
    parser.add_argument(
        "--output-json",
        default=str(PROJECT_ROOT / "reports" / "retrieval" / "retrieval_eval.json"),
        help="JSON report output path.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Number of retrieved chunks per query.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_retrieval_eval_sync(
        corpus_dir=args.corpus_dir,
        benchmark_path=args.benchmark,
        runtime_dir=args.runtime_dir,
        top_k=args.top_k,
    )
    write_report_files(
        report=report,
        output_md=args.output_md,
        output_json=args.output_json,
    )
    print(f"markdown report written to: {args.output_md}")
    print(f"json report written to: {args.output_json}")


if __name__ == "__main__":
    main()
