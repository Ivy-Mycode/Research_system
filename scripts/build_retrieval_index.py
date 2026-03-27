import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.retrievers.indexer import build_index


if __name__ == "__main__":
    output = build_index()
    print(f"retrieval index written to: {output}")
