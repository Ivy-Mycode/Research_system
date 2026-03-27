"""Retriever abstractions and compatibility implementations."""

from app.core.retrievers.base import BaseRetriever
from app.core.retrievers.dense import DenseRetriever
from app.core.retrievers.hybrid import HybridRetriever
from app.core.retrievers.legacy import LegacyRetriever
from app.core.retrievers.sparse import SparseRetriever

__all__ = [
    "BaseRetriever",
    "DenseRetriever",
    "HybridRetriever",
    "LegacyRetriever",
    "SparseRetriever",
]
