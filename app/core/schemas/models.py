from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    """Standard retrieval result consumed by report generation and UI layers."""

    content: str
    source: str
    score: float = 0.0
    route: str
    timestamp: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class MemoryItem(BaseModel):
    """Portable memory entry.

    The schema is intentionally generic so we can map both lightweight session
    history and future semantic memory / profile memory into a single contract.
    """

    memory_id: str
    memory_type: str
    content: str
    tags: List[str] = Field(default_factory=list)
    source: str
    confidence: float = 1.0
    timestamp: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ReportSection(BaseModel):
    """Structured section for downstream report assembly."""

    title: str
    content: str
    citations: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TraceContext(BaseModel):
    """Lightweight request trace propagated across subsystems."""

    trace_id: str
    session_id: str
    query_id: str
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def new(
        cls,
        session_id: str,
        query_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "TraceContext":
        return cls(
            trace_id=trace_id or uuid4().hex,
            session_id=session_id,
            query_id=query_id or uuid4().hex,
            metadata=metadata or {},
        )

