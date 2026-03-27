from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar

from app.core.schemas import TraceContext


class BaseSkill(ABC):
    """Reusable business capability with a stable execution contract."""

    name: ClassVar[str]

    @abstractmethod
    async def run(
        self,
        inputs: Mapping[str, Any],
        trace_context: TraceContext | None = None,
    ) -> dict[str, Any]:
        """Execute the skill and return structured outputs."""

