from collections.abc import Mapping
from typing import Any, ClassVar

from app.core.schemas import TraceContext
from app.core.skills.base import BaseSkill
from app.core.tracing import trace_async_operation, truncate_for_log


class PassthroughSkill(BaseSkill):
    """Placeholder skill used to keep the new skill interface wired in.

    The implementation simply echoes inputs in a structured way, which is
    enough for smoke tests and future registry-based orchestration.
    """

    name: ClassVar[str] = "passthrough"

    async def run(
        self,
        inputs: Mapping[str, Any],
        trace_context: TraceContext | None = None,
    ) -> dict[str, Any]:
        async def _execute() -> dict[str, Any]:
            return {
                "skill_name": self.name,
                "handled": False,
                "inputs": dict(inputs),
            }

        return await trace_async_operation(
            component_name=f"skill.{self.name}",
            trace_context=trace_context,
            input_summary=f"inputs={truncate_for_log(inputs)}",
            operation=_execute(),
        )

