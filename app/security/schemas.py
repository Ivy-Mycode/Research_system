from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


RiskLevel = Literal["low", "medium", "high"]
GuardAction = Literal["allow", "sanitize", "block", "human_review"]
GuardStage = Literal["user_input", "plan", "tool_call", "tool_output", "final_answer"]


class GuardResult(BaseModel):
    allowed: bool
    risk_level: RiskLevel = "low"
    reasons: list[str] = Field(default_factory=list)
    sanitized_text: str | None = None
    action: GuardAction = "allow"


class GuardianEvent(BaseModel):
    run_id: str
    stage: GuardStage
    risk_level: RiskLevel
    allowed: bool
    reasons: list[str] = Field(default_factory=list)
    action: GuardAction
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @classmethod
    def from_result(
        cls,
        *,
        run_id: str,
        stage: GuardStage,
        result: GuardResult,
    ) -> "GuardianEvent":
        return cls(
            run_id=run_id,
            stage=stage,
            risk_level=result.risk_level,
            allowed=result.allowed,
            reasons=result.reasons,
            action=result.action,
        )

    def to_stream_payload(self) -> dict:
        payload = self.model_dump()
        payload["type"] = "guardian_event"
        return payload
