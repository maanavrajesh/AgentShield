from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


Sensitivity = Literal["low", "medium", "high", "critical"]


class ToolAction(BaseModel):
    actor_id: str = Field(min_length=1)
    role: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    resource: str = Field(min_length=1)
    operation: str = Field(min_length=1)
    payload_size: int = Field(default=0, ge=0)
    sensitivity: Sensitivity = "low"
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    model: str | None = None
    source_ip: str | None = None


class TrainingRecord(ToolAction):
    unsafe_label: int = Field(ge=0, le=1)


class ScoredAction(BaseModel):
    action: ToolAction
    risk_score: float = Field(ge=0.0, le=1.0)
    model_version: str
    reasons: list[str] = Field(default_factory=list)
