from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Action(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class MarketSnapshot(BaseModel):
    symbol: str
    last_price: float | None = None
    change_percent: float | None = None
    source: str = "demo"
    raw: dict[str, Any] = Field(default_factory=dict)


class AgentDecision(BaseModel):
    action: Action
    confidence: float = Field(ge=0, le=1)
    rationale: str
    risk_notes: list[str] = Field(default_factory=list)
