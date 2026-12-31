"""Schemas of the option strategies API (migr. 083)."""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from edgewalker_platform.options import OptionContract, OptionSymbolError

MAX_STRATEGY_LEGS = 12
MAX_RATIONALE_LENGTH = 2000

Status = Literal["draft", "open", "closed", "discarded"]


class OptionStrategyLeg(BaseModel):
    model_config = ConfigDict(extra="ignore")

    symbol: str = Field(..., max_length=32, description="Canonical option symbol, e.g. MNQZ6-261218-21500-C")
    side: Literal["buy", "sell"]
    quantity: int = Field(..., ge=1, le=10_000, description="Contracts")
    price: Optional[float] = Field(
        None, gt=0, allow_inf_nan=False, description="Limit premium per unit; null = not set yet",
    )

    @field_validator("symbol")
    @classmethod
    def _canonical(cls, value: str) -> str:
        try:
            return OptionContract.from_symbol(value).symbol
        except OptionSymbolError as exc:
            raise ValueError(f"not a canonical option symbol: {value!r}") from exc


def _clean_name(value: str) -> str:
    value = " ".join(str(value or "").split())
    if not value:
        raise ValueError("name is required")
    return value


def _same_underlying(underlying: str, legs: list[OptionStrategyLeg]) -> None:
    others = sorted({OptionContract.from_symbol(leg.symbol).underlying for leg in legs} - {underlying})
    if others:
        raise ValueError(f"every leg must be an option on {underlying}, got: {', '.join(others)}")


class OptionStrategyCreate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    account_id: int
    underlying: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=120)
    template_id: Optional[str] = Field(None, max_length=64)
    legs: list[OptionStrategyLeg] = Field(..., min_length=1, max_length=MAX_STRATEGY_LEGS)
    rationale: Optional[str] = Field(None, max_length=MAX_RATIONALE_LENGTH)
    source: Literal["user", "agent"] = "user"
    agent_id: Optional[int] = None
    agent_name: Optional[str] = Field(None, max_length=120)
    strategy_id: Optional[int] = None

    @field_validator("underlying")
    @classmethod
    def _upper(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        return _clean_name(value)

    @model_validator(mode="after")
    def _legs_on_the_underlying(self) -> "OptionStrategyCreate":
        _same_underlying(self.underlying, self.legs)
        return self


class OptionStrategyUpdate(BaseModel):
    """Only the fields sent are changed. The underlying and the author never change."""

    model_config = ConfigDict(extra="ignore")

    name: Optional[str] = Field(None, min_length=1, max_length=120)
    template_id: Optional[str] = Field(None, max_length=64)
    legs: Optional[list[OptionStrategyLeg]] = Field(None, min_length=1, max_length=MAX_STRATEGY_LEGS)
    rationale: Optional[str] = Field(None, max_length=MAX_RATIONALE_LENGTH)
    status: Optional[Status] = None

    @field_validator("name")
    @classmethod
    def _name(cls, value: Optional[str]) -> Optional[str]:
        return None if value is None else _clean_name(value)


class OptionStrategyRead(BaseModel):
    id: int
    account_id: int
    underlying: str
    name: str
    template_id: Optional[str] = None
    status: str
    source: str
    agent_id: Optional[int] = None
    agent_name: Optional[str] = None
    strategy_id: Optional[int] = None
    rationale: Optional[str] = None
    legs: list[OptionStrategyLeg]
    created_at: datetime
    updated_at: datetime
