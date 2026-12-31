"""Option strategies (migr. 083): a set of option legs on one underlying,
kept as one object.

The same rows are read and written by the Options page and by the agents: a
proposal of an agent shows up in the trader's builder, a strategy the trader
saves is visible to the agent. Nothing here sends an order.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, SQLModel

STATUS_DRAFT = "draft"
STATUS_OPEN = "open"
STATUS_CLOSED = "closed"
STATUS_DISCARDED = "discarded"
STATUSES = (STATUS_DRAFT, STATUS_OPEN, STATUS_CLOSED, STATUS_DISCARDED)

SOURCE_USER = "user"
SOURCE_AGENT = "agent"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class OptionStrategy(SQLModel, table=True):
    __tablename__ = "option_strategies"

    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(
        sa_column=Column(Integer, ForeignKey("user.id", ondelete="CASCADE"), nullable=False, index=True)
    )
    account_id: int = Field(
        sa_column=Column(Integer, ForeignKey("accounts.id", ondelete="CASCADE"), nullable=False, index=True)
    )
    underlying: str = Field(sa_column=Column(String(64), nullable=False))
    name: str = Field(sa_column=Column(String(120), nullable=False))
    #: id of the named strategy it started from (kit catalogue), when any
    template_id: Optional[str] = Field(default=None, sa_column=Column(String(64), nullable=True))
    status: str = Field(default=STATUS_DRAFT, sa_column=Column(String(16), nullable=False, server_default=STATUS_DRAFT))
    source: str = Field(default=SOURCE_USER, sa_column=Column(String(16), nullable=False, server_default=SOURCE_USER))
    #: which agent proposed it and from which strategy chat; no foreign key, the row outlives them
    agent_id: Optional[int] = Field(default=None, sa_column=Column(Integer, nullable=True))
    agent_name: Optional[str] = Field(default=None, sa_column=Column(String(120), nullable=True))
    strategy_id: Optional[int] = Field(default=None, sa_column=Column(Integer, nullable=True))
    rationale: Optional[str] = Field(default=None, sa_column=Column(Text, nullable=True))
    #: ``[{symbol, side, quantity, price}]``
    legs: Any = Field(default_factory=list, sa_column=Column(JSONB, nullable=False))
    created_at: datetime = Field(default_factory=_utcnow, sa_column=Column(DateTime(timezone=True), nullable=False))
    updated_at: datetime = Field(default_factory=_utcnow, sa_column=Column(DateTime(timezone=True), nullable=False))
