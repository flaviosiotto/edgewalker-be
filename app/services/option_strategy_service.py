"""Option strategies of a user (migr. 083): saved sets of option legs.

Rows belong to an account of the caller; anything of another user is a 404.
"""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import HTTPException, status
from sqlalchemy import func
from sqlmodel import Session, select

from app.models.option_strategy import STATUS_DISCARDED, OptionStrategy
from app.schemas.option_strategy import OptionStrategyCreate, OptionStrategyUpdate, _same_underlying
from app.services.connection_service import get_account

# Strategies an account keeps that are not discarded: a ceiling against a loop, not a product limit.
MAX_ACTIVE_PER_ACCOUNT = 200


def _owned_account(session: Session, account_id: int, user_id: int) -> None:
    if get_account(session, account_id, user_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Account not found")


def get_strategy(session: Session, strategy_id: int, user_id: int) -> OptionStrategy:
    row = session.exec(
        select(OptionStrategy).where(OptionStrategy.id == strategy_id, OptionStrategy.user_id == user_id)
    ).first()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Option strategy not found")
    return row


def list_strategies(
    session: Session,
    user_id: int,
    *,
    account_id: int | None = None,
    underlying: str | None = None,
    statuses: list[str] | None = None,
) -> list[OptionStrategy]:
    """Newest first. Without ``statuses`` the discarded ones are left out."""
    stmt = select(OptionStrategy).where(OptionStrategy.user_id == user_id)
    if account_id is not None:
        stmt = stmt.where(OptionStrategy.account_id == account_id)
    if underlying:
        stmt = stmt.where(OptionStrategy.underlying == underlying.strip().upper())
    if statuses:
        stmt = stmt.where(OptionStrategy.status.in_(statuses))  # type: ignore[attr-defined]
    else:
        stmt = stmt.where(OptionStrategy.status != STATUS_DISCARDED)
    return list(session.exec(stmt.order_by(OptionStrategy.updated_at.desc(), OptionStrategy.id.desc())).all())  # type: ignore[attr-defined,union-attr]


def create_strategy(session: Session, payload: OptionStrategyCreate, user_id: int) -> OptionStrategy:
    _owned_account(session, payload.account_id, user_id)
    active = session.exec(
        select(func.count()).select_from(OptionStrategy).where(
            OptionStrategy.account_id == payload.account_id, OptionStrategy.status != STATUS_DISCARDED,
        )
    ).one()
    if active >= MAX_ACTIVE_PER_ACCOUNT:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"An account keeps at most {MAX_ACTIVE_PER_ACCOUNT} option strategies: discard some first",
        )
    agent = payload.source == "agent"
    row = OptionStrategy(
        user_id=user_id,
        account_id=payload.account_id,
        underlying=payload.underlying,
        name=payload.name,
        template_id=payload.template_id or None,
        source=payload.source,
        # Authorship only makes sense for a proposal of an agent.
        agent_id=payload.agent_id if agent else None,
        agent_name=(payload.agent_name or None) if agent else None,
        strategy_id=payload.strategy_id if agent else None,
        rationale=(payload.rationale or "").strip() or None,
        legs=[leg.model_dump() for leg in payload.legs],
    )
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


def update_strategy(session: Session, strategy_id: int, payload: OptionStrategyUpdate, user_id: int) -> OptionStrategy:
    row = get_strategy(session, strategy_id, user_id)
    changes = payload.model_dump(exclude_unset=True)
    if payload.legs is not None:
        try:
            _same_underlying(row.underlying, payload.legs)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        row.legs = [leg.model_dump() for leg in payload.legs]
    if changes.get("name") is not None:
        row.name = changes["name"]
    if "template_id" in changes:
        row.template_id = changes["template_id"] or None
    if "rationale" in changes:
        row.rationale = (changes["rationale"] or "").strip() or None
    if changes.get("status") is not None:
        row.status = changes["status"]
    row.updated_at = datetime.now(timezone.utc)
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


def delete_strategy(session: Session, strategy_id: int, user_id: int) -> None:
    session.delete(get_strategy(session, strategy_id, user_id))
    session.commit()
