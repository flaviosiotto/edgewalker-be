"""Option strategies API (migr. 083): saved sets of option legs on one
underlying, written by the trader's builder and by the agents alike. Nothing
here sends an order."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query, Response, status
from sqlmodel import Session

from app.db.database import get_session
from app.models.user import User
from app.schemas.option_strategy import OptionStrategyCreate, OptionStrategyRead, OptionStrategyUpdate, Status
from app.services import option_strategy_service as service
from app.utils.auth_utils import get_current_active_user

router = APIRouter(prefix="/option-strategies", tags=["Option strategies"])


def _read(row) -> OptionStrategyRead:
    return OptionStrategyRead.model_validate(row, from_attributes=True)


@router.get("/", response_model=list[OptionStrategyRead])
def list_option_strategies_endpoint(
    account_id: Optional[int] = None,
    underlying: Optional[str] = None,
    status_in: Optional[list[Status]] = Query(None, alias="status", description="Default: every status but discarded"),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """The caller's option strategies, newest first."""
    rows = service.list_strategies(
        session, current_user.id, account_id=account_id, underlying=underlying, statuses=list(status_in) if status_in else None,
    )
    return [_read(row) for row in rows]


@router.post("/", response_model=OptionStrategyRead, status_code=status.HTTP_201_CREATED)
def create_option_strategy_endpoint(
    payload: OptionStrategyCreate,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Save a set of legs as a draft. 404: the account is not the caller's;
    422: a leg is not a canonical option symbol on ``underlying``."""
    return _read(service.create_strategy(session, payload, current_user.id))


@router.get("/{strategy_id}", response_model=OptionStrategyRead)
def get_option_strategy_endpoint(
    strategy_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    return _read(service.get_strategy(session, strategy_id, current_user.id))


@router.patch("/{strategy_id}", response_model=OptionStrategyRead)
def update_option_strategy_endpoint(
    strategy_id: int,
    payload: OptionStrategyUpdate,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Change name, legs, rationale or status; only the fields sent change."""
    return _read(service.update_strategy(session, strategy_id, payload, current_user.id))


@router.delete("/{strategy_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_option_strategy_endpoint(
    strategy_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    service.delete_strategy(session, strategy_id, current_user.id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
