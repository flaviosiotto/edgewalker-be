"""
Live Trading API Endpoints.

Manages live strategy execution via Docker containers.
Includes endpoints for orders, trades, positions, and reconciliation.
"""
from __future__ import annotations

import logging
import os
from datetime import date, datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlmodel import Session, select

from app.db.database import get_session
from app.core.actor import current_actor_dict
from app.core.config import settings
from app.models.agent import Agent, Chat
from app.services.agent_service import require_hosted_agent
from app.models.connection import Account, Connection
from app.models.live_trading import LiveFill, LivePosition, PositionStatus
from app.models.strategy import LiveStatus, Strategy, StrategyLive
from app.models.user import User
from app.schemas.chat import ChatRead
from app.schemas.strategy import ChartDrawingsPatch, ChartDrawingsRead, ChartDrawingsUpdate
from app.schemas.live_strategy import (
    LiveDashboardOverviewRead,
    LivePerformanceSummary,
    LiveStrategyControlResponse,
    LiveStrategyCreate,
    LiveStrategyDetailRead,
    LiveStrategyStartResponse,
    LiveStrategyStopResponse,
    LiveStrategySummaryRead,
)
from app.schemas.live_trading import (
    LiveAlertCreate,
    LiveAlertRead,
    LiveAlertUpdate,
    LiveOrderRead,
    LiveOrderUpdate,
    LivePositionRead,
    LiveFillRead,
    ReconciliationReport,
)
import redis as _redis

import httpx

from app.services.live_runner_service import CONTAINER_PREFIX as LIVE_RUNNER_CONTAINER_PREFIX, live_runner_service
from app.services.agent_webhook import agent_webhook_url
from app.services.entitlement_service import assert_within
from app.services.limits import LimitKey
from app.services.performance_service import compute_live_performance
from app.schemas.performance import PerformanceStats
from app.services.live_summary_service import (
    build_live_summary_payload as _build_live_summary_payload,
    compute_live_performance_summary as _compute_live_performance_summary,
    derive_sync_state as _derive_sync_state,
    load_container_info_for_live as _load_container_info_for_live,
    serialize_live_summary_from_payload as _serialize_live_summary_from_payload,
)
from app.services.live_trading_service import (
    get_live_dashboard_overview,
    get_live_order,
    list_active_orders,
    list_live_orders,
    list_live_fills,
    list_positions,
    list_strategy_orders,
    list_strategy_fills,
    reconcile_on_startup,
    validate_account_for_live,
)
from app.services.live_alert_service import (
    create_live_alert,
    delete_live_alert,
    get_live_alert,
    list_live_alerts,
    update_live_alert,
)
from app.services.gateway_client import GatewayClient, GatewayError, GatewayRejectedError
from app.services import playbook_service
from app.services.strategy_service import get_strategy
from app.services.strategy_service import (
    post_manager_message,
    get_or_create_live_chat,
    get_or_create_live_session_chat,
    list_live_session_chats,
    resolve_strategy_manager_agent_id,
    _strip_rule_chat_ids,
)
from app.services.indicator_ref_service import inject_user_indicator_refs
from app.utils.auth_utils import (
    AuthPrincipal,
    create_user_delegated_token,
    get_current_active_or_consultative_user,
    get_current_active_or_runner_user,
    get_current_active_user,
    get_current_admin_user,
    get_current_runner_principal,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/live", tags=["Live Trading"])

# Redis connection for config-live cleanup on stop
_REDIS_HOST = os.getenv("REDIS_HOST", "redis")
_REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
_CHECKPOINT_LIMIT = 100
_DEFAULT_AGENT_RUNNER_SCOPES = [
    "runner:read",
    "runner:orders:write",
    "runner:alerts:write",
    "runner:decision:write",
]
_DEFAULT_AGENT_CONSULTATIVE_SCOPES = [
    "accounts:read",
    "account_orders:read",
]


def _clear_live_config(
    symbol: str,
    connection_id: int | str,
) -> None:
    """Delete the ``config-live:subscribe`` Hash (safety net on stop).

    The strategy-runner writes and manages this Hash during its
    lifecycle.  On stop the backend deletes it as a safety net in case
    the runner was killed before it could clean up.
    """
    import json as _json

    key = f"config-live:subscribe:{symbol.upper()}:{connection_id}"
    r = _redis.Redis(host=_REDIS_HOST, port=_REDIS_PORT, decode_responses=True)
    try:
        r.delete(key)
        r.publish(
            "subscribe:changed",
            _json.dumps({"symbol": symbol.upper(), "connection_id": str(connection_id)}),
        )
        logger.info(
            "Deleted config-live Hash for %s conn=%s (safety net)",
            symbol, connection_id,
        )
    finally:
        r.close()


# ─── REQUEST/RESPONSE MODELS ───


class LiveStartRequest(BaseModel):
    """Request to start a live strategy."""
    symbol: str
    timeframe: str = "5s"  # Bar aggregation interval
    eval_in_progress: bool = True  # Evaluate rules on in-progress bars
    debug_rules: bool = False  # Log per-condition evaluation detail
    # Ignored: the trading account is bound to the strategy at creation.
    account_id: int | None = None


class LiveStartResponse(BaseModel):
    """Response after starting a live strategy."""
    status: str
    container_id: str | None = None
    container_name: str | None = None
    symbol: str | None = None
    timeframe: str | None = None
    message: str | None = None


class LiveStatusResponse(BaseModel):
    """Status of a live strategy runner."""
    # Database state
    live_id: int | None = None
    live_status: str
    symbol: str | None = None
    timeframe: str | None = None
    started_at: str | None = None
    stopped_at: str | None = None
    error_message: str | None = None
    metrics: dict | None = None
    # Container state
    container_status: str | None = None
    container_id: str | None = None
    container_name: str | None = None
    container_health: str | None = None
    strategy_id: int | None = None


class LiveStopResponse(BaseModel):
    """Response after stopping a live strategy."""
    status: str
    message: str | None = None


class LiveLogsResponse(BaseModel):
    """Container logs response."""
    logs: str
    strategy_id: int


class RunningStrategyInfo(BaseModel):
    """Info about a running strategy."""
    container_id: str
    container_name: str
    strategy_id: str | None = None
    symbol: str | None = None
    status: str


class LayoutConfigUpdate(BaseModel):
    """Schema for updating the layout_config field."""
    layout_config: dict[str, Any]


class LiveLayoutResponse(BaseModel):
    """Response after updating live session layout."""
    live_id: int
    layout_config: dict[str, Any] | None = None


# ─── HELPERS ───


def _get_strategy_or_404(session: Session, strategy_id: int, user_id: int | None = None):
    """Fetch strategy or raise 404."""
    strategy = get_strategy(session, strategy_id, user_id)
    if not strategy:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Strategy {strategy_id} not found",
        )
    return strategy


def _get_current_live(strategy) -> StrategyLive | None:
    """Get the current (active or latest) StrategyLive session."""
    return strategy.live


def _require_current_live(strategy) -> StrategyLive:
    """Get the current StrategyLive or raise 404."""
    sl = _get_current_live(strategy)
    if sl is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No live session found for strategy {strategy.id}",
        )
    return sl


def _get_live_or_404(session: Session, live_id: int, user_id: int | None = None) -> StrategyLive:
    """Fetch a StrategyLive by ID or raise 404."""
    sl = session.get(StrategyLive, live_id)
    if sl is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Live session {live_id} not found",
        )
    if user_id is not None:
        _ = get_strategy(session, sl.strategy_id, user_id)
    return sl


def _append_live_checkpoint(
    session: Session,
    live_id: int,
    *,
    source: str,
    kind: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> None:
    """Persist a lightweight debug checkpoint on the live session."""
    sl = session.get(StrategyLive, live_id)
    if sl is None:
        return

    metrics = sl.metrics if isinstance(sl.metrics, dict) else {}
    checkpoints = metrics.get("debug_checkpoints")
    if not isinstance(checkpoints, list):
        checkpoints = []

    checkpoints.append({
        "ts": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "kind": kind,
        "message": message,
        "details": details or {},
    })
    metrics["debug_checkpoints"] = checkpoints[-_CHECKPOINT_LIMIT:]

    sl.metrics = metrics
    sl.updated_at = datetime.now(timezone.utc)
    session.add(sl)
    session.commit()


def _get_live_checkpoints(sl: StrategyLive, limit: int = 100) -> list[dict[str, Any]]:
    metrics = sl.metrics if isinstance(sl.metrics, dict) else {}
    checkpoints = metrics.get("debug_checkpoints")
    if not isinstance(checkpoints, list):
        return []
    return checkpoints[-limit:]


def _mark_live_error(session: Session, live_id: int, message: str) -> None:
    sl = session.get(StrategyLive, live_id)
    if sl is None:
        return
    sl.status = LiveStatus.ERROR.value
    sl.error_message = message
    sl.updated_at = datetime.now(timezone.utc)
    session.add(sl)
    session.commit()


def _mark_latest_starting_live_error(session: Session, strategy_id: int, user_id: int, message: str) -> None:
    """After a failed start: the newest `starting` row of the strategy gets the
    cause. Best effort: the session may be in a failed state."""
    try:
        session.rollback()
        sl = session.exec(
            select(StrategyLive)
            .join(Strategy, Strategy.id == StrategyLive.strategy_id)
            .where(StrategyLive.strategy_id == strategy_id, Strategy.user_id == user_id,
                   StrategyLive.status == LiveStatus.STARTING.value,
                   # the row of THIS request, not an older one left behind
                   StrategyLive.created_at >= datetime.now(timezone.utc) - timedelta(minutes=15))
            .order_by(StrategyLive.id.desc())
        ).first()
        if sl is not None and sl.id is not None:
            _mark_live_error(session, sl.id, message[:2000])
    except Exception:  # noqa: BLE001
        logger.warning("could not persist the start failure of strategy %s", strategy_id, exc_info=True)


def _parse_account_ids(account_ids: str | None) -> list[int] | None:
    if account_ids is None:
        return None

    raw_values = [value.strip() for value in account_ids.split(",") if value.strip()]
    if not raw_values:
        return None

    try:
        parsed = [int(value) for value in raw_values]
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="account_ids must be a comma-separated list of integers",
        ) from exc

    deduped: list[int] = []
    seen: set[int] = set()
    for value in parsed:
        if value not in seen:
            deduped.append(value)
            seen.add(value)
    return deduped


def _serialize_live_summary(session: Session, sl: StrategyLive) -> LiveStrategySummaryRead:
    payload = _build_live_summary_payload(session, sl)
    return _serialize_live_summary_from_payload(sl, payload)


def _serialize_live_detail(session: Session, sl: StrategyLive) -> LiveStrategyDetailRead:
    summary = _serialize_live_summary(session, sl)
    return LiveStrategyDetailRead(
        **summary.model_dump(),
        chat_id=sl.chat_id,
        manager_agent_id=sl.manager_agent_id,
        definition=sl.definition,
        metrics=sl.metrics if isinstance(sl.metrics, dict) else None,
        layout_config=sl.layout_config if isinstance(sl.layout_config, dict) else None,
    )


def _design_layout_for_live(layout: Any) -> dict[str, Any] | None:
    """Design layout snapshot a new live session starts from.

    Everything is inherited except the date range: a window picked while
    designing would pin the live chart to the past.
    """
    if not isinstance(layout, dict):
        return None
    inherited = {k: v for k, v in layout.items() if k != "timeRange"}
    chart_settings = inherited.get("chartSettings")
    if isinstance(chart_settings, dict) and isinstance(chart_settings.get("trading"), dict):
        trading = {k: v for k, v in chart_settings["trading"].items() if k != "dateRange"}
        inherited["chartSettings"] = {**chart_settings, "trading": trading}
    return inherited


async def _start_live_instance_internal(
    session: Session,
    *,
    strategy_id: int,
    symbol: str,
    timeframe: str,
    eval_in_progress: bool,
    debug_rules: bool,
    user_id: int,
    user_email: str | None,
    legacy_strategy_route: bool = False,
    manager_agent_id: int | None = None,
    playbook: str | int | None = "current",
) -> tuple[StrategyLive, dict[str, Any]]:
    strategy = _get_strategy_or_404(session, strategy_id, user_id)
    # Lessons the session executes with: the output of ONE backtest, frozen.
    playbook_backtest_id = playbook_service.resolve_live_playbook(session, strategy, playbook)

    # Plan limit on concurrent live sessions (row lock on the subscription so
    # two simultaneous starts cannot both pass with a cap of 1).
    assert_within(session, user_id, LimitKey.LIVE_CONCURRENT_MAX, lock=True)

    # Manager agent per-sessione: esplicito dal payload di start, altrimenti
    # il manager della strategia. L'agent esplicito deve appartenere all'utente.
    resolved_manager_agent_id = (
        manager_agent_id if manager_agent_id is not None else strategy.manager_agent_id
    )
    if manager_agent_id is not None:
        owned_agent = session.get(Agent, manager_agent_id)
        if owned_agent is None or owned_agent.user_id != user_id:
            raise ValueError(f"Agent {manager_agent_id} not found")
    if resolved_manager_agent_id is not None:
        # v1 of the agent bridge (D1): only a hosted agent manages a live.
        manager = session.get(Agent, resolved_manager_agent_id)
        if manager is not None:
            require_hosted_agent(manager, role="manager of a live session")

    # The trading account is a property of the strategy (bound at creation):
    # live sessions inherit it, they never choose it.
    account_id = strategy.account_id
    account, connection = validate_account_for_live(session, account_id, user_id)
    account_config = {
        **(connection.config or {}),
        "account_id": account.account_id,
        "db_account_id": account.id,
        "connection_id": connection.id,
        "connection_name": connection.name,
    }
    broker_type = connection.broker_type

    sl = StrategyLive(
        strategy_id=strategy_id,
        manager_agent_id=resolved_manager_agent_id,
        started_by=current_actor_dict(),
        status=LiveStatus.STARTING.value,
        symbol=symbol,
        timeframe=timeframe,
        account_id=account_id,
        connection_id=connection.id,
        playbook_backtest_id=playbook_backtest_id,
        # Snapshot with user-defined indicators pinned to their current valid
        # version (params.ew_hash) — the aggregator resolves them by hash.
        definition=inject_user_indicator_refs(
            _strip_rule_chat_ids(strategy.definition), user_id
        ),
        # The live chart starts from the design's chart preferences
        # (timezone, extended hours, labels, countdown, pane sizes…).
        layout_config=_design_layout_for_live(strategy.layout_config),
    )
    session.add(sl)
    session.commit()
    session.refresh(sl)

    # Each live session owns a fresh confined chat (chat.live_id -> sl.id).
    live_chat = get_or_create_live_session_chat(session, sl, user_id)

    _append_live_checkpoint(
        session,
        sl.id,
        source="backend",
        kind="live_session_created",
        message="Live session created before broker-aware reconciliation.",
        details={
            "strategy_id": strategy_id,
            "strategy_live_id": sl.id,
            "symbol": symbol,
            "timeframe": timeframe,
            "connection_id": connection.id,
            "account_id": account_id,
            "broker_type": broker_type,
        },
    )

    broker_orders, broker_positions = await _fetch_broker_snapshot(
        connection_id=connection.id,
        broker_type=broker_type,
        broker_account_id=account.account_id,
    )

    _append_live_checkpoint(
        session,
        sl.id,
        source="backend",
        kind="broker_snapshot_fetched",
        message="Fetched broker snapshot through the common gateway before start.",
        details={
            "connection_id": connection.id,
            "broker_type": broker_type,
            "broker_account_id": account.account_id,
            "orders_count": len(broker_orders),
            "positions_count": len(broker_positions),
        },
    )

    if settings.LIVE_RECONCILIATION_ENABLED:
        recon_report = reconcile_on_startup(
            session,
            strategy_live_id=sl.id,
            account_id=account_id,
            broker_orders=broker_orders,
            broker_positions=broker_positions,
        )
        _append_live_checkpoint(
            session,
            sl.id,
            source="backend",
            kind="pre_start_reconciliation",
            message="Completed broker-aware reconciliation before runner start.",
            details={
                "items_count": len(recon_report.items),
                "summary": recon_report.summary,
                "issues": [item.issue for item in recon_report.items[:20]],
            },
        )
    else:
        _append_live_checkpoint(
            session,
            sl.id,
            source="backend",
            kind="pre_start_reconciliation_skipped",
            message="Skipped backend reconciliation; runner will bootstrap broker state non-destructively from gateway sync.",
            details={
                "orders_count": len(broker_orders),
                "positions_count": len(broker_positions),
                "live_reconciliation_enabled": settings.LIVE_RECONCILIATION_ENABLED,
            },
        )

    manager_chat_session_id: str | None = live_chat.n8n_session_id
    runner_auth_token = create_user_delegated_token(
        session,
        user_id=user_id,
        audience=settings.RUNNER_TOKEN_AUDIENCE,
        purpose="runner_backend",
        extra_claims={"strategy_id": strategy_id, "live_id": sl.id},
        no_expiry=True,
    )
    manager_webhook_auth_token: str | None = None
    if sl.manager_agent_id:
        manager_agent = session.get(Agent, sl.manager_agent_id)
        if manager_agent:
            # The webhook URL is AGENT_WEBHOOK_URL (agent-svc) in the runner
            # env; only the auth token — which the runner cannot mint — is
            # minted here.
            manager_webhook_auth_token = create_user_delegated_token(
                session,
                user_id=user_id,
                audience=settings.N8N_TOKEN_AUDIENCE,
                purpose="n8n_runner_webhook",
                extra_claims={
                    "agent_id": manager_agent.id_agent,
                    "chat_id": live_chat.id,
                    "strategy_id": strategy_id,
                    "live_id": sl.id,
                },
                no_expiry=True,
            )

    result = live_runner_service.start_live_instance(
        live_id=sl.id,
        strategy_id=strategy_id,
        strategy_config=sl.definition,
        symbol=symbol,
        timeframe=timeframe,
        eval_in_progress=eval_in_progress,
        debug_rules=debug_rules,
        account_config=account_config,
        broker_type=broker_type,
        backend_auth_token=runner_auth_token,
        manager_webhook_auth_token=manager_webhook_auth_token,
        manager_chat_session_id=manager_chat_session_id,
        strategy_live_id=sl.id,
        legacy_strategy_route=legacy_strategy_route,
        owner_user_id=user_id,
        owner_user_email=user_email,
    )

    sl.status = LiveStatus.RUNNING.value
    sl.container_id = result.get("container_id")
    sl.started_at = datetime.now(timezone.utc)
    sl.error_message = None
    session.add(sl)
    session.commit()
    session.refresh(sl)

    _append_live_checkpoint(
        session,
        sl.id,
        source="backend",
        kind="runner_start_requested",
        message="Runner container started after broker-aware reconciliation.",
        details={
            "container_id": result.get("container_id"),
            "container_name": result.get("container_name"),
            "legacy_strategy_route": legacy_strategy_route,
        },
    )

    return sl, result


LIVE_RUNNER_CONTROL_TIMEOUT_SECONDS = float(os.getenv("LIVE_RUNNER_CONTROL_TIMEOUT_SECONDS", "15"))


def _runner_control_request(session: Session, sl: StrategyLive, user_id: int, action: str) -> dict[str, Any]:
    """POST ``/strategy/{action}`` on the live runner container (pause/resume).

    Unlike stop (a Docker SIGTERM), pause/resume are in-process commands: the
    runner keeps consuming bars and only suspends rule/alert evaluation. The
    call carries a short-lived backend token scoped ``runner:control`` and
    bound to this live session, like the token minted at start.
    The DB session is released before the blocking HTTP call (pool hygiene).
    """
    token = create_user_delegated_token(
        session,
        user_id=user_id,
        audience=settings.RUNNER_TOKEN_AUDIENCE,
        purpose="runner_backend",
        extra_claims={"strategy_id": sl.strategy_id, "live_id": sl.id, "scopes": ["runner:control"]},
        expires_delta=timedelta(minutes=5),
    )
    session.close()
    url = f"http://{LIVE_RUNNER_CONTAINER_PREFIX}{sl.id}:8080/strategy/{action}"
    try:
        resp = httpx.post(
            url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=LIVE_RUNNER_CONTROL_TIMEOUT_SECONDS,
        )
    except httpx.ConnectError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Live runner not reachable") from exc
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail="Live runner request timed out") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Live runner request failed: {exc}") from exc
    if resp.status_code >= 400:
        detail: Any
        try:
            detail = resp.json().get("detail") or resp.text
        except Exception:
            detail = resp.text
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT if resp.status_code == 409 else status.HTTP_502_BAD_GATEWAY,
            detail=f"Live runner refused {action}: {detail}",
        )
    try:
        return resp.json()
    except Exception:
        return {"status": action}


def _stop_live_instance_internal(
    session: Session,
    sl: StrategyLive,
    *,
    remove: bool = True,
) -> dict[str, Any]:
    sl.status = LiveStatus.STOPPING.value
    session.add(sl)
    session.commit()

    result = live_runner_service.stop_live_instance(sl.id, remove=remove)

    try:
        if sl.connection_id and sl.symbol:
            _clear_live_config(sl.symbol, sl.connection_id)
    except Exception as lt_err:
        logger.warning(
            "Failed to clear config-live Hash for live instance %s: %s",
            sl.id, lt_err,
        )

    sl.status = LiveStatus.STOPPED.value
    sl.container_id = None
    sl.stopped_at = datetime.now(timezone.utc)
    sl.updated_at = datetime.now(timezone.utc)
    session.add(sl)
    session.commit()
    session.refresh(sl)

    return result


def _gateway_start_error(exc: GatewayError) -> HTTPException:
    """The broker's own reason, as the gateway gave it. Same statuses as the
    trading commands: 400 for a refusal, 424 when the gateway is down (a 502
    would be replaced by the edge proxy's own page)."""
    if isinstance(exc, GatewayRejectedError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"The broker refused the live start: {exc}")
    return HTTPException(
        status_code=status.HTTP_424_FAILED_DEPENDENCY,
        detail=f"The broker gateway did not answer: {exc}",
    )


async def _fetch_broker_snapshot(
    *,
    connection_id: int,
    broker_type: str,
    broker_account_id: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch a normalized broker snapshot through the common gateway API."""
    client = GatewayClient(connection_id=connection_id, broker_type=broker_type)

    orders = await client.list_open_orders()
    positions = await client.list_positions(account=broker_account_id)

    if broker_account_id:
        orders = [
            order for order in orders
            if not order.get("account") or str(order.get("account")) == str(broker_account_id)
        ]

    return orders, positions


@router.get(
    "/instances",
    response_model=list[LiveStrategySummaryRead],
    deprecated=True,
    description=(
        "Deprecated: GET /strategies/ now embeds a `live_summary` per strategy. "
        "This endpoint is kept for the strategy-detail history tab "
        "(filter by `strategy_id` with `include_stopped=true`)."
    ),
)
def list_live_instances(
    status_filter: str | None = Query(None, alias="status"),
    strategy_id: int | None = Query(None),
    account_ids: str | None = Query(None, description="Comma-separated account IDs"),
    connection_id: int | None = Query(None),
    include_stopped: bool = Query(True),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    parsed_account_ids = _parse_account_ids(account_ids)
    stmt = select(StrategyLive).join(Strategy, StrategyLive.strategy_id == Strategy.id).where(Strategy.user_id == current_user.id)
    if status_filter:
        stmt = stmt.where(StrategyLive.status == status_filter)
    elif not include_stopped:
        # "not stopped" means genuinely active — exclude crashed (error) rows too,
        # otherwise a dead instance is surfaced as if it were live.
        stmt = stmt.where(StrategyLive.status.in_(LiveStatus.active_values()))  # type: ignore[union-attr]
    if strategy_id is not None:
        stmt = stmt.where(StrategyLive.strategy_id == strategy_id)
    if parsed_account_ids:
        stmt = stmt.where(StrategyLive.account_id.in_(parsed_account_ids))  # type: ignore[union-attr]
    if connection_id is not None:
        stmt = stmt.where(StrategyLive.connection_id == connection_id)

    stmt = stmt.order_by(StrategyLive.started_at.desc(), StrategyLive.id.desc()).offset(offset).limit(limit)
    sessions = session.exec(stmt).all()
    summary_payloads = [(sl, _build_live_summary_payload(session, sl)) for sl in sessions]
    session.close()
    return [_serialize_live_summary_from_payload(sl, payload) for sl, payload in summary_payloads]


@router.get("/dashboard/overview", response_model=LiveDashboardOverviewRead)
def get_live_dashboard_overview_endpoint(
    account_ids: str | None = Query(None, description="Comma-separated account IDs"),
    start_date: date | None = Query(None),
    end_date: date | None = Query(None),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    parsed_account_ids = _parse_account_ids(account_ids)
    try:
        return get_live_dashboard_overview(
            session,
            current_user.id,
            account_ids=parsed_account_ids,
            start_date=start_date,
            end_date=end_date,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/instances/{live_id}", response_model=LiveStrategyDetailRead)
def get_live_instance(
    live_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    sl = _get_live_or_404(session, live_id, current_user.id)
    return _serialize_live_detail(session, sl)


@router.post("/instances", response_model=LiveStrategyStartResponse, status_code=status.HTTP_201_CREATED)
async def create_live_instance(
    payload: LiveStrategyCreate,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    try:
        sl, result = await _start_live_instance_internal(
            session,
            strategy_id=payload.strategy_id,
            symbol=payload.symbol,
            timeframe=payload.timeframe,
            eval_in_progress=payload.eval_in_progress,
            debug_rules=payload.debug_rules,
            user_id=current_user.id,
            user_email=current_user.email,
            legacy_strategy_route=False,
            manager_agent_id=payload.manager_agent_id,
            playbook=payload.playbook,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except HTTPException:
        raise
    except GatewayError as exc:
        logger.warning("Live start of strategy %s stopped by the gateway: %s", payload.strategy_id, exc)
        _mark_latest_starting_live_error(session, payload.strategy_id, current_user.id, str(exc))
        raise _gateway_start_error(exc) from exc
    except Exception as exc:
        logger.exception("Failed to create live instance for strategy %s", payload.strategy_id)
        # The row was created as `starting` before the broker snapshot and the
        # runner spawn: without this the cause lives only in the HTTP detail
        # and the monitor overwrites it 120 s later with a generic message.
        _mark_latest_starting_live_error(session, payload.strategy_id, current_user.id, str(exc))
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    return LiveStrategyStartResponse(
        live_id=sl.id,
        strategy_id=sl.strategy_id,
        status=result.get("status", "started"),
        container_id=result.get("container_id"),
        container_name=result.get("container_name"),
        symbol=sl.symbol,
        timeframe=sl.timeframe,
        message=result.get("message"),
    )


@router.post("/instances/{live_id}/stop", response_model=LiveStrategyStopResponse)
def stop_live_instance(
    live_id: int,
    remove: bool = True,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    sl = _get_live_or_404(session, live_id, current_user.id)
    try:
        result = _stop_live_instance_internal(session, sl, remove=remove)
    except Exception as exc:
        sl.status = LiveStatus.ERROR.value
        sl.error_message = str(exc)
        sl.updated_at = datetime.now(timezone.utc)
        session.add(sl)
        session.commit()
        logger.exception("Failed to stop live instance %s", live_id)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    return LiveStrategyStopResponse(
        live_id=sl.id,
        strategy_id=sl.strategy_id,
        status=result.get("status", "stopped"),
        message=result.get("status") == "not_found" and "Live instance was not running (container not found)" or "Live instance stopped successfully",
    )


@router.post("/instances/{live_id}/pause", response_model=LiveStrategyControlResponse)
def pause_live_instance(
    live_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Pause a live session: the runner stays up (feed, indicators, TP/SL
    protection, manual orders) but rule conditions and alerts are suspended."""
    sl = _get_live_or_404(session, live_id, current_user.id)
    if sl.status == LiveStatus.PAUSED.value:
        return LiveStrategyControlResponse(live_id=sl.id, strategy_id=sl.strategy_id, status=sl.status, message="Live instance is already paused")
    if sl.status != LiveStatus.RUNNING.value:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Live instance is not running (status={sl.status})")

    _runner_control_request(session, sl, current_user.id, "pause")

    sl.status = LiveStatus.PAUSED.value
    sl.updated_at = datetime.now(timezone.utc)
    session.add(sl)
    session.commit()
    session.refresh(sl)
    _append_live_checkpoint(session, sl.id, source="backend", kind="live_paused", message="Live paused: rule conditions and alerts suspended.")
    return LiveStrategyControlResponse(live_id=sl.id, strategy_id=sl.strategy_id, status=sl.status, message="Live instance paused")


@router.post("/instances/{live_id}/resume", response_model=LiveStrategyControlResponse)
def resume_live_instance(
    live_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Resume rule/alert evaluation on a paused live session."""
    sl = _get_live_or_404(session, live_id, current_user.id)
    if sl.status == LiveStatus.RUNNING.value:
        return LiveStrategyControlResponse(live_id=sl.id, strategy_id=sl.strategy_id, status=sl.status, message="Live instance is already running")
    if sl.status != LiveStatus.PAUSED.value:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Live instance is not paused (status={sl.status})")

    _runner_control_request(session, sl, current_user.id, "resume")

    sl.status = LiveStatus.RUNNING.value
    sl.updated_at = datetime.now(timezone.utc)
    session.add(sl)
    session.commit()
    session.refresh(sl)
    _append_live_checkpoint(session, sl.id, source="backend", kind="live_resumed", message="Live resumed: rule conditions and alerts active again.")
    return LiveStrategyControlResponse(live_id=sl.id, strategy_id=sl.strategy_id, status=sl.status, message="Live instance resumed")


@router.get("/instances/{live_id}/status", response_model=LiveStrategySummaryRead)
def get_live_instance_status(
    live_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    sl = _get_live_or_404(session, live_id, current_user.id)
    payload = _build_live_summary_payload(session, sl)
    session.close()
    return _serialize_live_summary_from_payload(sl, payload)


@router.get("/instances/{live_id}/performance", response_model=PerformanceStats)
def get_live_instance_performance(
    live_id: int,
    start: datetime | None = Query(None, description="Window start (default: session start)"),
    end: datetime | None = Query(None, description="Window end, exclusive (default: session stop / now)"),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Performance of one live session from the single trades ledger.

    Scope = trades attributed to the session; daily series in UTC; unrealized
    is not included (realtime portfolio plane). Same numbers as the strategy
    card and the dashboard breakdown.
    """
    sl = _get_live_or_404(session, live_id, current_user.id)
    return compute_live_performance(session, live=sl, start=start, end=end, daily=True)


@router.get("/instances/{live_id}/logs")
def get_live_instance_logs(
    live_id: int,
    tail: int = 100,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    sl = _get_live_or_404(session, live_id, current_user.id)
    try:
        logs = live_runner_service.get_container_logs(live_id=live_id, tail=tail)
        return {
            "live_id": live_id,
            "strategy_id": sl.strategy_id,
            "logs": logs,
        }
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


def _serialize_chat_read(
    session: Session,
    chat: Chat,
    fallback_agent_id: int | None = None,
) -> ChatRead:
    resolved_agent_id = chat.id_agent or fallback_agent_id
    agent = session.get(Agent, resolved_agent_id) if resolved_agent_id else None
    return ChatRead(
        id=chat.id,
        id_agent=resolved_agent_id,
        agent_name=agent.agent_name if agent else chat.agent_name,
        agent_webhook_url=agent_webhook_url(),
        user_id=chat.user_id,
        strategy_id=chat.strategy_id,
        nome=chat.nome,
        descrizione=chat.descrizione,
        chat_type=chat.chat_type,
        created_at=chat.created_at,
        n8n_session_id=chat.n8n_session_id,
    )


# ─── ENDPOINTS ───


@router.post("/strategies/{strategy_id}/start", response_model=LiveStartResponse, deprecated=True)
async def start_live_strategy(
    strategy_id: int,
    request: LiveStartRequest,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Legacy start endpoint kept as a shim over the live-instance API."""
    try:
        sl, result = await _start_live_instance_internal(
            session,
            strategy_id=strategy_id,
            symbol=request.symbol,
            timeframe=request.timeframe,
            eval_in_progress=request.eval_in_progress,
            debug_rules=request.debug_rules,
            user_id=current_user.id,
            user_email=current_user.email,
            legacy_strategy_route=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except HTTPException:
        raise
    except GatewayError as exc:
        logger.warning("Live start of strategy %s stopped by the gateway: %s", strategy_id, exc)
        raise _gateway_start_error(exc) from exc
    except Exception as exc:
        logger.exception("Failed to start legacy live strategy %s", strategy_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    return LiveStartResponse(
        status=result.get("status", "started"),
        container_id=result.get("container_id"),
        container_name=result.get("container_name"),
        symbol=sl.symbol,
        timeframe=sl.timeframe,
        message=result.get("message"),
    )


@router.post("/strategies/{strategy_id}/stop", response_model=LiveStopResponse, deprecated=True)
def stop_live_strategy(
    strategy_id: int,
    remove: bool = True,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """
    Stop a live strategy runner.
    
    Stops and optionally removes the Docker container.
    """
    strategy = _get_strategy_or_404(session, strategy_id, current_user.id)
    sl = _require_current_live(strategy)

    try:
        result = _stop_live_instance_internal(session, sl, remove=remove)
        
        if result["status"] == "not_found":
            return LiveStopResponse(
                status="stopped",
                message=f"Strategy {strategy_id} was not running (container not found)",
            )
        
        return LiveStopResponse(
            status=result["status"],
            message=f"Strategy {strategy_id} stopped successfully",
        )
        
    except HTTPException:
        raise
    except Exception as e:
        sl.status = LiveStatus.ERROR.value
        sl.error_message = str(e)
        sl.updated_at = datetime.now(timezone.utc)
        session.add(sl)
        session.commit()
        
        logger.exception(f"Failed to stop strategy {strategy_id}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.get("/strategies/{strategy_id}/status", response_model=LiveStatusResponse, deprecated=True)
def get_live_strategy_status(
    strategy_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """
    Get status of a live strategy runner.
    
    Returns both database state and container state.
    """
    strategy = _get_strategy_or_404(session, strategy_id, current_user.id)
    sl = _get_current_live(strategy)
    
    # Get container status
    container_info = _load_container_info_for_live(sl) if sl else {"status": "not_found"}
    
    # Sync DB if container state differs — on a fresh Docker read, never on
    # the cached summary (a stale "not_found" would fail a healthy runner).
    if sl and container_info["status"] == "not_found" and sl.status == LiveStatus.RUNNING.value:
        container_info = live_runner_service.get_live_instance_status(sl.id, fresh=True)
    if sl and container_info["status"] == "not_found" and sl.status == LiveStatus.RUNNING.value:
        sl.status = LiveStatus.ERROR.value
        sl.error_message = live_runner_service.describe_termination(container_info)
        sl.container_id = None
        session.add(sl)
        session.commit()
    
    return LiveStatusResponse(
        live_id=sl.id if sl else None,
        live_status=sl.status if sl else LiveStatus.STOPPED.value,
        symbol=sl.symbol if sl else None,
        timeframe=sl.timeframe if sl else None,
        started_at=sl.started_at.isoformat() if sl and sl.started_at else None,
        stopped_at=sl.stopped_at.isoformat() if sl and sl.stopped_at else None,
        error_message=sl.error_message if sl else None,
        metrics=sl.metrics if sl else None,
        container_status=container_info.get("status"),
        container_id=container_info.get("container_id"),
        container_name=container_info.get("container_name"),
        container_health=container_info.get("health_status"),
        strategy_id=strategy_id,
    )


@router.get("/strategies/{strategy_id}/logs", response_model=LiveLogsResponse, deprecated=True)
def get_live_strategy_logs(
    strategy_id: int,
    tail: int = 100,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """
    Get logs from a live strategy runner container.
    """
    strategy = _get_strategy_or_404(session, strategy_id, current_user.id)
    sl = _require_current_live(strategy)

    try:
        logs = live_runner_service.get_container_logs(
            live_id=sl.id,
            tail=tail,
        )
        
        return LiveLogsResponse(
            logs=logs,
            strategy_id=strategy_id,
        )
        
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )
    except Exception as e:
        logger.exception(f"Failed to get logs for strategy {strategy_id}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.get("/strategies", response_model=list[RunningStrategyInfo], deprecated=True)
def list_running_strategies(current_user: User = Depends(get_current_admin_user)):
    """
    List all running live strategy containers.
    """
    try:
        _ = current_user
        result = live_runner_service.list_live_instances()
        return [RunningStrategyInfo(**info) for info in result]
        
    except Exception as e:
        logger.exception("Failed to list running strategies")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


# ═════════════════════════════════════════════════════════════════════
# LIVE ORDERS  (read-only - submission via runner: POST /api/runners/{id}/orders)
# ═════════════════════════════════════════════════════════════════════


@router.get("/sessions/{live_id}/orders", response_model=list[LiveOrderRead])
def list_session_orders(
    live_id: int,
    status: str | None = Query(None, description="Filter by order status"),
    limit: int = Query(100, ge=1, le=1000),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """List live orders for a session."""
    _get_live_or_404(session, live_id, current_user.id)
    orders = list_live_orders(session, live_id, status=status, limit=limit)
    return [LiveOrderRead.model_validate(o) for o in orders]


@router.get("/sessions/{live_id}/orders/active", response_model=list[LiveOrderRead])
def list_session_active_orders(
    live_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """List active (pending/submitted/partially_filled) orders for a session."""
    _get_live_or_404(session, live_id, current_user.id)
    orders = list_active_orders(session, live_id)
    return [LiveOrderRead.model_validate(o) for o in orders]


@router.patch("/orders/{order_id}", response_model=LiveOrderRead)
def update_order(
    order_id: int,
    payload: LiveOrderUpdate,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Manual order mutation is disabled; order-aggregator owns projection writes."""
    _ = payload
    existing_order = get_live_order(session, order_id)
    if existing_order is None:
        raise HTTPException(status_code=404, detail=f"Order {order_id} not found")
    _get_live_or_404(session, existing_order.strategy_live_id, current_user.id)
    raise HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail="Live order projection is read-only; order-aggregator owns writes",
    )


@router.get("/orders/{order_id}", response_model=LiveOrderRead)
def get_order(
    order_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Get a single live order by ID."""
    order = get_live_order(session, order_id)
    if order is None:
        raise HTTPException(status_code=404, detail=f"Order {order_id} not found")
    _get_live_or_404(session, order.strategy_live_id, current_user.id)
    return LiveOrderRead.model_validate(order)


# ═════════════════════════════════════════════════════════════════════
# LIVE FILLS  (read-only - runner persists fills to DB; no runner /fills endpoint)
# ═════════════════════════════════════════════════════════════════════


@router.get("/sessions/{live_id}/fills", response_model=list[LiveFillRead])
def list_session_fills(
    live_id: int,
    limit: int = Query(200, ge=1, le=1000),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """List live fills for a session."""
    _get_live_or_404(session, live_id, current_user.id)
    fills = list_live_fills(session, live_id, limit=limit)
    return [LiveFillRead.model_validate(f) for f in fills]


@router.get("/sessions/{live_id}/agent-calls")
def list_session_agent_calls(
    live_id: int,
    limit: int = Query(500, ge=1, le=2000),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """List manager-agent invocations recorded by the runner for this session."""
    from sqlmodel import select

    from app.models.agent_call import AgentCall

    _get_live_or_404(session, live_id, current_user.id)
    calls = session.exec(
        select(AgentCall)
        .where(AgentCall.strategy_live_id == live_id)
        .order_by(AgentCall.id.desc())  # type: ignore[union-attr]
        .limit(limit)
    ).all()
    return {"agent_calls": [call.model_dump(mode="json") for call in reversed(calls)]}


# ═════════════════════════════════════════════════════════════════════
# LIVE ALERTS  (persistent source of truth for runner-managed alerts)
# ═════════════════════════════════════════════════════════════════════


@router.get("/sessions/{live_id}/alerts", response_model=list[LiveAlertRead])
def list_session_alerts(
    live_id: int,
    enabled: bool | None = Query(None, description="Filter by enabled flag"),
    status: str | None = Query(None, description="Filter by alert status"),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """List persistent alerts for a live session."""
    _get_live_or_404(session, live_id, current_user.id)
    alerts = list_live_alerts(session, live_id, enabled=enabled, status=status)
    return [LiveAlertRead.model_validate(a) for a in alerts]


@router.post("/sessions/{live_id}/alerts", response_model=LiveAlertRead, status_code=status.HTTP_201_CREATED)
def create_session_alert(
    live_id: int,
    payload: LiveAlertCreate,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Create a persistent alert for a live session."""
    _get_live_or_404(session, live_id, current_user.id)
    alert = create_live_alert(session, live_id, payload)
    return LiveAlertRead.model_validate(alert)


@router.get("/alerts/{alert_id}", response_model=LiveAlertRead)
def get_alert(
    alert_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Get a single persistent live alert by ID."""
    alert = get_live_alert(session, alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
    _get_live_or_404(session, alert.strategy_live_id, current_user.id)
    return LiveAlertRead.model_validate(alert)


@router.patch("/alerts/{alert_id}", response_model=LiveAlertRead)
def patch_alert(
    alert_id: int,
    payload: LiveAlertUpdate,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Update a persistent live alert."""
    existing_alert = get_live_alert(session, alert_id)
    if existing_alert is None:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
    _get_live_or_404(session, existing_alert.strategy_live_id, current_user.id)
    alert = update_live_alert(session, alert_id, payload)
    if alert is None:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
    return LiveAlertRead.model_validate(alert)


@router.delete("/alerts/{alert_id}")
def remove_alert(
    alert_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Delete a persistent live alert."""
    existing_alert = get_live_alert(session, alert_id)
    if existing_alert is None:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
    _get_live_or_404(session, existing_alert.strategy_live_id, current_user.id)
    deleted = delete_live_alert(session, alert_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
    return {"status": "deleted", "id": alert_id}


# ═════════════════════════════════════════════════════════════════════
# STRATEGY-LEVEL HISTORY (aggregate across all sessions)
# ═════════════════════════════════════════════════════════════════════


@router.get("/strategies/{strategy_id}/orders", response_model=list[LiveOrderRead])
def list_all_strategy_orders(
    strategy_id: int,
    status: str | None = Query(None, description="Filter by order status"),
    limit: int = Query(200, ge=1, le=2000),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """List orders across ALL live sessions for a strategy."""
    _get_strategy_or_404(session, strategy_id, current_user.id)
    orders = list_strategy_orders(session, strategy_id, status=status, limit=limit)
    return [LiveOrderRead.model_validate(o) for o in orders]


@router.get("/strategies/{strategy_id}/fills", response_model=list[LiveFillRead])
def list_all_strategy_fills(
    strategy_id: int,
    limit: int = Query(500, ge=1, le=5000),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """List fills across ALL live sessions for a strategy."""
    _get_strategy_or_404(session, strategy_id, current_user.id)
    fills = list_strategy_fills(session, strategy_id, limit=limit)
    return [LiveFillRead.model_validate(f) for f in fills]


@router.get("/sessions/{live_id}/checkpoints")
def list_live_checkpoints(
    live_id: int,
    limit: int = Query(100, ge=1, le=500),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Read persisted checkpoints for debugging startup, reconcile, and order flow."""
    sl = _get_live_or_404(session, live_id, current_user.id)
    checkpoints = _get_live_checkpoints(sl, limit=limit)
    return {
        "live_id": sl.id,
        "count": len(checkpoints),
        "checkpoints": checkpoints,
    }


# ═════════════════════════════════════════════════════════════════════
# RECONCILIATION
# ═════════════════════════════════════════════════════════════════════


@router.post("/sessions/{live_id}/reconcile", response_model=ReconciliationReport)
async def reconcile_session(
    live_id: int,
    broker_orders: list[dict[str, Any]] | None = None,
    broker_positions: list[dict[str, Any]] | None = None,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """
    Run reconciliation between DB state and broker state for a live session.

    Can be called manually or automatically on startup.
    Optionally accepts broker state; if not provided, reconciles
    only local DB state (cancels stale orders, etc.).
    """
    sl = _get_live_or_404(session, live_id, current_user.id)

    if not settings.LIVE_RECONCILIATION_ENABLED:
        _append_live_checkpoint(
            session,
            sl.id,
            source="backend",
            kind="manual_reconciliation_rejected",
            message="Rejected manual reconciliation because reconciliation is currently disabled.",
            details={"live_reconciliation_enabled": settings.LIVE_RECONCILIATION_ENABLED},
        )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Live reconciliation is currently disabled. The runner relies on gateway snapshots and broker fill sync instead.",
        )

    if broker_orders is None or broker_positions is None:
        if sl.account_id is None or sl.connection_id is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Live session has no account/connection configured for broker-aware reconciliation.",
            )

        try:
            account, connection = validate_account_for_live(session, sl.account_id, current_user.id)
            broker_orders, broker_positions = await _fetch_broker_snapshot(
                connection_id=connection.id,
                broker_type=connection.broker_type,
                broker_account_id=account.account_id,
            )
            _append_live_checkpoint(
                session,
                sl.id,
                source="backend",
                kind="manual_broker_snapshot_fetched",
                message="Fetched broker snapshot for explicit reconciliation.",
                details={
                    "orders_count": len(broker_orders),
                    "positions_count": len(broker_positions),
                    "connection_id": connection.id,
                    "broker_type": connection.broker_type,
                },
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            _append_live_checkpoint(
                session,
                sl.id,
                source="backend",
                kind="manual_broker_snapshot_failed",
                message="Failed to fetch broker snapshot for reconciliation.",
                details={"error": str(exc)},
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Broker snapshot unavailable for reconciliation: {exc}",
            ) from exc

    report = reconcile_on_startup(
        session,
        strategy_live_id=sl.id,
        account_id=sl.account_id,
        broker_orders=broker_orders,
        broker_positions=broker_positions,
    )
    _append_live_checkpoint(
        session,
        sl.id,
        source="backend",
        kind="manual_reconciliation",
        message="Manual broker-aware reconciliation completed.",
        details={
            "items_count": len(report.items),
            "summary": report.summary,
            "issues": [item.issue for item in report.items[:20]],
        },
    )
    return report


# ═════════════════════════════════════════════════════════════════════
# LAYOUT PERSISTENCE
# ═════════════════════════════════════════════════════════════════════


@router.patch("/sessions/{live_id}/layout", response_model=LiveLayoutResponse)
def update_live_layout_endpoint(
    live_id: int,
    payload: LayoutConfigUpdate,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Update only the UI layout configuration for a live session."""
    from app.services.strategy_service import update_live_layout
    sl = update_live_layout(session, live_id, payload, current_user.id)
    return LiveLayoutResponse(
        live_id=sl.id,
        layout_config=sl.layout_config,
    )


@router.get("/sessions/{live_id}/charts/{chart_id}/drawings", response_model=ChartDrawingsRead)
def read_live_chart_drawings_endpoint(
    live_id: int,
    chart_id: str,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_or_consultative_user),
):
    """Current drawings of one chart (lettura leggera per il push ``drawings_changed``)."""
    from app.services.strategy_service import read_live_chart_drawings
    drawings = read_live_chart_drawings(session, live_id, chart_id, current_user.id)
    return ChartDrawingsRead(chart_id=chart_id, drawings=drawings)


@router.patch("/sessions/{live_id}/charts/{chart_id}/drawings", response_model=ChartDrawingsRead)
def patch_live_chart_drawings_endpoint(
    live_id: int,
    chart_id: str,
    payload: ChartDrawingsPatch,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_or_consultative_user),
):
    """Incremental edit (deletions by id/group/author, then upsert by id): the
    agent's ``draw_on_chart`` and the FE deletion of agent drawings."""
    from app.services.strategy_service import patch_live_chart_drawings
    drawings = patch_live_chart_drawings(session, live_id, chart_id, payload, current_user.id)
    return ChartDrawingsRead(chart_id=chart_id, drawings=drawings)


@router.put("/sessions/{live_id}/charts/{chart_id}/drawings", response_model=ChartDrawingsRead)
def update_live_chart_drawings_endpoint(
    live_id: int,
    chart_id: str,
    payload: ChartDrawingsUpdate,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Replace the user drawings of one chart on the live session's snapshot.

    Drawings made while trading live belong to that session (the agent reads
    them from ``strategy_live.definition``), not to the design strategy.
    """
    from app.services.strategy_service import update_live_chart_drawings
    drawings = update_live_chart_drawings(session, live_id, chart_id, payload, current_user.id)
    return ChartDrawingsRead(chart_id=chart_id, drawings=drawings)


# ═════════════════════════════════════════════════════════════════════
# MANAGER AGENT  (AI Agent Manager)
# ═════════════════════════════════════════════════════════════════════


class ManagerAgentUpdateRequest(BaseModel):
    """Change the manager agent of a live session."""
    manager_agent_id: int | None = None


@router.patch("/sessions/{live_id}/manager-agent", response_model=LiveStrategyDetailRead)
def update_live_manager_agent_endpoint(
    live_id: int,
    payload: ManagerAgentUpdateRequest,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Set the manager agent for a live session (and its dedicated chat).

    The runner resolves the agent per-event from ``strategy_live.manager_agent_id``,
    so the change applies from the next agent-bound event onward.
    """
    from app.services.strategy_service import update_live_manager_agent

    sl = update_live_manager_agent(session, live_id, payload.manager_agent_id, current_user.id)
    return _serialize_live_detail(session, sl)


class ManagerMessageRequest(BaseModel):
    """Message to post in the strategy's live chat."""
    message: str
    sender: str = "agent"  # 'agent' | 'system' | 'user'


class ManagerMessageResponse(BaseModel):
    """Response after posting a message."""
    status: str
    chat_id: int


class AgentApiTokenResponse(BaseModel):
    token: str
    token_type: str = "Bearer"
    expires_at: datetime
    audience: str
    purpose: str
    scopes: list[str]
    backend_api: dict[str, Any] | None = None


@router.post("/sessions/{live_id}/agent-token", response_model=AgentApiTokenResponse)
def issue_live_agent_token_endpoint(
    live_id: int,
    session: Session = Depends(get_session),
    runner_principal: AuthPrincipal = Depends(get_current_runner_principal),
):
    sl = session.get(StrategyLive, live_id)
    if sl is None:
        raise HTTPException(status_code=404, detail="Live session not found")

    strategy = session.get(Strategy, sl.strategy_id)
    if strategy is None or strategy.user_id != runner_principal.user.id:
        raise HTTPException(status_code=404, detail="Live session not found")

    runner_live_id = runner_principal.claims.get("live_id")
    if runner_live_id is None or str(runner_live_id) != str(live_id):
        raise HTTPException(status_code=403, detail="Runner token does not match this live session")

    runner_strategy_id = runner_principal.claims.get("strategy_id")
    if runner_strategy_id is not None and str(runner_strategy_id) != str(sl.strategy_id):
        raise HTTPException(status_code=403, detail="Runner token does not match this strategy")

    # Tokens are bound to the live session lifecycle (live_id claim).
    # Validity is gated by StrategyLive.status at decode time (see auth_utils),
    # not by a TTL: stopping the live session implicitly revokes both tokens.
    expires_at = datetime.now(timezone.utc) + timedelta(days=365)
    purpose = "agent_runner_callback"
    token = create_user_delegated_token(
        session,
        user_id=runner_principal.user.id,
        audience=settings.AGENT_TOKEN_AUDIENCE,
        purpose=purpose,
        no_expiry=True,
        extra_claims={
            "strategy_id": sl.strategy_id,
            "live_id": sl.id,
            "connection_id": sl.connection_id,
            "account_id": sl.account_id,
            "scopes": _DEFAULT_AGENT_RUNNER_SCOPES,
        },
    )

    consultative_purpose = "agent_backend_consult"
    consultative_token = create_user_delegated_token(
        session,
        user_id=runner_principal.user.id,
        audience=settings.AGENT_TOKEN_AUDIENCE,
        purpose=consultative_purpose,
        no_expiry=True,
        extra_claims={
            "strategy_id": sl.strategy_id,
            "live_id": sl.id,
            "connection_id": sl.connection_id,
            "account_id": sl.account_id,
            "scopes": _DEFAULT_AGENT_CONSULTATIVE_SCOPES,
        },
    )

    return AgentApiTokenResponse(
        token=token,
        expires_at=expires_at,
        audience=settings.AGENT_TOKEN_AUDIENCE,
        purpose=purpose,
        scopes=list(_DEFAULT_AGENT_RUNNER_SCOPES),
        backend_api={
            "token": consultative_token,
            "token_type": "Bearer",
            "expires_at": expires_at,
            "audience": settings.AGENT_TOKEN_AUDIENCE,
            "purpose": consultative_purpose,
            "scopes": list(_DEFAULT_AGENT_CONSULTATIVE_SCOPES),
            "account_id": sl.account_id,
            "connection_id": sl.connection_id,
        },
    )


@router.post(
    "/strategies/{strategy_id}/manager/message",
    response_model=ManagerMessageResponse,
)
def post_manager_message_endpoint(
    strategy_id: int,
    payload: ManagerMessageRequest,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_or_runner_user),
):
    """Post a message to the strategy's Live chat.

    Typically called by the strategy-runner container to report
    trade actions, status updates, or errors to the manager agent's
    live chat.
    """
    _ = get_strategy(session, strategy_id, current_user.id)
    chat = post_manager_message(
        session=session,
        strategy_id=strategy_id,
        message=payload.message,
        sender=payload.sender,
        user_id=current_user.id,
    )
    return ManagerMessageResponse(status="ok", chat_id=chat.id)


@router.get("/strategies/{strategy_id}/manager/chat")
def get_manager_live_chat(
    strategy_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Get (or create) the dedicated Live chat for a strategy."""
    chat = get_or_create_live_chat(session, strategy_id, current_user.id)
    fallback_agent_id = resolve_strategy_manager_agent_id(session, strategy_id, user_id=current_user.id)
    return _serialize_chat_read(session, chat, fallback_agent_id)


@router.get("/sessions/{live_id}/chats", response_model=list[ChatRead])
def list_live_session_chats_endpoint(
    live_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """List chats relevant to a live session for the LiveStrategy page."""
    live_session = _get_live_or_404(session, live_id, current_user.id)
    fallback_agent_id = resolve_strategy_manager_agent_id(
        session,
        live_session.strategy_id,
        live_session=live_session,
        user_id=current_user.id,
    )
    chats = list_live_session_chats(session, live_id, current_user.id)
    return [_serialize_chat_read(session, chat, fallback_agent_id) for chat in chats]
