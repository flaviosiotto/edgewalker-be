import asyncio
import json
import logging
from collections.abc import AsyncIterator
from datetime import datetime

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlmodel import Session

from app.db.database import get_session
from app.models.user import User
from app.schemas.strategy import (
    StrategyFavoriteUpdate,
    StrategyPerformanceSummary,
    StrategyBulkCopyItem,
    StrategyBulkCopyRequest,
    StrategyBulkCopyResponse,
    StrategyBulkDeleteItem,
    StrategyBulkDeleteRequest,
    StrategyBulkDeleteResponse,
    StrategyCopyRequest,
    StrategyCopyResponse,
    StrategyCreate,
    StrategyRead,
    StrategyUpdate,
    RuleTriggerRequest,
    RuleTriggerResponse,
    LayoutConfigUpdate,
    ChartDrawingsRead,
    ChartDrawingsPatch,
    ChartDrawingsUpdate,
    ExplorableParametersRead,
)
from app.schemas.chat import ChatCreate, ChatRead
from app.services.live_summary_service import build_live_summary
from app.services.performance_service import (
    compute_strategies_performance_totals,
    compute_strategy_performance,
    list_strategy_trades,
    strategy_live_session_count,
)
from app.schemas.performance import PerformanceStats, PerformanceTotals
from app.schemas.live_trading import LiveTradeRead
from app.services.strategy_service import (
    explorable_parameters_of,
    set_strategy_favorite,
    copy_strategy,
    create_strategy,
    delete_strategy,
    get_strategy,
    list_strategies,
    update_strategy,
    list_strategy_chats,
    create_strategy_chat,
    get_strategy_chat,
    update_strategy_chat,
    delete_strategy_chat,
    trigger_rule_agent,
    update_strategy_layout,
    update_strategy_chart_drawings,
)
from app.utils.auth_utils import (
    AuthPrincipal,
    get_current_active_or_consultative_principal,
    get_current_active_or_consultative_user,
    get_current_active_user,
)
from app.utils.redis_async import close_pubsub, get_async_redis
from app.utils.redis_client import get_redis

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/strategies", tags=["Strategies"])

# Redis channel used to notify FE clients that a strategy definition changed
# (e.g. the design agent's update_strategy tool). Relayed via the SSE endpoint
# GET /strategies/{id}/events. Best-effort: Redis down = no live notification.
STRATEGY_EVENTS_CHANNEL_PREFIX = "strategy-events:"
STRATEGY_EVENT_HEARTBEAT_SECONDS = 15.0


def _publish_strategy_updated(strategy, *, origin: str, request_id: str | None) -> None:
    client = get_redis()
    if client is None:
        return
    payload = {
        "v": 1,
        "type": "strategy_updated",
        "strategy_id": strategy.id,
        "updated_at": strategy.updated_at.isoformat() if strategy.updated_at else None,
        "origin": origin,
        "request_id": request_id,
    }
    try:
        client.publish(
            f"{STRATEGY_EVENTS_CHANNEL_PREFIX}{strategy.id}",
            json.dumps(payload, default=str),
        )
    except Exception as exc:  # noqa: BLE001 - never fail the PATCH on Redis errors
        logger.debug("strategy-events publish failed (non-critical): %s", exc)


def _serialize_strategy_with_live(
    session: Session,
    strategy,
    *,
    performance: tuple[PerformanceTotals, int] | None = None,
) -> StrategyRead:
    """Build a StrategyRead with the strategy-scoped ledger summary and, when a
    live session exists, its runtime `live_summary`.

    ``performance`` = (ledger totals, live-session count) already computed in
    bulk by the list endpoint; without it the figures are computed here."""
    payload = StrategyRead.model_validate(strategy)
    account = strategy.account
    if account is not None:
        payload.account_display = account.display_name or account.account_id
        payload.connection_name = account.connection.name if account.connection else None
        payload.account_archived = account.archived_at is not None
    sl = strategy.live
    if sl is not None:
        payload.live_summary = build_live_summary(session, sl)
    if performance is None:
        stats = compute_strategy_performance(session, strategy_id=strategy.id, daily=False, breakdown=False)
        performance = (stats.totals, strategy_live_session_count(session, strategy.id))
    payload.performance_summary = _strategy_performance_summary(
        performance[0], sessions=performance[1], active_live_id=sl.id if sl else None,
    )
    return payload


def _strategy_performance_summary(
    totals: PerformanceTotals,
    *,
    sessions: int,
    active_live_id: int | None,
) -> StrategyPerformanceSummary:
    return StrategyPerformanceSummary(
        total_pnl=totals.net if (totals.trades or not totals.unreconciled_trades) else None,
        realized_gross=totals.realized_gross,
        commission=totals.commission,
        swap=totals.swap,
        net_pnl=totals.net,
        net_pnl_account_ccy=totals.net_account_ccy,
        currency=totals.currency,
        mixed_currency=totals.mixed_currency,
        total_trades=totals.trades,
        unreconciled_trades=totals.unreconciled_trades,
        wins=totals.wins,
        losses=totals.losses,
        win_rate=totals.win_rate,
        sessions=sessions,
        active_live_id=active_live_id,
        first_exit_at=totals.first_exit_at,
        last_exit_at=totals.last_exit_at,
    )


@router.get("/{strategy_id}/performance", response_model=PerformanceStats)
def get_strategy_performance_endpoint(
    strategy_id: int,
    start: datetime | None = Query(None, description="Window start (default: whole history)"),
    end: datetime | None = Query(None, description="Window end, exclusive"),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Strategy performance from the single trades ledger: every live session
    of the strategy, with daily series and per-session breakdown. Same figures
    as the strategy card, available whether or not the strategy is live."""
    strategy = get_strategy(session, strategy_id, current_user.id)
    if strategy is None:
        raise HTTPException(status_code=404, detail="Strategy not found")
    return compute_strategy_performance(session, strategy_id=strategy_id, start=start, end=end)


@router.get("/{strategy_id}/trades", response_model=list[LiveTradeRead])
def list_strategy_trades_endpoint(
    strategy_id: int,
    start: datetime | None = Query(None, description="Window start (default: whole history)"),
    end: datetime | None = Query(None, description="Window end, exclusive"),
    limit: int = Query(default=5000, ge=1, le=20000),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Closed trades (ledger rows) of every live session of the strategy,
    oldest exit first: the rows behind ``/performance``, for the trade
    analysis of the workspace Performance tab."""
    strategy = get_strategy(session, strategy_id, current_user.id)
    if strategy is None:
        raise HTTPException(status_code=404, detail="Strategy not found")
    trades = list_strategy_trades(session, strategy_id=strategy_id, start=start, end=end, limit=limit)
    return [LiveTradeRead.model_validate(trade) for trade in trades]


@router.post("/", response_model=StrategyRead)
def create_strategy_endpoint(
    payload: StrategyCreate,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    strategy = create_strategy(session, payload, current_user.id)
    return _serialize_strategy_with_live(session, strategy)


@router.get("/", response_model=list[StrategyRead])
def list_strategies_endpoint(
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    strategies = list_strategies(session, current_user.id)
    performance = compute_strategies_performance_totals(session, strategy_ids=[s.id for s in strategies])
    return [
        _serialize_strategy_with_live(session, s, performance=performance.get(s.id))
        for s in strategies
    ]


@router.post("/bulk/copy", response_model=StrategyBulkCopyResponse)
def bulk_copy_strategies_endpoint(
    payload: StrategyBulkCopyRequest,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Copy N strategies onto one account (typical: a new Prop account).

    Per-item semantics, not atomic: every strategy is copied in its own
    transaction and the report says which ones failed and why (409 name
    taken, 402 plan limit, 404 unknown id...). Names are kept when free on
    the target account, otherwise suffixed "(copia)".
    """
    items: list[StrategyBulkCopyItem] = []
    created: list[StrategyRead] = []
    seen: set[int] = set()
    for sid in payload.strategy_ids:
        if sid in seen:
            continue
        seen.add(sid)
        try:
            strategy, warnings = copy_strategy(
                session, sid, current_user.id, target_account_id=payload.target_account_id
            )
        except HTTPException as exc:
            session.rollback()
            items.append(StrategyBulkCopyItem(
                strategy_id=sid, ok=False, error_status=exc.status_code, error=exc.detail,
            ))
            continue
        except Exception:  # one bad item must not void the whole report
            logger.exception("bulk copy: strategy %s failed", sid)
            session.rollback()
            items.append(StrategyBulkCopyItem(strategy_id=sid, ok=False, error_status=500, error="Copia non riuscita"))
            continue
        created.append(_serialize_strategy_with_live(session, strategy))
        items.append(StrategyBulkCopyItem(
            strategy_id=sid, ok=True, new_strategy_id=strategy.id, new_name=strategy.name, warnings=warnings,
        ))
    copied = sum(1 for i in items if i.ok)
    return StrategyBulkCopyResponse(items=items, copied=copied, failed=len(items) - copied, strategies=created)


@router.post("/bulk/delete", response_model=StrategyBulkDeleteResponse)
def bulk_delete_strategies_endpoint(
    payload: StrategyBulkDeleteRequest,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Delete N strategies. Per-item semantics: a strategy with an active
    live session is refused (409) and reported, the others are deleted."""
    items: list[StrategyBulkDeleteItem] = []
    seen: set[int] = set()
    for sid in payload.strategy_ids:
        if sid in seen:
            continue
        seen.add(sid)
        try:
            delete_strategy(session, sid, current_user.id)
        except HTTPException as exc:
            session.rollback()
            items.append(StrategyBulkDeleteItem(
                strategy_id=sid, ok=False, error_status=exc.status_code, error=exc.detail,
            ))
            continue
        except Exception:
            logger.exception("bulk delete: strategy %s failed", sid)
            session.rollback()
            items.append(StrategyBulkDeleteItem(strategy_id=sid, ok=False, error_status=500, error="Eliminazione non riuscita"))
            continue
        items.append(StrategyBulkDeleteItem(strategy_id=sid, ok=True))
    deleted = sum(1 for i in items if i.ok)
    return StrategyBulkDeleteResponse(items=items, deleted=deleted, failed=len(items) - deleted)


@router.post("/{strategy_id}/copy", response_model=StrategyCopyResponse)
def copy_strategy_endpoint(
    strategy_id: int,
    payload: StrategyCopyRequest,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Duplicate a strategy onto an account (same or another).

    Copies the design and the agent lessons (orphaned of their backtests);
    never the run history (live, orders, alerts, chats, backtests). Returns
    the new strategy plus non-blocking symbol warnings when the target
    datafeed differs from the source one.
    """
    strategy, warnings = copy_strategy(
        session,
        strategy_id,
        current_user.id,
        target_account_id=payload.target_account_id,
        name=payload.name,
    )
    return StrategyCopyResponse(strategy=_serialize_strategy_with_live(session, strategy), warnings=warnings)


@router.get("/{strategy_id}", response_model=StrategyRead)
def get_strategy_endpoint(
    strategy_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_or_consultative_user),
):
    """Read one strategy.

    Auth mirrors /backtests and /accounts: user JWT, PAT, delegated n8n token
    or the agent's consultative token (scope ``strategies:read``) — the agent
    running a strategy reads the definition it is trading. Ownership is
    enforced by ``get_strategy`` against the principal's own user id, which
    for the consultative token comes from the token claim.
    """
    strategy = get_strategy(session, strategy_id, current_user.id)
    return _serialize_strategy_with_live(session, strategy)


@router.get("/{strategy_id}/explorable-parameters", response_model=ExplorableParametersRead)
def get_strategy_explorable_parameters_endpoint(
    strategy_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_or_consultative_user),
):
    """Numeric values of the definition a parameter exploration can vary
    (indicator parameters per chart, named ``params``), each with its current
    value, plus the plan's cap on trials (``max_trials``, None = unlimited)
    and the default out-of-sample share."""
    return explorable_parameters_of(session, strategy_id, current_user.id)


@router.patch("/{strategy_id}", response_model=StrategyRead)
def update_strategy_endpoint(
    strategy_id: int,
    payload: StrategyUpdate,
    session: Session = Depends(get_session),
    principal: AuthPrincipal = Depends(get_current_active_or_consultative_principal),
    x_client_request_id: str | None = Header(default=None, alias="X-Client-Request-Id"),
):
    """Update a strategy (definition, name, layout, manager agent...).

    Accepts the agent's consultative token (scope ``strategies:write``)
    besides user JWT/PAT: one agent both designs and trades. NOTE: a
    definition changed mid-run is NOT hot-reloaded by the runner — it applies
    from the next run.
    """
    strategy = update_strategy(session, strategy_id, payload, principal.user.id)
    # FE tokens carry purpose=ui_auth; everything else (n8n_chat_api_access &
    # co.) is an agent-side writer. The FE uses `origin` to ignore its own
    # autosave echoes and reload only on agent edits.
    origin = "user" if principal.claims.get("purpose") == "ui_auth" else "agent"
    _publish_strategy_updated(strategy, origin=origin, request_id=x_client_request_id)
    return _serialize_strategy_with_live(session, strategy)


@router.get("/{strategy_id}/events")
async def strategy_events_endpoint(
    strategy_id: int,
    request: Request,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """SSE stream of ``strategy_updated`` events for a strategy.

    Relays the Redis channel ``strategy-events:{id}``; degrades to
    heartbeat-only when Redis is unavailable.
    """
    # Ownership check (404/403 like the other strategy endpoints).
    get_strategy(session, strategy_id, current_user.id)
    # Release the pooled DB connection before streaming: the get_session
    # dependency is torn down only when the response completes, and an SSE
    # response lives for minutes — a held session sits idle in transaction
    # until the Postgres guardrail kills it after 60s.
    session.close()

    async def event_stream() -> AsyncIterator[str]:
        pubsub = None
        try:
            redis_client = get_async_redis()
            if redis_client is not None:
                try:
                    pubsub = redis_client.pubsub()
                    await pubsub.subscribe(f"{STRATEGY_EVENTS_CHANNEL_PREFIX}{strategy_id}")
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "strategy %s: events relay unavailable: %s", strategy_id, exc
                    )
                    if pubsub is not None:
                        await close_pubsub(pubsub)
                        pubsub = None

            yield f"event: ready\ndata: {json.dumps({'strategy_id': strategy_id})}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                if pubsub is None:
                    await asyncio.sleep(STRATEGY_EVENT_HEARTBEAT_SECONDS)
                    yield ": ping\n\n"
                    continue
                message = await pubsub.get_message(
                    ignore_subscribe_messages=True,
                    timeout=STRATEGY_EVENT_HEARTBEAT_SECONDS,
                )
                if message is None:
                    yield ": ping\n\n"
                    continue
                if message.get("type") != "message":
                    continue
                try:
                    payload = json.loads(message.get("data") or "")
                except (TypeError, ValueError):
                    continue
                if payload.get("type") != "strategy_updated":
                    continue
                yield f"event: strategy_updated\ndata: {json.dumps(payload)}\n\n"
        finally:
            if pubsub is not None:
                await close_pubsub(pubsub)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.delete("/{strategy_id}")
def delete_strategy_endpoint(
    strategy_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    delete_strategy(session, strategy_id, current_user.id)
    return {"status": "ok"}


@router.put("/{strategy_id}/favorite", response_model=StrategyRead)
def set_strategy_favorite_endpoint(
    strategy_id: int,
    payload: StrategyFavoriteUpdate,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Star or unstar a strategy (header dropdown + pinned section).

    A UI preference: no updated_at bump, no ``strategy_updated`` event.
    """
    strategy = set_strategy_favorite(session, strategy_id, payload.is_favorite, current_user.id)
    return _serialize_strategy_with_live(session, strategy)


@router.patch("/{strategy_id}/layout", response_model=StrategyRead)
def update_strategy_layout_endpoint(
    strategy_id: int,
    payload: LayoutConfigUpdate,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Update only the UI layout configuration for a strategy."""
    strategy = update_strategy_layout(session, strategy_id, payload, current_user.id)
    return _serialize_strategy_with_live(session, strategy)


@router.get("/{strategy_id}/charts/{chart_id}/drawings", response_model=ChartDrawingsRead)
def read_strategy_chart_drawings_endpoint(
    strategy_id: int,
    chart_id: str,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_or_consultative_user),
):
    """Current drawings of one chart (lettura leggera per il push ``drawings_changed``).
    Accetta anche il token consultivo dell'agente (draw_on_chart), come PATCH /strategies/{id}."""
    from app.services.strategy_service import read_strategy_chart_drawings
    drawings = read_strategy_chart_drawings(session, strategy_id, chart_id, current_user.id)
    return ChartDrawingsRead(chart_id=chart_id, drawings=drawings)


@router.patch("/{strategy_id}/charts/{chart_id}/drawings", response_model=ChartDrawingsRead)
def patch_strategy_chart_drawings_endpoint(
    strategy_id: int,
    chart_id: str,
    payload: ChartDrawingsPatch,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_or_consultative_user),
):
    """Incremental edit (deletions by id/group/author, then upsert by id): the
    agent's ``draw_on_chart`` and the FE deletion of agent drawings."""
    from app.services.strategy_service import patch_strategy_chart_drawings
    drawings = patch_strategy_chart_drawings(session, strategy_id, chart_id, payload, current_user.id)
    return ChartDrawingsRead(chart_id=chart_id, drawings=drawings)


@router.put("/{strategy_id}/charts/{chart_id}/drawings", response_model=ChartDrawingsRead)
def update_strategy_chart_drawings_endpoint(
    strategy_id: int,
    chart_id: str,
    payload: ChartDrawingsUpdate,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Replace the user drawings of one chart of the design strategy.

    Dedicated write path so chart annotations never go through the full
    strategy update: no name/entitlement checks, no rule normalisation.
    Live sessions and backtests have their own endpoints (drawings made
    during a run stay on that run's snapshot).
    """
    drawings = update_strategy_chart_drawings(session, strategy_id, chart_id, payload, current_user.id)
    return ChartDrawingsRead(chart_id=chart_id, drawings=drawings)


# ─── CHAT ENDPOINTS ───


@router.get("/{strategy_id}/chats", response_model=list[ChatRead])
def list_strategy_chats_endpoint(
    strategy_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """List all chats for a strategy."""
    return list_strategy_chats(session, strategy_id, current_user.id)


@router.post("/{strategy_id}/chats", response_model=ChatRead)
def create_strategy_chat_endpoint(
    strategy_id: int,
    payload: ChatCreate,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Create a new chat for a strategy."""
    return create_strategy_chat(session, strategy_id, payload, current_user.id)


@router.get("/{strategy_id}/chats/{chat_id}", response_model=ChatRead)
def get_strategy_chat_endpoint(
    strategy_id: int,
    chat_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Get a specific chat for a strategy."""
    return get_strategy_chat(session, strategy_id, chat_id, current_user.id)


@router.patch("/{strategy_id}/chats/{chat_id}", response_model=ChatRead)
def update_strategy_chat_endpoint(
    strategy_id: int,
    chat_id: int,
    payload: ChatCreate,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Update a chat for a strategy."""
    return update_strategy_chat(session, strategy_id, chat_id, payload, current_user.id)


@router.delete("/{strategy_id}/chats/{chat_id}")
def delete_strategy_chat_endpoint(
    strategy_id: int,
    chat_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Delete a chat from a strategy."""
    delete_strategy_chat(session, strategy_id, chat_id, current_user.id)
    return {"status": "ok"}


# ─── RULE TRIGGER ENDPOINTS ───


@router.post("/trigger-agent", response_model=RuleTriggerResponse)
def trigger_agent_endpoint(
    payload: RuleTriggerRequest,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Trigger an agent webhook when an ask_agent rule is activated.
    
    This endpoint is called during backtest execution when a rule with
    action='ask_agent' has its conditions satisfied.
    
    The rule_context should contain:
    - rule_name: Name of the triggered rule
    - timestamp: When the rule was triggered
    - bar_data: Current bar OHLCV data
    - indicators: Current indicator values
    - position: Current position info
    - conditions_matched: List of matched conditions
    """
    result = trigger_rule_agent(
        session=session,
        agent_id=payload.agent_id,
        chat_id=payload.chat_id,
        rule_context=payload.rule_context,
        webhook_url=payload.webhook_url,
        user_id=current_user.id,
    )
    return RuleTriggerResponse(status="ok", agent_response=result)
