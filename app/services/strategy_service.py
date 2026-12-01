from __future__ import annotations
from edgewalker_platform.brokers import default_position_accounting_mode, source_names

import copy
import logging
import math
import re
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, cast

import httpx
from fastapi import HTTPException, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import selectinload
from sqlmodel import Session, select

from app.core.actor import current_actor_dict
from app.core.config import settings
from app.models.agent import Agent, Chat
from app.models.connection import Account, Connection
from app.models.n8n_chat_history import N8nChatHistory
from app.models.strategy import (
    BacktestResult,
    BacktestStatus,
    BacktestTrade,
    BacktestTrial,
    LiveStatus,
    PRELOADED_LIVE_KEY,
    Strategy,
    StrategyLive,
)
from app.schemas.agent import build_agent_persona_block
from app.services.drawing_events import publish_drawings_changed
from app.schemas.strategy import (
    StrategyCreate,
    StrategyUpdate,
    BacktestCreate,
    BacktestExplorationCreate,
    BacktestUpdate,
    TradeCreate,
    LayoutConfigUpdate,
    ChartDrawingsPatch,
    ChartDrawingsUpdate,
    MAX_AGENT_DRAWINGS_PER_CHART,
    MAX_DRAWINGS_PER_CHART,
)
from app.schemas.chat import ChatCreate
from app.services.agent_service import require_hosted_agent
from app.services.chat_service import stamp_unattributed_agent_rows
from app.services.entitlement_service import (
    assert_indicator_count,
    assert_within,
    check_ai_budget,
    get_effective_limits,
)
from app.services.limits import LimitKey
from app.services.onboarding_state import require_active_account, require_configured_account
from app.services.agent_webhook import agent_webhook_url
from app.services.n8n_auth import (
    build_n8n_api_auth_metadata,
    build_n8n_backend_api_metadata,
    build_n8n_webhook_auth_headers,
    issue_n8n_api_access_token,
    issue_n8n_webhook_auth_token,
)
from app.utils.auth_utils import create_user_delegated_token
from app.utils.timeframes import normalize_simulation_timeframe
from edgewalker_platform.rules_dsl import bulk_mode_problems, validate_definition
from edgewalker_platform.exploration import (
    DEFAULT_OOS_FRACTION,
    ExplorationError,
    apply_values,
    explorable_parameters,
    parse_space,
)

if TYPE_CHECKING:
    from sqlmodel import Session

logger = logging.getLogger(__name__)


def _coerce_position_accounting_mode(value: Any) -> str | None:
    text = str(value or "").strip().lower().replace("-", "_")
    if not text:
        return None
    aliases = {
        "net": "netting",
        "netting": "netting",
        "hedge": "hedging",
        "hedging": "hedging",
        "dual_side": "hedging",
        "ticket": "ticket_based",
        "ticket_based": "ticket_based",
        "position_id": "ticket_based",
    }
    return aliases.get(text)


def _resolve_backtest_position_accounting_mode(connection: Connection | None) -> str:
    config = connection.config if connection and isinstance(connection.config, dict) else {}
    for key in ("position_accounting_mode", "accounting_mode", "position_mode"):
        mode = _coerce_position_accounting_mode(config.get(key))
        if mode:
            return mode
    broker_type = str(connection.broker_type if connection else "").strip().lower()
    return default_position_accounting_mode(broker_type)


def _with_backtest_accounting_snapshot(
    config: Any,
    *,
    broker_type: str,
    position_accounting_mode: str,
    contract_multiplier: float | None = None,
) -> Any:
    if not isinstance(config, dict):
        return config
    snapshot = dict(config)
    backtest_cfg = dict(snapshot.get("backtest") or {}) if isinstance(snapshot.get("backtest"), dict) else {}
    backtest_cfg["broker_type"] = broker_type
    backtest_cfg["position_accounting_mode"] = position_accounting_mode
    if contract_multiplier is not None and contract_multiplier > 0:
        # Money P&L = price diff x qty x multiplier; pinned so the coordinator,
        # the runner and any re-run price the same contract (see contract_multiplier.py).
        backtest_cfg["contract_multiplier"] = float(contract_multiplier)
    snapshot["backtest"] = backtest_cfg
    return snapshot

_INDICATOR_OUTPUT_NAME_MAP = {
    "upperband": "upper",
    "middleband": "middle",
    "lowerband": "lower",
    "macdsignal": "signal",
    "macdhist": "histogram",
}

_INDICATOR_FIELD_PATTERN = re.compile(
    r"\b(?P<namespace>prev_indicators|indicators)\."
    r"(?P<name>[A-Za-z0-9_-]+)\."
    r"(?P<output>upperband|middleband|lowerband|macdsignal|macdhist)\b",
    re.IGNORECASE,
)


def _normalize_indicator_field_reference(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        output = match.group("output").lower()
        mapped_output = _INDICATOR_OUTPUT_NAME_MAP.get(output)
        if not mapped_output:
            return match.group(0)
        return f"{match.group('namespace')}.{match.group('name')}.{mapped_output}"

    return _INDICATOR_FIELD_PATTERN.sub(replace, value)


def _normalize_strategy_indicator_field_references(value: Any) -> Any:
    if isinstance(value, str):
        return _normalize_indicator_field_reference(value)
    if isinstance(value, list):
        items = cast(list[Any], value)
        return [_normalize_strategy_indicator_field_references(item) for item in items]
    if isinstance(value, dict):
        mapping = cast(dict[str, Any], value)
        return {
            key: _normalize_strategy_indicator_field_references(item)
            for key, item in mapping.items()
        }
    return value


def _reject_unsupported_in_bulk(definition: Any) -> None:
    """A bulk backtest (``mode = "bulk"``) evaluates rules on the primary
    chart's closed bars: refuse at creation what it cannot run faithfully,
    instead of failing the run after the data has been downloaded."""
    if not isinstance(definition, dict):
        return
    problems = bulk_mode_problems(definition)
    if problems:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Strategia non eseguibile in modalità massiva: " + "; ".join(problems),
        )


def _reject_invalid_rules(definition: Any) -> None:
    """A rule reading a chart or an indicator that does not exist never fires,
    silently: refuse to store such a definition (same checks the runner logs)."""
    if not isinstance(definition, dict):
        return
    problems = validate_definition(definition) + rule_size_problems(definition)
    if problems:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Regole non valide: " + "; ".join(problems),
        )


def rule_size_problems(definition: dict[str, Any]) -> list[str]:
    """Entry rules whose ``size`` can never open a trade.

    The runtime refuses an entry whose quantity is not positive: an explicit
    null, a non-positive or non-finite number, an empty expression. A missing
    ``size`` is the default (1) and a non-empty string is an expression,
    resolved bar by bar.
    """
    strategy = definition.get("strategy") if isinstance(definition.get("strategy"), dict) else definition
    rules = strategy.get("rules")
    problems: list[str] = []
    for idx, rule in enumerate(rules if isinstance(rules, list) else []):
        if not isinstance(rule, dict) or "size" not in rule:
            continue
        if str(rule.get("action") or "").lower() not in ("buy", "sell", "long", "short"):
            continue
        size = rule["size"]
        if isinstance(size, str):
            valid = bool(size.strip())
        else:
            valid = isinstance(size, (int, float)) and not isinstance(size, bool) and math.isfinite(size) and size > 0
        if not valid:
            name = str(rule.get("name") or f"#{idx + 1}")
            problems.append(f"rule '{name}': size {size!r} must be a positive number or an expression")
    return problems


def _strip_rule_chat_ids(value: Any) -> Any:
    """Remove the legacy per-rule ``chat_id`` from a strategy definition.

    The chat/session an ask_agent rule talks to is a run-context property
    (live -> ``strategy_live.chat``, backtest -> the dedicated backtest chat),
    never a rule-level one. Older definitions may still carry a design-time
    ``chat_id`` on rules; strip it so it never leaks into the runner config and
    hijacks the run's dedicated chat. ``agent_id`` (which agent answers) stays.
    """
    if isinstance(value, list):
        items = cast(list[Any], value)
        return [_strip_rule_chat_ids(item) for item in items]
    if isinstance(value, dict):
        mapping = cast(dict[str, Any], value)
        is_rule = "action" in mapping and "conditions" in mapping
        return {
            key: _strip_rule_chat_ids(item)
            for key, item in mapping.items()
            if not (is_rule and key == "chat_id")
        }
    return value


def _get_owned_agent(
    session: Session,
    agent_id: int,
    user_id: int | None = None,
    *,
    role: str = "manager",
) -> Agent:
    """The user's agent, which must be *hosted*: every caller binds the agent
    to a run (manager of the strategy, a live or a backtest, answerer of an
    ``ask_agent`` rule) and in v1 only hosted agents run strategies."""
    agent = session.get(Agent, agent_id)
    if not agent or (user_id is not None and agent.user_id != user_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Agent with id {agent_id} not found",
        )
    return require_hosted_agent(agent, role=role)


def _rule_agent_ids(definition: Any) -> set[int]:
    """The ``agent_id`` values referenced by the rules of a definition
    (``ask_agent`` rules, both wrapped and bare shapes)."""
    if not isinstance(definition, dict):
        return set()
    strategy = definition.get("strategy") if isinstance(definition.get("strategy"), dict) else definition
    rules = strategy.get("rules") if isinstance(strategy, dict) else None
    found: set[int] = set()
    for rule in rules or []:
        if not isinstance(rule, dict):
            continue
        raw = rule.get("agent_id")
        if raw in (None, "", 0):
            continue
        try:
            found.add(int(raw))
        except (TypeError, ValueError):
            continue
    return found


def _reject_external_rule_agents(session: Session, definition: Any, user_id: int | None) -> None:
    """An ``ask_agent`` rule delegates a trading decision to an agent at
    runtime: only a hosted agent can answer it (decision D1)."""
    for agent_id in sorted(_rule_agent_ids(definition)):
        _get_owned_agent(session, agent_id, user_id, role="agent of an ask_agent rule")


def _get_owned_connection(session: Session, connection_id: int, user_id: int | None = None) -> Connection:
    connection = session.get(Connection, connection_id)
    if not connection or (user_id is not None and connection.user_id != user_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Connection with id {connection_id} not found",
        )
    return connection


def _get_owned_account(session: Session, account_id: int, user_id: int | None = None) -> Account:
    """Account ownership is resolved through its connection (accounts have no user_id)."""
    account = session.get(Account, account_id)
    connection = session.get(Connection, account.connection_id) if account else None
    if not account or not connection or (user_id is not None and connection.user_id != user_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Account with id {account_id} not found",
        )
    return account


def _chat_session_id(chat: Chat) -> str:
    if chat.n8n_session_id:
        return chat.n8n_session_id
    if chat.id is not None:
        return str(chat.id)
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Chat session id is not available",
    )


def _build_rule_trigger_chat_input(rule_context: dict) -> str:
    rule_name = str(rule_context.get("rule_name") or "ask_agent")
    timestamp = rule_context.get("timestamp")
    conditions = rule_context.get("conditions_matched")

    parts = [f"Rule '{rule_name}' triggered."]
    if timestamp:
        parts.append(f"Timestamp: {timestamp}.")
    if isinstance(conditions, list) and conditions:
        matched = ", ".join(str(condition) for condition in conditions[:5])
        parts.append(f"Matched conditions: {matched}.")
    parts.append("Review metadata.rule_context and decide the next action.")
    return " ".join(parts)


def _load_chat_with_agent(session: Session, chat_id: int) -> Chat:
    chat = session.exec(
        select(Chat)
        .options(selectinload(Chat.agent))
        .where(Chat.id == chat_id)
    ).first()
    if not chat:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat not found")
    return chat


def resolve_strategy_manager_agent_id(
    session: Session,
    strategy_id: int,
    *,
    live_session: StrategyLive | None = None,
    user_id: int | None = None,
) -> int | None:
    """Resolve the effective manager agent for a strategy/live session.

    A live session uses its own snapshot (taken at start); otherwise the
    strategy's design-time manager agent. No further inference: the agent set
    in design IS the agent of the run.
    """
    if live_session and live_session.manager_agent_id is not None:
        return live_session.manager_agent_id

    strategy = get_strategy(session, strategy_id, user_id)
    return strategy.manager_agent_id


DEFAULT_STRATEGY_NAME = "Nuova strategia"

# Self-learning degree of a backtest (BacktestCreate.learning_mode). The
# default learns once, on the whole run: per-trade reviews tend to turn every
# losing trade into an over-specific rule.
LEARNING_MODES = ("off", "per_trade", "end_of_run")
DEFAULT_LEARNING_MODE = "end_of_run"


def _placeholder_strategy_name(session: Session, user_id: int, account_id: int) -> str:
    """Unique placeholder for a strategy created without a name.

    The design agent is expected to rename it as soon as it understands the
    idea; until then the user sees "Nuova strategia", "Nuova strategia 2", ...
    (unique per (user, account) because of uq_strategies_user_account_name).
    """
    return _unique_strategy_name(session, user_id, account_id, DEFAULT_STRATEGY_NAME, style="number")


def _strategy_name_taken(
    session: Session,
    user_id: int,
    account_id: int,
    name: str,
    *,
    exclude_id: int | None = None,
) -> bool:
    """True when ``name`` already belongs to another strategy of the same user
    on the same account (the uniqueness scope since migr. 053)."""
    stmt = (
        select(Strategy.id)
        .where(Strategy.user_id == user_id)
        .where(Strategy.account_id == account_id)
        .where(Strategy.name == name)
    )
    if exclude_id is not None:
        stmt = stmt.where(Strategy.id != exclude_id)
    return session.exec(stmt).first() is not None


def _unique_strategy_name(
    session: Session,
    user_id: int,
    account_id: int,
    base: str,
    *,
    style: str = "copy",
) -> str:
    """First free name derived from ``base`` on the target account.

    style="number": base, "base 2", "base 3", ... (placeholders).
    style="copy":   base, "base (copia)", "base (copia 2)", ... (duplicates).
    Names are capped at 60 chars (StrategyCreate.name) by trimming the base.
    """
    max_len = 60
    taken = set(
        session.exec(
            select(Strategy.name)
            .where(Strategy.user_id == user_id)
            .where(Strategy.account_id == account_id)
            .where(Strategy.name.like(f"{base}%"))  # type: ignore[attr-defined]
        ).all()
    )
    if base not in taken:
        return base
    n = 2
    while True:
        suffix = f" {n}" if style == "number" else (" (copia)" if n == 2 else f" (copia {n})")
        candidate = f"{base[: max_len - len(suffix)].rstrip()}{suffix}"
        if candidate not in taken:
            return candidate
        n += 1


def create_strategy(session: Session, payload: StrategyCreate, user_id: int) -> Strategy:
    # Plan limits (HTTP 402 with a structured detail on violation): number of
    # strategies owned and indicators inside this one.
    assert_within(session, user_id, LimitKey.STRATEGIES_MAX)
    assert_indicator_count(session, user_id, payload.definition)
    _reject_invalid_rules(payload.definition)

    account = _get_owned_account(session, payload.account_id, user_id)
    require_configured_account(account)
    require_active_account(account)

    name = (payload.name or "").strip()
    if not name:
        name = _placeholder_strategy_name(session, user_id, account.id)

    if _strategy_name_taken(session, user_id, account.id, name):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Strategy name already exists on this account",
        )

    if payload.manager_agent_id is not None:
        _get_owned_agent(session, payload.manager_agent_id, user_id)
    _reject_external_rule_agents(session, payload.definition, user_id)

    now = datetime.now(timezone.utc)
    strategy = Strategy(
        user_id=user_id,
        name=name,
        definition=_strip_rule_chat_ids(
            _normalize_strategy_indicator_field_references(payload.definition)
        ),
        manager_agent_id=payload.manager_agent_id,
        account_id=account.id,
        connection_id=account.connection_id,
        created_at=now,
        updated_at=now,
        updated_by=current_actor_dict(),
    )
    session.add(strategy)
    session.commit()
    session.refresh(strategy)
    return strategy


def list_strategies(session: Session, user_id: int) -> list[Strategy]:
    """The user's strategies, newest first, each with its active live session.

    ``live_sessions`` is deliberately NOT loaded: the history grows without
    bound and every row carries JSONB snapshots (definition, layout, metrics).
    The active session of each strategy comes from one query and is handed to
    ``Strategy.live`` through ``PRELOADED_LIVE_KEY``.
    """
    stmt = select(Strategy).options(
        selectinload(Strategy.chats),
        selectinload(Strategy.account).selectinload(Account.connection),
    ).where(Strategy.user_id == user_id).order_by(Strategy.id.desc())
    strategies = list(session.exec(stmt).all())
    strategy_ids = [s.id for s in strategies if s.id is not None]
    active_by_strategy: dict[int, StrategyLive] = {}
    if strategy_ids:
        active_rows = session.exec(
            select(StrategyLive)
            .where(StrategyLive.strategy_id.in_(strategy_ids))  # type: ignore[attr-defined]
            .where(StrategyLive.status.in_(LiveStatus.active_values()))  # type: ignore[attr-defined]
            .order_by(StrategyLive.id.desc())  # type: ignore[union-attr]
        ).all()
        for sl in active_rows:
            # Most recent active session wins, as in ``Strategy.live``.
            active_by_strategy.setdefault(sl.strategy_id, sl)
    for s in strategies:
        s.__dict__[PRELOADED_LIVE_KEY] = active_by_strategy.get(s.id)
    return strategies


def require_owned_strategy(session: Session, strategy_id: int, user_id: int) -> None:
    """404 unless the strategy exists and belongs to the user.

    Ownership check for endpoints that only need the id (performance, trades):
    ``get_strategy`` would hydrate chats and the whole live-session history
    (heavy JSONB rows) just to answer yes/no.
    """
    found = session.exec(
        select(Strategy.id).where(Strategy.id == strategy_id).where(Strategy.user_id == user_id)
    ).first()
    if found is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Strategy not found")


def get_strategy(session: Session, strategy_id: int, user_id: int | None = None) -> Strategy:
    stmt = select(Strategy).options(
        selectinload(Strategy.chats),
        selectinload(Strategy.live_sessions),
        selectinload(Strategy.account).selectinload(Account.connection),
    ).where(Strategy.id == strategy_id)
    if user_id is not None:
        stmt = stmt.where(Strategy.user_id == user_id)
    strategy = session.exec(stmt).first()
    if not strategy:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Strategy not found")
    return strategy


def update_strategy(session: Session, strategy_id: int, payload: StrategyUpdate, user_id: int | None = None) -> Strategy:
    strategy = get_strategy(session, strategy_id, user_id)

    if payload.name is not None and payload.name != strategy.name:
        name = (payload.name or "").strip()
        if not name:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Strategy name is required",
            )

        if _strategy_name_taken(session, strategy.user_id, strategy.account_id, name, exclude_id=strategy_id):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Strategy name already exists on this account",
            )
        strategy.name = name

    if payload.definition is not None:
        assert_indicator_count(session, strategy.user_id, payload.definition)
        _reject_invalid_rules(payload.definition)
        _reject_external_rule_agents(session, payload.definition, strategy.user_id)
        strategy.definition = preserve_agent_drawings(
            strategy.definition,
            _strip_rule_chat_ids(_normalize_strategy_indicator_field_references(payload.definition)),
        )

    if payload.layout_config is not None:
        strategy.layout_config = payload.layout_config

    if payload.manager_agent_id is not None:
        # Validate agent exists
        if payload.manager_agent_id != 0:  # 0 means unset
            _get_owned_agent(session, payload.manager_agent_id, strategy.user_id)
            strategy.manager_agent_id = payload.manager_agent_id
        else:
            strategy.manager_agent_id = None

    strategy.updated_at = datetime.now(timezone.utc)
    actor = current_actor_dict()
    if actor is not None:
        strategy.updated_by = actor

    session.add(strategy)
    session.commit()
    session.refresh(strategy)
    return strategy


def delete_strategy(session: Session, strategy_id: int, user_id: int | None = None) -> None:
    """Delete a strategy and everything hanging off it (cascade).

    Refused (409) while a live session is active: the cascade would drop the
    strategy_live row under a runner container that is still alive, leaving
    it orphaned. Stop the live first.
    """
    strategy = get_strategy(session, strategy_id, user_id)
    live = strategy.live
    if live is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Strategy has an active live session (#{live.id}, {live.status}): stop it before deleting",
        )
    session.delete(strategy)
    session.commit()


# ─── COPY ───


def _definition_symbols(definition: Any) -> list[str]:
    """Every symbol the definition trades or observes: ``strategy.symbol``
    (primary) plus ``strategy.charts[*].symbol`` (multi-chart DSL)."""
    if not isinstance(definition, dict):
        return []
    strat = definition.get("strategy")
    if not isinstance(strat, dict):
        return []
    out: list[str] = []
    primary = strat.get("symbol")
    if isinstance(primary, str) and primary.strip():
        out.append(primary.strip())
    charts = strat.get("charts")
    if isinstance(charts, list):
        for chart in charts:
            if isinstance(chart, dict):
                sym = chart.get("symbol")
                if isinstance(sym, str) and sym.strip() and sym.strip() not in out:
                    out.append(sym.strip())
    return out


def _symbol_warnings(
    session: Session,
    definition: Any,
    *,
    source_connection_id: int,
    target_connection: Connection,
) -> list[str]:
    """Best-effort check of the definition's symbols against the target
    datafeed. Same connection = nothing to check. Otherwise the symbols are
    looked up in the target connection's symbol cache: a symbol missing from
    a populated cache is reported; an empty cache only yields a generic
    "verify" warning when the broker differs. Never blocks the copy."""
    if target_connection.id == source_connection_id:
        return []
    symbols = _definition_symbols(definition)
    if not symbols:
        return []
    from app.models.marketdata import SymbolCache

    cached = set(
        session.exec(
            select(SymbolCache.symbol)
            .where(SymbolCache.connection_id == target_connection.id)
            .where(SymbolCache.symbol.in_([s.upper() for s in symbols]))  # type: ignore[attr-defined]
        ).all()
    )
    has_cache = session.exec(
        select(SymbolCache.id).where(SymbolCache.connection_id == target_connection.id).limit(1)
    ).first() is not None
    broker = str(target_connection.broker_type or "").lower() or "target"
    if not has_cache:
        source = session.get(Connection, source_connection_id)
        if source is not None and str(source.broker_type or "").lower() == broker:
            return []
        return [
            f"Simboli non verificati: la connessione di destinazione ({broker}) non ha un catalogo simboli. "
            f"Controlla {', '.join(symbols)} prima di lanciare."
        ]
    missing = [s for s in symbols if s.upper() not in cached]
    return [f"Simbolo '{s}' non trovato sul broker di destinazione ({broker})" for s in missing]


def copy_strategy(
    session: Session,
    strategy_id: int,
    user_id: int,
    *,
    target_account_id: int,
    name: str | None = None,
) -> tuple[Strategy, list[str]]:
    """Duplicate a strategy onto ``target_account_id`` (same account allowed).

    Copies the design (definition, layout, manager agent) and
    the agent lessons, orphaned of their backtest evidence. Never copies run
    history: live sessions, orders, fills, alerts, chats, backtests. The
    datafeed connection is derived from the target account.

    ``name`` explicit → 409 if taken on the target account; omitted → the
    original name, or "<name> (copia)", "(copia 2)"... when taken.
    Returns the new strategy and a list of non-blocking symbol warnings.
    """
    source = get_strategy(session, strategy_id, user_id)
    account = _get_owned_account(session, target_account_id, user_id)
    require_configured_account(account)
    connection = _get_owned_connection(session, account.connection_id, user_id)
    require_active_account(account, connection.name)

    assert_within(session, user_id, LimitKey.STRATEGIES_MAX)

    explicit = (name or "").strip()
    if explicit:
        if _strategy_name_taken(session, user_id, account.id, explicit):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Strategy name already exists on this account",
            )
        new_name = explicit
    else:
        new_name = _unique_strategy_name(session, user_id, account.id, source.name, style="copy")

    warnings = _symbol_warnings(
        session,
        source.definition,
        source_connection_id=source.connection_id,
        target_connection=connection,
    )

    now = datetime.now(timezone.utc)
    copy = Strategy(
        user_id=user_id,
        name=new_name,
        definition=source.definition,
        layout_config=source.layout_config,
        manager_agent_id=source.manager_agent_id,
        account_id=account.id,
        connection_id=account.connection_id,
        created_at=now,
        updated_at=now,
    )
    session.add(copy)
    try:
        session.flush()  # copy.id for the lessons
    except IntegrityError as exc:
        # Name race (two copies at once) or a stale DB constraint: report it
        # as a conflict instead of a 500 with the whole INSERT in the log.
        session.rollback()
        logger.warning("copy_strategy %s → account %s: %s", source.id, account.id, exc.orig)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Strategy name '{new_name}' conflicts with an existing one",
        ) from exc

    # The copy has no backtests to point at: the source's CURRENT playbook
    # becomes the copy's initial playbook (scope=strategy).
    from app.models.agent_lesson import AgentLesson
    from app.services import playbook_service

    lessons = playbook_service.current_rows(session, source, status_filter=None)
    for lesson in lessons:
        evidence = dict(lesson.evidence or {})
        evidence["copied_from"] = {
            "strategy_id": source.id,
            "lesson_id": lesson.id,
            "backtest_id": lesson.backtest_id,
        }
        session.add(
            AgentLesson(
                strategy_id=copy.id,
                user_id=user_id,
                lesson=lesson.lesson,
                context=lesson.context,
                status=lesson.status,
                confidence=lesson.confidence,
                source=lesson.source,
                backtest_id=None,  # orphaned on purpose: the backtests stay with the original
                evidence=evidence,
                scope=playbook_service.SCOPE_STRATEGY,
                created_at=now,
                updated_at=now,
            )
        )

    session.commit()
    return get_strategy(session, copy.id, user_id), warnings


# ─── PARAMETER EXPLORATION (docs/valutazione-esplorazione-parametri.md) ───

# ``parameters`` keys of a bulk run opened from a trial ("Apri come backtest"):
# the values written into the definition at launch, and where they came from.
DEFINITION_VALUES_KEY = "definition_values"
FROM_TRIAL_KEY = "from_trial"


def _definition_values_of(parameters: Any) -> dict[str, Any] | None:
    """The ``parameters.definition_values`` of a run, when it has any."""
    if not isinstance(parameters, dict):
        return None
    values = parameters.get(DEFINITION_VALUES_KEY)
    return dict(values) if isinstance(values, dict) and values else None


def _with_definition_values(definition: Any, values: dict[str, Any] | None) -> Any:
    """``definition`` with ``values`` written in (``apply_values``); the
    definition itself when there are none. ExplorationError propagates."""
    if not values or not isinstance(definition, dict):
        return definition
    return apply_values(definition, values)


def exploration_trials_cap(session: Session, user_id: int) -> int | None:
    """Trials per exploration the user's plan allows (None = unlimited)."""
    return get_effective_limits(session, user_id).value(LimitKey.BACKTEST_EXPLORATION_TRIALS_MAX)


def _exploration_request(
    session: Session,
    spec: Any,
    definition: Any,
    user_id: int,
) -> dict[str, Any]:
    """Validate an exploration asked at creation and return the request
    stored on the row (``exploration.request``).

    A grid larger than the plan cap is not refused: ``max_trials`` is the cap
    and the coordinator samples the grid, declaring it on the state. A grid
    within the cap stores its own size, so ``max_trials`` is always the
    number of trials planned (the backtest itself excluded).
    """
    raw = spec.model_dump(exclude_none=True) if hasattr(spec, "model_dump") else dict(spec or {})
    try:
        space = parse_space(raw, definition if isinstance(definition, dict) else {})
    except ExplorationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    cap = exploration_trials_cap(session, user_id)
    max_trials = space.grid_size if cap is None else min(int(cap), space.grid_size)
    asked = raw.get("max_trials")
    if isinstance(asked, int) and asked > 0:
        max_trials = min(max_trials, asked)
    return {
        "dimensions": list(raw.get("dimensions") or []),
        "oos_fraction": space.oos_fraction,
        "max_trials": max(int(max_trials), 1),
    }


def explorable_parameters_of(session: Session, strategy_id: int, user_id: int | None = None) -> dict[str, Any]:
    """``GET /strategies/{id}/explorable-parameters``: what an exploration of
    the strategy can vary (current values included) and the plan's cap."""
    strategy = get_strategy(session, strategy_id, user_id)
    definition = strategy.definition if isinstance(strategy.definition, dict) else {}
    return {
        "parameters": explorable_parameters(definition),
        "max_trials": exploration_trials_cap(session, strategy.user_id),
        "default_oos_fraction": DEFAULT_OOS_FRACTION,
    }


def list_backtest_trials(session: Session, backtest_id: int, user_id: int | None = None) -> list[BacktestTrial]:
    """Trials of a backtest's exploration, in ``trial_index`` order (0 = the
    backtest itself). No ranking: the order is the order of the space."""
    backtest = get_backtest(session, backtest_id, user_id)
    return list(
        session.exec(
            select(BacktestTrial)
            .where(BacktestTrial.backtest_id == backtest.id)
            .order_by(BacktestTrial.trial_index)
        ).all()
    )


def _get_trial(session: Session, backtest: BacktestResult, trial_index: int) -> BacktestTrial:
    trial = session.exec(
        select(BacktestTrial)
        .where(BacktestTrial.backtest_id == backtest.id)
        .where(BacktestTrial.trial_index == trial_index)
    ).first()
    if trial is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Trial not found")
    return trial


def _trial_values(trial: BacktestTrial) -> dict[str, Any]:
    return dict(trial.params) if isinstance(trial.params, dict) else {}


def _apply_trial_or_conflict(definition: Any, trial: BacktestTrial) -> dict[str, Any]:
    """The strategy definition with the trial's values; 409 when the strategy
    changed since the exploration and no longer has one of its parameters."""
    try:
        return apply_values(definition if isinstance(definition, dict) else {}, _trial_values(trial))
    except ExplorationError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "The strategy changed since the exploration: the values of trial "
                f"#{trial.trial_index} no longer fit it ({exc})."
            ),
        ) from exc


def open_trial_as_backtest(
    session: Session,
    backtest_id: int,
    trial_index: int,
    user_id: int | None = None,
) -> BacktestResult:
    """"Apri come backtest": a NEW bulk backtest with the inputs of the
    explored one (symbol, period, timeframes, capital, commission, source…)
    and the trial's values written in at launch
    (``parameters.definition_values``), no exploration. Started at once, like
    a retry. The source row and its trials are left untouched.

    It runs the definition the exploration ran on (the source row's
    ``config`` snapshot), not the strategy as it is now: a trial opened as a
    backtest must be that trial, also after the strategy was edited.
    """
    source_row = get_backtest(session, backtest_id, user_id)
    trial = _get_trial(session, source_row, trial_index)
    strategy = get_strategy(session, source_row.strategy_id, user_id)
    explored = source_row.config if isinstance(source_row.config, dict) and source_row.config else strategy.definition
    _apply_trial_or_conflict(explored, trial)

    params = source_row.parameters if isinstance(source_row.parameters, dict) else {}
    inherited = {
        k: v for k, v in params.items()
        if k not in {
            "lessons", "agent_reasoning", "agent_timeout_s", "on_agent_timeout",
            "agent_evaluation_request", DEFINITION_VALUES_KEY, FROM_TRIAL_KEY,
        }
    }
    inherited[DEFINITION_VALUES_KEY] = _trial_values(trial)
    inherited[FROM_TRIAL_KEY] = {"backtest_id": source_row.id, "trial_index": trial.trial_index}
    payload = BacktestCreate(
        symbol=source_row.symbol,
        start_date=source_row.start_date,
        end_date=source_row.end_date,
        lessons_from="none",
        source=source_row.source,
        timeframe=source_row.timeframe or "5m",
        simulation_timeframe=source_row.simulation_timeframe,
        mode="bulk",
        asset=source_row.asset or "stock",
        rth=_parse_bool(source_row.rth, default=True),
        ibkr_config=source_row.ibkr_config,
        exchange=source_row.exchange or "SMART",
        currency=source_row.currency or "USD",
        expiry=source_row.expiry,
        initial_capital=float(source_row.initial_capital if source_row.initial_capital is not None else 100_000.0),
        commission=float(source_row.commission or 0.0),
        parameters=inherited,
        config=explored if isinstance(explored, dict) else None,
        layout_config=source_row.layout_config if isinstance(source_row.layout_config, dict) else None,
    )
    created = create_backtest(session, source_row.strategy_id, payload, user_id)
    logger.info(
        "Backtest %d created from trial %d of backtest %d", created.id, trial.trial_index, source_row.id,
    )
    return run_backtest(session, created.id, user_id)


def apply_trial_to_strategy(
    session: Session,
    backtest_id: int,
    trial_index: int,
    user_id: int | None = None,
) -> Strategy:
    """"Applica alla strategia": write the trial's values into the strategy
    definition through the normal update path (validation, updated_by).
    Always an explicit user action, never automatic."""
    backtest = get_backtest(session, backtest_id, user_id)
    trial = _get_trial(session, backtest, trial_index)
    strategy = get_strategy(session, backtest.strategy_id, user_id)
    definition = _apply_trial_or_conflict(strategy.definition, trial)
    return update_strategy(session, strategy.id, StrategyUpdate(definition=definition), user_id)


def create_backtest(
    session: Session,
    strategy_id: int,
    payload: BacktestCreate,
    user_id: int | None = None,
) -> BacktestResult:
    """Create a new backtest with status=pending.
    
    Automatically snapshots the strategy definition into the config field
    so the backtest retains the exact configuration used at creation time.
    """
    strategy = get_strategy(session, strategy_id, user_id)
    require_configured_account(session.get(Account, strategy.account_id))
    allowed_sources = set(source_names())
    source = str(payload.source or "").strip().lower()
    connection_source = ""
    if strategy.connection_id is not None:
        connection = _get_owned_connection(session, strategy.connection_id, strategy.user_id)
        connection_source = str(connection.broker_type or "").strip().lower()
    if not source or (source == "ibkr" and connection_source not in {"", "ibkr"}):
        source = connection_source
    if source not in allowed_sources:
        source = "ibkr"
    
    bulk = payload.mode == "bulk"

    # Snapshot the manager agent used by this backtest instance. A bulk run
    # has none: no agent is ever called (ask_agent rules fire as a hold).
    resolved_agent_id = None if bulk else _resolve_backtest_agent_id(
        session, strategy, explicit_agent_id=payload.agent_id
    )
    if resolved_agent_id is not None:
        _get_owned_agent(session, resolved_agent_id, strategy.user_id)
    
    config_snapshot = _strip_rule_chat_ids(
        _normalize_strategy_indicator_field_references(
            payload.config if payload.config else strategy.definition
        )
    )
    if bulk:
        _reject_unsupported_in_bulk(config_snapshot)

    # Values written into the definition at launch (a run opened from an
    # exploration trial): refuse now what the launch could not apply.
    base_parameters = payload.parameters if isinstance(payload.parameters, dict) else {}
    try:
        run_definition = _with_definition_values(config_snapshot, _definition_values_of(base_parameters))
    except ExplorationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"parameters.{DEFINITION_VALUES_KEY}: {exc}",
        ) from exc

    exploration: dict[str, Any] | None = None
    if payload.exploration is not None:
        if not bulk:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="A parameter exploration needs a bulk backtest (mode 'bulk').",
            )
        # Validated on the definition the run will execute: the coordinator
        # parses the same space on the definition it is sent.
        exploration = {"request": _exploration_request(session, payload.exploration, run_definition, strategy.user_id)}

    # Playbook the run starts from (docs/valutazione-playbook-lezioni.md):
    # resolved now, copied into the run's own rows once the row has an id.
    from app.services import playbook_service

    lessons_from = payload.lessons_from
    if bulk or (lessons_from is None and not payload.use_lessons):
        # No agent in a bulk run: nobody reads lessons nor writes any.
        lessons_from = "none"
    input_meta, input_rows = playbook_service.resolve_input(session, strategy, lessons_from)
    lessons_meta: dict[str, Any] = {
        **input_meta,
        "enabled": True,
        "learning_mode": "off" if bulk else (payload.learning_mode or DEFAULT_LEARNING_MODE),
    }
    merged_parameters = {**base_parameters, "lessons": lessons_meta}
    if not bulk:
        if payload.agent_reasoning:
            merged_parameters["agent_reasoning"] = payload.agent_reasoning
        if payload.agent_timeout_s is not None:
            merged_parameters["agent_timeout_s"] = float(payload.agent_timeout_s)
        if payload.on_agent_timeout:
            merged_parameters["on_agent_timeout"] = payload.on_agent_timeout

    backtest = BacktestResult(
        strategy_id=strategy_id,
        agent_id=resolved_agent_id,
        # Required parameters
        symbol=payload.symbol,
        start_date=payload.start_date,
        end_date=payload.end_date,
        # Data source parameters
        source=source,
        timeframe=payload.timeframe,
        simulation_timeframe=normalize_simulation_timeframe(payload.simulation_timeframe, payload.timeframe),
        mode=payload.mode,
        exploration=exploration,
        asset=payload.asset,
        rth=payload.rth,
        # IBKR-specific parameters
        ibkr_config=payload.ibkr_config,
        exchange=payload.exchange,
        currency=payload.currency,
        expiry=payload.expiry,
        # Backtest execution parameters
        initial_capital=payload.initial_capital,
        commission=payload.commission,
        # Additional config overrides (+ lessons snapshot for A/B evaluation)
        parameters=merged_parameters,
        # Strategy configuration snapshot (explicit override or auto-capture)
        config=config_snapshot,
        # UI layout config (timezone, extended hours, etc.)
        layout_config=payload.layout_config,
        status=BacktestStatus.PENDING.value,
    )
    session.add(backtest)
    session.flush()
    copies = playbook_service.copy_into_run(session, backtest, input_rows)
    backtest.parameters = {
        **merged_parameters,
        "lessons": {
            **lessons_meta,
            "input_ids": [c.id for c in copies],
            "parent_ids": [c.parent_id for c in copies],
        },
    }
    session.add(backtest)
    # The chat is owned by the backtest (chat.backtest_id); no reverse column.
    _create_backtest_chat(session, strategy, backtest, resolved_agent_id)
    session.commit()
    session.refresh(backtest)
    return backtest


def list_backtests(session: Session, strategy_id: int, user_id: int | None = None) -> list[BacktestResult]:
    _ = get_strategy(session, strategy_id, user_id)
    return list(
        session.exec(
            select(BacktestResult)
            .where(BacktestResult.strategy_id == strategy_id)
            .order_by(BacktestResult.id.desc())
        ).all()
    )


# Scalar columns of the global backtests listing. The full row is never
# loaded here on purpose: ``metrics`` embeds the run ledger (one equity
# snapshot per replayed bar, tens of MB per run as JSON text), and ``config``
# / ``parameters`` are the strategy snapshot — none of it is shown in a list.
_BACKTEST_SUMMARY_COLUMNS = (
    BacktestResult.id,
    BacktestResult.strategy_id,
    BacktestResult.agent_id,
    BacktestResult.symbol,
    BacktestResult.start_date,
    BacktestResult.end_date,
    BacktestResult.source,
    BacktestResult.timeframe,
    BacktestResult.simulation_timeframe,
    BacktestResult.mode,
    BacktestResult.asset,
    BacktestResult.initial_capital,
    BacktestResult.commission,
    BacktestResult.status,
    BacktestResult.started_at,
    BacktestResult.completed_at,
    BacktestResult.error_message,
    BacktestResult.failure_kind,
    BacktestResult.retried_from_backtest_id,
    BacktestResult.return_pct,
    BacktestResult.sharpe_ratio,
    BacktestResult.max_drawdown_pct,
    BacktestResult.win_rate_pct,
    BacktestResult.profit_factor,
    BacktestResult.total_trades,
    BacktestResult.equity_final,
    BacktestResult.equity_peak,
    BacktestResult.created_at,
)


def list_all_backtests(
    session: Session,
    user_id: int,
    *,
    statuses: list[str] | None = None,
    strategy_id: int | None = None,
    symbol: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """List backtests across every strategy owned by the user, newest first.

    Returns ``(rows, total)`` where each row is a plain mapping with the
    ``BacktestSummary`` scalar fields plus ``strategy_name``,
    ``connection_id``, ``chat_id`` and ``agent_score_pct`` (the overall score
    of the agent's final evaluation, pulled out of the JSONB in SQL). ``total``
    is the filtered count before pagination.

    Only scalar columns are projected: the JSONB blobs (``metrics`` with the
    embedded ledger, ``config``, ``parameters``, ``agent_evaluation``) stay in
    the database — a page of 50 rows used to drag >100 MB of JSON through the
    driver to produce a 6 kB response.
    """
    from sqlalchemy import func

    def _filtered(stmt):
        stmt = stmt.join(Strategy, Strategy.id == BacktestResult.strategy_id).where(
            Strategy.user_id == user_id
        )
        if statuses:
            stmt = stmt.where(BacktestResult.status.in_(statuses))
        if strategy_id is not None:
            stmt = stmt.where(BacktestResult.strategy_id == strategy_id)
        if symbol:
            stmt = stmt.where(BacktestResult.symbol.ilike(f"%{symbol.strip()}%"))
        return stmt

    total = session.exec(
        select(func.count()).select_from(_filtered(select(BacktestResult.id)).subquery())
    ).one()

    # chat.backtest_id is unique (ux_chat_backtest_id), so the outer join
    # cannot multiply rows.
    query = (
        _filtered(
            select(
                *_BACKTEST_SUMMARY_COLUMNS,
                Strategy.name.label("strategy_name"),
                Strategy.connection_id.label("connection_id"),
                Chat.id.label("chat_id"),
                BacktestResult.agent_evaluation["score_pct"].as_float().label("agent_score_pct"),
                BacktestResult.metrics["agent_turns_timed_out"].as_integer().label("agent_turns_timed_out"),
                BacktestResult.exploration["state"]["status"].astext.label("exploration_status"),
                BacktestResult.exploration["state"]["total"].as_integer().label("_exploration_total"),
                BacktestResult.exploration["request"]["max_trials"].as_integer().label("_exploration_planned"),
                (BacktestResult.exploration["request"] != None).label("_exploration_requested"),  # noqa: E711
            )
        )
        .outerjoin(Chat, Chat.backtest_id == BacktestResult.id)
        .order_by(BacktestResult.id.desc())
        .limit(limit)
        .offset(offset)
    )
    rows = session.execute(query).mappings().all()
    return [_with_exploration_summary(dict(row)) for row in rows], int(total)


def _with_exploration_summary(row: dict[str, Any]) -> dict[str, Any]:
    """``exploration_trials`` of a listing row: the trials of its exploration,
    the backtest itself included (state.total + 1 once the trials started,
    else the planned count), None without an exploration."""
    total = row.pop("_exploration_total", None)
    planned = row.pop("_exploration_planned", None)
    requested = bool(row.pop("_exploration_requested", False))
    if total is not None:
        row["exploration_trials"] = int(total) + 1
    elif requested and planned is not None:
        row["exploration_trials"] = int(planned) + 1
    else:
        row["exploration_trials"] = None
    return row


def get_backtest(session: Session, backtest_id: int, user_id: int | None = None) -> BacktestResult:
    backtest = session.get(BacktestResult, backtest_id)
    if not backtest:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Backtest not found")
    if user_id is not None:
        _ = get_strategy(session, backtest.strategy_id, user_id)
    return backtest


def _resolve_backtest_agent_id(
    session: Session,
    strategy: Strategy,
    *,
    explicit_agent_id: int | None = None,
) -> int | None:
    """Resolve the manager agent for a backtest run.

    Prefer an explicit snapshot (``backtest.agent_id`` / ``payload.agent_id``),
    then fall back to the strategy's *effective* manager agent. The fallback
    delegates to ``resolve_strategy_manager_agent_id`` so a strategy that only
    configured its agent on the design chat (``strategy.manager_agent_id`` unset)
    still propagates that agent to the per-backtest chat — otherwise the runner
    cannot resolve the n8n webhook and alert→agent dispatch fails silently.
    """
    if explicit_agent_id is not None:
        return explicit_agent_id
    return resolve_strategy_manager_agent_id(
        session, strategy.id, user_id=strategy.user_id
    )


def _create_backtest_chat(
    session: Session,
    strategy: Strategy,
    backtest: BacktestResult,
    agent_id: int | None,
) -> Chat:
    if backtest.id is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Backtest id is not available",
        )

    chat = Chat(
        backtest_id=backtest.id,
        user_id=strategy.user_id,
        id_agent=agent_id,
        nome=f"Backtest #{backtest.id}",
        descrizione=f"Chat backtest {backtest.symbol} {backtest.start_date} - {backtest.end_date}",
        chat_type=Chat.ChatType.BACKTEST,
        created_at=datetime.now(timezone.utc),
    )
    session.add(chat)
    session.flush()
    logger.info("Created Backtest chat (id=%s) for backtest %s", chat.id, backtest.id)
    return chat


def get_or_create_backtest_chat(session: Session, backtest_id: int, user_id: int | None = None) -> Chat:
    """Get or create the dedicated chat for a single backtest instance."""
    backtest = get_backtest(session, backtest_id, user_id)
    strategy = get_strategy(session, backtest.strategy_id, user_id)
    resolved_agent_id = _resolve_backtest_agent_id(
        session, strategy, explicit_agent_id=backtest.agent_id
    )
    if resolved_agent_id is not None:
        _get_owned_agent(session, resolved_agent_id, strategy.user_id)

    existing = session.exec(
        select(Chat).where(Chat.backtest_id == backtest.id)
    ).first()
    if existing is not None:
        changed = False
        if existing.chat_type != Chat.ChatType.BACKTEST:
            existing.chat_type = Chat.ChatType.BACKTEST
            changed = True
        if existing.id_agent != resolved_agent_id:
            existing.id_agent = resolved_agent_id
            changed = True
        if backtest.agent_id is None and resolved_agent_id is not None:
            backtest.agent_id = resolved_agent_id
            session.add(backtest)
            changed = True
        if changed:
            session.add(existing)
            session.commit()
            session.refresh(existing)
        return _load_chat_with_agent(session, existing.id)

    chat = _create_backtest_chat(session, strategy, backtest, resolved_agent_id)
    if backtest.agent_id is None and resolved_agent_id is not None:
        backtest.agent_id = resolved_agent_id
        session.add(backtest)
    session.commit()
    session.refresh(chat)
    return _load_chat_with_agent(session, chat.id)


def run_backtest(session: Session, backtest_id: int, user_id: int | None = None) -> BacktestResult:
    """Start backtest execution by spawning strategy-runner in backtest mode.

    ``strategy-backtest`` is an always-on service. It prepares historical data,
    publishes ``bars:backtest-{id}``, receives simulated orders from the runner,
    and writes final results. The backend only starts the runner container.
    """
    from app.services.backtest_runner_service import backtest_runner_service

    backtest = get_backtest(session, backtest_id, user_id)

    if backtest.status != BacktestStatus.PENDING.value:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot run backtest with status '{backtest.status}'. Only 'pending' backtests can be run.",
        )

    # Resolve connection_id from the strategy
    strategy = get_strategy(session, backtest.strategy_id, user_id)
    require_configured_account(session.get(Account, strategy.account_id))
    connection_id = strategy.connection_id if strategy else None

    # Plan limit on concurrent backtests (row lock on the subscription so two
    # simultaneous /run calls cannot both pass with a cap of 1).
    assert_within(session, strategy.user_id, LimitKey.BACKTEST_CONCURRENT_MAX, lock=True)

    if not connection_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Strategy has no connection_id assigned. "
                "Assign a data connection to the strategy before running a backtest."
            ),
        )
    connection = _get_owned_connection(session, connection_id, strategy.user_id)
    broker_type = str(connection.broker_type or "").strip().lower()
    position_accounting_mode = _resolve_backtest_position_accounting_mode(connection)

    if backtest.mode == "bulk":
        return _run_bulk_backtest(
            session,
            backtest,
            strategy,
            connection,
            broker_type=broker_type,
            position_accounting_mode=position_accounting_mode,
        )

    try:
        backtest_chat = get_or_create_backtest_chat(session, backtest.id, user_id)
        runner_auth_token = create_user_delegated_token(
            session,
            user_id=strategy.user_id,
            audience=settings.RUNNER_TOKEN_AUDIENCE,
            purpose="runner_backend",
            extra_claims={
                "strategy_id": backtest.strategy_id,
                "backtest_id": backtest.id,
                "scopes": ["runner:read"],
            },
            no_expiry=True,
        )
        manager_webhook_auth_token: str | None = None
        manager_agent_id = backtest_chat.id_agent
        if manager_agent_id:
            manager_agent = session.get(Agent, manager_agent_id)
            if manager_agent:
                # The webhook URL is AGENT_WEBHOOK_URL (agent-svc) in the
                # runner env; only the auth token — which the runner cannot
                # mint — is minted here.
                manager_webhook_auth_token = create_user_delegated_token(
                    session,
                    user_id=strategy.user_id,
                    audience=settings.N8N_TOKEN_AUDIENCE,
                    purpose="n8n_runner_webhook",
                    extra_claims={
                        "agent_id": manager_agent.id_agent,
                        "chat_id": backtest_chat.id,
                        "strategy_id": backtest.strategy_id,
                        "backtest_id": backtest.id,
                    },
                    no_expiry=True,
                )

        strategy_config, contract_multiplier = _backtest_run_config(
            session,
            backtest,
            strategy,
            connection,
            broker_type=broker_type,
            position_accounting_mode=position_accounting_mode,
        )

        run_parameters = backtest.parameters if isinstance(backtest.parameters, dict) else {}
        lessons_cfg = run_parameters.get("lessons")
        raw_learning_mode = (
            str(lessons_cfg.get("learning_mode") or "").strip().lower()
            if isinstance(lessons_cfg, dict)
            else ""
        )
        learning_mode = raw_learning_mode if raw_learning_mode in LEARNING_MODES else DEFAULT_LEARNING_MODE
        raw_reasoning = str(run_parameters.get("agent_reasoning") or "").strip().lower()
        agent_reasoning = raw_reasoning if raw_reasoning in ("quick", "balanced", "deep") else None
        raw_agent_timeout = run_parameters.get("agent_timeout_s")
        agent_timeout_s = (
            float(raw_agent_timeout)
            if isinstance(raw_agent_timeout, (int, float)) and raw_agent_timeout > 0
            else None
        )
        on_agent_timeout = "fail" if str(run_parameters.get("on_agent_timeout") or "").lower() == "fail" else "continue"
        result = backtest_runner_service.start_backtest(
            backtest_id=backtest.id,
            connection_id=connection_id,
            strategy_id=backtest.strategy_id,
            strategy_config=strategy_config,
            symbol=backtest.symbol,
            timeframe=backtest.timeframe or "5m",
            simulation_timeframe=backtest.simulation_timeframe,
            broker_type=broker_type,
            position_accounting_mode=position_accounting_mode,
            contract_multiplier=contract_multiplier,
            backend_auth_token=runner_auth_token,
            manager_webhook_auth_token=manager_webhook_auth_token,
            manager_chat_session_id=_chat_session_id(backtest_chat),
            owner_user_id=strategy.user_id,
            learning_mode=learning_mode,
            agent_timeout_s=agent_timeout_s,
            agent_reasoning=agent_reasoning,
            on_agent_timeout=on_agent_timeout,
        )
        logger.info(
            "Started backtest runner for backtest %d: %s",
            backtest.id, result,
        )
        backtest.status = BacktestStatus.RUNNING.value
        backtest.started_at = datetime.now(timezone.utc)
        backtest.completed_at = None
        backtest.error_message = None
        session.add(backtest)
        session.commit()
        session.refresh(backtest)
    except RuntimeError as e:
        backtest.status = BacktestStatus.ERROR.value
        backtest.completed_at = datetime.now(timezone.utc)
        backtest.error_message = f"Failed to start backtest runner: {e}"
        session.add(backtest)
        session.commit()
        session.refresh(backtest)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to start backtest runner: {e}",
        )

    return backtest


def _backtest_run_config(
    session: Session,
    backtest: BacktestResult,
    strategy: Strategy,
    connection: Any,
    *,
    broker_type: str,
    position_accounting_mode: str,
) -> tuple[dict[str, Any], float | None]:
    """The strategy config a run executes, and its contract multiplier.

    Normalizes the snapshot taken at creation (field references, accounting
    mode of the connection, multiplier, pinned user indicators) and stores it
    back on the row when it changed. Shared by the two execution modes.
    """
    raw_strategy_config = backtest.config or strategy.definition
    strategy_config = _strip_rule_chat_ids(
        _normalize_strategy_indicator_field_references(raw_strategy_config)
    )
    # A run opened from an exploration trial: its values written into the
    # definition BEFORE the launch-time injections below (accounting
    # snapshot, ew_hash refs), which then land on the modified definition.
    try:
        strategy_config = _with_definition_values(strategy_config, _definition_values_of(backtest.parameters))
    except ExplorationError as exc:
        raise RuntimeError(f"parameters.{DEFINITION_VALUES_KEY} no longer fit the definition: {exc}") from exc
    from app.services.contract_multiplier import resolve_contract_multiplier

    contract_multiplier, multiplier_source = resolve_contract_multiplier(
        session,
        symbol=backtest.symbol,
        asset=backtest.asset,
        connection=connection,
        backtest_config=backtest.config,
        strategy_definition=strategy.definition,
    )
    logger.info(
        "Backtest %d contract multiplier for %s: %s (source=%s)",
        backtest.id, backtest.symbol, contract_multiplier, multiplier_source,
    )
    strategy_config = _with_backtest_accounting_snapshot(
        strategy_config,
        broker_type=broker_type,
        position_accounting_mode=position_accounting_mode,
        contract_multiplier=contract_multiplier,
    )
    # Pin user-defined indicators to their current valid version
    # (params.ew_hash) so the backtest resolves them by content hash.
    from app.services.indicator_ref_service import inject_user_indicator_refs

    strategy_config = inject_user_indicator_refs(strategy_config, strategy.user_id)
    if strategy_config != raw_strategy_config:
        backtest.config = strategy_config
        logger.info(
            "Normalized backtest %d config before the run",
            backtest.id,
        )
    return strategy_config, contract_multiplier


def _run_bulk_backtest(
    session: Session,
    backtest: BacktestResult,
    strategy: Strategy,
    connection: Any,
    *,
    broker_type: str,
    position_accounting_mode: str,
) -> BacktestResult:
    """Start a bulk run (``mode = "bulk"``): no runner container, no agent.

    The coordinator gets what a runner would have been started with (config,
    connection, accounting mode, multiplier) and applies the rules in-process
    over the whole period. No chat token, no agent webhook: nothing in a bulk
    run talks to an agent.
    """
    from app.services.backtest_runner_service import backtest_runner_service

    try:
        strategy_config, contract_multiplier = _backtest_run_config(
            session,
            backtest,
            strategy,
            connection,
            broker_type=broker_type,
            position_accounting_mode=position_accounting_mode,
        )
        _reject_unsupported_in_bulk(strategy_config)
        # RUNNING before the call: the coordinator writes the row too, as
        # soon as it accepts the run.
        backtest.status = BacktestStatus.RUNNING.value
        backtest.started_at = datetime.now(timezone.utc)
        backtest.completed_at = None
        backtest.error_message = None
        session.add(backtest)
        session.commit()
        result = backtest_runner_service.start_bulk_backtest(
            backtest_id=backtest.id,
            connection_id=strategy.connection_id,
            strategy_config=strategy_config,
            broker_type=broker_type,
            position_accounting_mode=position_accounting_mode,
            contract_multiplier=contract_multiplier,
        )
        logger.info("Started bulk backtest %d: %s", backtest.id, result)
        session.refresh(backtest)
    except RuntimeError as e:
        backtest.status = BacktestStatus.ERROR.value
        backtest.completed_at = datetime.now(timezone.utc)
        backtest.error_message = f"Failed to start bulk backtest: {e}"
        backtest.failure_kind = "start"
        session.add(backtest)
        session.commit()
        session.refresh(backtest)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to start bulk backtest: {e}",
        )
    return backtest


_RETRYABLE_STATUSES = {BacktestStatus.COMPLETED.value, BacktestStatus.FAILED.value, BacktestStatus.ERROR.value}


def _lessons_from_of(backtest: BacktestResult) -> str | int:
    """The playbook descriptor the run was created with, as a ``lessons_from``
    value: the retry starts from the SAME origin, with a fresh copy."""
    params = backtest.parameters if isinstance(backtest.parameters, dict) else {}
    lessons = params.get("lessons") if isinstance(params.get("lessons"), dict) else {}
    source = str(lessons.get("source") or "strategy")
    if source == "none":
        return "none"
    if source.startswith("backtest:") and lessons.get("source_backtest_id") is not None:
        return int(lessons["source_backtest_id"])
    return "strategy"


def retry_backtest(session: Session, backtest_id: int, user_id: int | None = None) -> BacktestResult:
    """"Riprova" (docs/valutazione-riavvio-backtest.md §3): a NEW backtest
    that repeats a finished one, then started.

    Same inputs, the same ``config`` snapshot (not re-captured from the
    strategy: a retry is the same experiment), the same playbook origin
    copied afresh, its own chat, id and events. The source row is left as
    it is: a failed run is a document, not something to overwrite.
    """
    source_row = get_backtest(session, backtest_id, user_id)
    if source_row.status not in _RETRYABLE_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot retry backtest with status '{source_row.status}': only a finished run can be repeated.",
        )
    params = source_row.parameters if isinstance(source_row.parameters, dict) else {}
    lessons = params.get("lessons") if isinstance(params.get("lessons"), dict) else {}
    # definition_values / from_trial are kept: a retry of a run opened from a
    # trial runs the same values again.
    inherited = {k: v for k, v in params.items() if k not in {"lessons", "agent_reasoning", "agent_timeout_s", "on_agent_timeout", "agent_evaluation_request"}}
    raw_timeout = params.get("agent_timeout_s")
    # The same exploration request (the plan cap is applied again).
    source_exploration = source_row.exploration if isinstance(source_row.exploration, dict) else {}
    exploration_request = source_exploration.get("request")
    exploration_payload = (
        BacktestExplorationCreate.model_validate(exploration_request)
        if source_row.mode == "bulk" and isinstance(exploration_request, dict)
        else None
    )
    payload = BacktestCreate(
        symbol=source_row.symbol,
        start_date=source_row.start_date,
        end_date=source_row.end_date,
        agent_id=source_row.agent_id,
        lessons_from=_lessons_from_of(source_row),
        learning_mode=lessons.get("learning_mode") if lessons.get("learning_mode") in LEARNING_MODES else None,
        agent_timeout_s=float(raw_timeout) if isinstance(raw_timeout, (int, float)) and 30 <= raw_timeout <= 570 else None,
        agent_reasoning=params.get("agent_reasoning") if params.get("agent_reasoning") in ("quick", "balanced", "deep") else None,
        on_agent_timeout=params.get("on_agent_timeout") if params.get("on_agent_timeout") in ("continue", "fail") else None,
        source=source_row.source,
        timeframe=source_row.timeframe or "5m",
        simulation_timeframe=source_row.simulation_timeframe,
        mode="bulk" if source_row.mode == "bulk" else "replay",
        asset=source_row.asset or "stock",
        rth=_parse_bool(source_row.rth, default=True),
        ibkr_config=source_row.ibkr_config,
        exchange=source_row.exchange or "SMART",
        currency=source_row.currency or "USD",
        expiry=source_row.expiry,
        initial_capital=float(source_row.initial_capital if source_row.initial_capital is not None else 100_000.0),
        commission=float(source_row.commission or 0.0),
        parameters=inherited or None,
        config=source_row.config if isinstance(source_row.config, dict) else None,
        layout_config=source_row.layout_config if isinstance(source_row.layout_config, dict) else None,
        exploration=exploration_payload,
    )
    created = create_backtest(session, source_row.strategy_id, payload, user_id)
    created.retried_from_backtest_id = source_row.id
    session.add(created)
    session.commit()
    session.refresh(created)
    logger.info("Backtest %d created as retry of %d", created.id, source_row.id)
    return run_backtest(session, created.id, user_id)


def _parse_bool(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def update_backtest(
    session: Session,
    backtest_id: int,
    payload: BacktestUpdate,
    user_id: int | None = None,
) -> BacktestResult:
    """Update backtest status and results."""
    backtest = get_backtest(session, backtest_id, user_id)
    
    if payload.status is not None:
        # Validate status transition
        valid_statuses = [s.value for s in BacktestStatus]
        if payload.status not in valid_statuses:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid status '{payload.status}'. Must be one of: {valid_statuses}",
            )
        backtest.status = payload.status
        
        # Set completed_at when transitioning to terminal state
        if payload.status in [BacktestStatus.COMPLETED.value, BacktestStatus.FAILED.value, BacktestStatus.ERROR.value]:
            backtest.completed_at = datetime.now(timezone.utc)
    
    if payload.error_message is not None:
        backtest.error_message = payload.error_message
    
    # Update typed metrics
    if payload.return_pct is not None:
        backtest.return_pct = payload.return_pct
    if payload.sharpe_ratio is not None:
        backtest.sharpe_ratio = payload.sharpe_ratio
    if payload.max_drawdown_pct is not None:
        backtest.max_drawdown_pct = payload.max_drawdown_pct
    if payload.win_rate_pct is not None:
        backtest.win_rate_pct = payload.win_rate_pct
    if payload.profit_factor is not None:
        backtest.profit_factor = payload.profit_factor
    if payload.total_trades is not None:
        backtest.total_trades = payload.total_trades
    if payload.equity_final is not None:
        backtest.equity_final = payload.equity_final
    if payload.equity_peak is not None:
        backtest.equity_peak = payload.equity_peak
    
    # Extra metrics JSONB
    if payload.metrics is not None:
        backtest.metrics = payload.metrics
    
    if payload.html_report_url is not None:
        backtest.html_report_url = payload.html_report_url
    
    if payload.layout_config is not None:
        backtest.layout_config = payload.layout_config
    
    session.add(backtest)
    session.commit()
    session.refresh(backtest)
    return backtest


def delete_backtest(session: Session, backtest_id: int, user_id: int | None = None) -> None:
    """Delete a backtest and all its trades (and the rows of its playbook)."""
    from app.services import playbook_service

    backtest = get_backtest(session, backtest_id, user_id)
    playbook_service.assert_backtest_not_referenced(session, backtest)
    session.delete(backtest)
    session.commit()


def update_strategy_layout(
    session: Session,
    strategy_id: int,
    payload: LayoutConfigUpdate,
    user_id: int | None = None,
) -> Strategy:
    """Update only the layout_config of a strategy."""
    strategy = get_strategy(session, strategy_id, user_id)
    strategy.layout_config = payload.layout_config
    session.add(strategy)
    session.commit()
    session.refresh(strategy)
    return strategy


def set_strategy_favorite(
    session: Session,
    strategy_id: int,
    is_favorite: bool,
    user_id: int | None = None,
) -> Strategy:
    """Star/unstar a strategy (migr. 071).

    A UI preference, not an edit: ``updated_at``/``updated_by`` are left
    alone so the "last changed" stamp keeps meaning a change to the strategy.
    Idempotent.
    """
    strategy = get_strategy(session, strategy_id, user_id)
    if strategy.is_favorite != is_favorite:
        strategy.is_favorite = is_favorite
        session.add(strategy)
        session.commit()
        session.refresh(strategy)
    return strategy


def _chart_entry_id(entry: Any, index: int) -> str:
    return str((entry or {}).get("id") or ("main" if index == 0 else f"chart-{index}")) if isinstance(entry, dict) else ""


def chart_drawings_of(definition: Any, chart_id: str) -> list[dict[str, Any]]:
    """Current drawings of one chart in a ``{"strategy": {...}}`` snapshot
    ([] for a legacy definition without charts[] and chart ``main``)."""
    strat = definition.get("strategy") if isinstance(definition, dict) else None
    charts = strat.get("charts") if isinstance(strat, dict) else None
    if not isinstance(charts, list) or not charts:
        if chart_id == "main" and isinstance(strat, dict):
            return []
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chart not found")
    for i, entry in enumerate(charts):
        if _chart_entry_id(entry, i) == chart_id:
            raw = entry.get("drawings")
            return [copy.deepcopy(d) for d in raw if isinstance(d, dict)] if isinstance(raw, list) else []
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chart not found")


def _drawing_author(d: dict[str, Any]) -> str:
    return "agent" if str(d.get("author") or "user") == "agent" else "user"


def _check_drawing_caps(drawings: list[dict[str, Any]]) -> None:
    if len(drawings) > MAX_DRAWINGS_PER_CHART:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail=f"Troppi disegni sul chart: massimo {MAX_DRAWINGS_PER_CHART}")
    agent_n = sum(1 for d in drawings if _drawing_author(d) == "agent")
    if agent_n > MAX_AGENT_DRAWINGS_PER_CHART:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail=f"Troppi disegni dell'agente sul chart: massimo {MAX_AGENT_DRAWINGS_PER_CHART}, "
                                   "cancella o sostituisci un gruppo")


def merge_chart_drawings_put(current: list[dict[str, Any]], incoming: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """PUT del trader: sostituisce i SUOI disegni; quelli dell'agente non
    inclusi nel payload restano (il FE potrebbe non averli ancora ricevuti).
    Cancellare un disegno dell'agente passa dal PATCH (``delete_ids``)."""
    incoming_ids = {str(d.get("id")) for d in incoming}
    kept_agent = [d for d in current if _drawing_author(d) == "agent" and str(d.get("id")) not in incoming_ids]
    merged = list(incoming) + kept_agent
    _check_drawing_caps(merged)
    return merged


def merge_chart_drawings_patch(current: list[dict[str, Any]], patch: ChartDrawingsPatch) -> list[dict[str, Any]]:
    """Cancellazioni (id, gruppo, autore) poi upsert per id, in quest'ordine:
    cosi' ``delete_group + upsert`` sostituisce un gruppo in un colpo solo."""
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    delete_ids = {str(i) for i in patch.delete_ids}
    kept: list[dict[str, Any]] = []
    for d in current:
        if str(d.get("id")) in delete_ids:
            continue
        if patch.delete_group is not None and str(d.get("group") or "") == patch.delete_group:
            continue
        if patch.delete_author is not None and _drawing_author(d) == patch.delete_author:
            continue
        kept.append(d)
    by_id = {str(d.get("id")): i for i, d in enumerate(kept)}
    for item in patch.upsert:
        d = item.model_dump(exclude_none=True)
        d["updated_at"] = now_ms
        i = by_id.get(d["id"])
        if i is None:
            d.setdefault("created_at", now_ms)
            by_id[d["id"]] = len(kept)
            kept.append(d)
        else:
            d.setdefault("created_at", kept[i].get("created_at") or now_ms)
            kept[i] = d
    _check_drawing_caps(kept)
    return kept


def preserve_agent_drawings(old_definition: Any, new_definition: Any) -> Any:
    """Update integrale della definition (design): i disegni ``author=agent``
    gia' salvati su un chart rientrano se il nuovo JSON non li porta, cosi'
    l'autosave della bozza non cancella cio' che l'agente ha appena tracciato."""
    old_strat = old_definition.get("strategy") if isinstance(old_definition, dict) else None
    new_strat = new_definition.get("strategy") if isinstance(new_definition, dict) else None
    old_charts = old_strat.get("charts") if isinstance(old_strat, dict) else None
    new_charts = new_strat.get("charts") if isinstance(new_strat, dict) else None
    if not isinstance(old_charts, list) or not isinstance(new_charts, list):
        return new_definition
    agent_by_chart: dict[str, list[dict[str, Any]]] = {}
    for i, entry in enumerate(old_charts):
        if not isinstance(entry, dict):
            continue
        raw = entry.get("drawings")
        agent = [d for d in raw if isinstance(d, dict) and _drawing_author(d) == "agent"] if isinstance(raw, list) else []
        if agent:
            agent_by_chart[_chart_entry_id(entry, i)] = agent
    if not agent_by_chart:
        return new_definition
    for i, entry in enumerate(new_charts):
        if not isinstance(entry, dict):
            continue
        agent = agent_by_chart.get(_chart_entry_id(entry, i))
        if not agent:
            continue
        raw = entry.get("drawings")
        current = [d for d in raw if isinstance(d, dict)] if isinstance(raw, list) else []
        ids = {str(d.get("id")) for d in current}
        entry["drawings"] = current + [copy.deepcopy(d) for d in agent if str(d.get("id")) not in ids]
    return new_definition


def _definition_with_chart_drawings(definition: Any, chart_id: str, drawings: list[dict[str, Any]]) -> dict[str, Any]:
    """Return a copy of *definition* with ``strategy.charts[chart_id].drawings`` replaced.

    Shared by the strategy (design), live-session and backtest write paths:
    the three JSONB snapshots have the same ``{"strategy": {...}}`` shape.
    A legacy definition without ``charts[]`` gets the primary chart
    materialised from the flat fields when ``chart_id == "main"`` (the same
    fallback the runner applies).  Any other unknown chart id is a 404.
    """
    definition = copy.deepcopy(definition) if isinstance(definition, dict) else None
    strat = definition.get("strategy") if isinstance(definition, dict) else None
    if not isinstance(strat, dict):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Definition has no 'strategy' object",
        )

    charts = strat.get("charts")
    if not isinstance(charts, list) or not charts:
        if chart_id != "main":
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chart not found")
        charts = [{
            "id": "main",
            "symbol": strat.get("symbol") or "",
            "timeframe": strat.get("timeframe") or "5m",
            "indicators": list(strat.get("indicators") or []),
            **({"asset": strat["asset"]} if strat.get("asset") else {}),
            **({"history_depth_days": strat["history_depth_days"]} if strat.get("history_depth_days") else {}),
        }]
        strat["charts"] = charts

    target: dict[str, Any] | None = None
    for i, entry in enumerate(charts):
        if not isinstance(entry, dict):
            continue
        entry_id = str(entry.get("id") or ("main" if i == 0 else f"chart-{i}"))
        if entry_id == chart_id:
            target = entry
            break
    if target is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chart not found")

    if drawings:
        target["drawings"] = drawings
    else:
        target.pop("drawings", None)
    return definition  # type: ignore[return-value]



def _lock_for_drawings(session: Session, model: Any, row_id: int) -> Any:
    """Re-read one row ``FOR UPDATE`` inside the current transaction.

    The drawings endpoints are read-modify-write on a JSONB column: two
    concurrent PATCHes on different charts of the same session (the agent
    draws on two charts in one turn, the calls run in parallel) both read
    the definition, each merged its chart and the last commit clobbered the
    other (live 545, 07/11/2026: the ``main`` drawings vanished). The row
    lock serialises them and ``populate_existing`` makes the second caller
    see the first one's definition. SQLite (tests) ignores FOR UPDATE.
    """
    stmt = select(model).where(model.id == row_id).with_for_update().execution_options(populate_existing=True)
    return session.exec(stmt).first()

def update_strategy_chart_drawings(
    session: Session,
    strategy_id: int,
    chart_id: str,
    payload: ChartDrawingsUpdate,
    user_id: int | None = None,
) -> list[dict[str, Any]]:
    """Replace the drawings of one chart of the *design* strategy.

    Dedicated write path: the definition is patched in place without going
    through the full strategy update (name checks, indicator entitlement,
    rule normalisation).  Live sessions and backtests keep their own
    drawings on their frozen snapshot (see :func:`update_live_chart_drawings`
    and :func:`update_backtest_chart_drawings`); a new run starts with a
    copy of the design drawings because the snapshot copies the definition.
    """
    strategy = get_strategy(session, strategy_id, user_id)
    strategy = _lock_for_drawings(session, Strategy, strategy.id) or strategy
    drawings = merge_chart_drawings_put(
        chart_drawings_of(strategy.definition, chart_id), [d.model_dump(exclude_none=True) for d in payload.drawings],
    )
    # New top-level object: SQLAlchemy sees the JSONB column as changed.
    strategy.definition = _definition_with_chart_drawings(strategy.definition, chart_id, drawings)
    strategy.updated_at = datetime.now(timezone.utc)
    session.add(strategy)
    session.commit()
    publish_drawings_changed(strategy.user_id, "strategy", strategy.id, chart_id)
    session.refresh(strategy)
    return drawings


def update_live_chart_drawings(
    session: Session,
    live_id: int,
    chart_id: str,
    payload: ChartDrawingsUpdate,
    user_id: int | None = None,
) -> list[dict[str, Any]]:
    """Replace the drawings of one chart on a live session's frozen definition.

    Drawings made while trading live belong to that session, not to the
    design: the agent workflow reads the run snapshot (``strategy_live.definition``)
    on every turn, so an edit here reaches the next chart render.
    """
    sl = session.get(StrategyLive, live_id)
    if not sl:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Live session {live_id} not found")
    owner = get_strategy(session, sl.strategy_id, user_id)
    sl = _lock_for_drawings(session, StrategyLive, sl.id) or sl
    drawings = merge_chart_drawings_put(
        chart_drawings_of(sl.definition, chart_id), [d.model_dump(exclude_none=True) for d in payload.drawings],
    )
    sl.definition = _definition_with_chart_drawings(sl.definition, chart_id, drawings)
    session.add(sl)
    session.commit()
    session.refresh(sl)
    publish_drawings_changed(owner.user_id, "live", sl.id, chart_id)
    return drawings


def patch_live_chart_drawings(
    session: Session,
    live_id: int,
    chart_id: str,
    patch: ChartDrawingsPatch,
    user_id: int | None = None,
) -> list[dict[str, Any]]:
    sl = session.get(StrategyLive, live_id)
    if not sl:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Live session {live_id} not found")
    owner = get_strategy(session, sl.strategy_id, user_id)
    sl = _lock_for_drawings(session, StrategyLive, sl.id) or sl
    drawings = merge_chart_drawings_patch(chart_drawings_of(sl.definition, chart_id), patch)
    sl.definition = _definition_with_chart_drawings(sl.definition, chart_id, drawings)
    session.add(sl)
    session.commit()
    session.refresh(sl)
    publish_drawings_changed(owner.user_id, "live", sl.id, chart_id)
    return drawings


def read_live_chart_drawings(session: Session, live_id: int, chart_id: str, user_id: int | None = None) -> list[dict[str, Any]]:
    sl = session.get(StrategyLive, live_id)
    if not sl:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Live session {live_id} not found")
    _ = get_strategy(session, sl.strategy_id, user_id)
    return chart_drawings_of(sl.definition, chart_id)


def update_backtest_chart_drawings(
    session: Session,
    backtest_id: int,
    chart_id: str,
    payload: ChartDrawingsUpdate,
    user_id: int | None = None,
) -> list[dict[str, Any]]:
    """Replace the drawings of one chart on a backtest's config snapshot."""
    backtest = get_backtest(session, backtest_id, user_id)
    owner = get_strategy(session, backtest.strategy_id, user_id)
    backtest = _lock_for_drawings(session, BacktestResult, backtest.id) or backtest
    drawings = merge_chart_drawings_put(
        chart_drawings_of(backtest.config, chart_id), [d.model_dump(exclude_none=True) for d in payload.drawings],
    )
    backtest.config = _definition_with_chart_drawings(backtest.config, chart_id, drawings)
    session.add(backtest)
    session.commit()
    session.refresh(backtest)
    publish_drawings_changed(owner.user_id, "backtest", backtest.id, chart_id)
    return drawings


def patch_backtest_chart_drawings(
    session: Session,
    backtest_id: int,
    chart_id: str,
    patch: ChartDrawingsPatch,
    user_id: int | None = None,
) -> list[dict[str, Any]]:
    backtest = get_backtest(session, backtest_id, user_id)
    owner = get_strategy(session, backtest.strategy_id, user_id)
    backtest = _lock_for_drawings(session, BacktestResult, backtest.id) or backtest
    drawings = merge_chart_drawings_patch(chart_drawings_of(backtest.config, chart_id), patch)
    backtest.config = _definition_with_chart_drawings(backtest.config, chart_id, drawings)
    session.add(backtest)
    session.commit()
    session.refresh(backtest)
    publish_drawings_changed(owner.user_id, "backtest", backtest.id, chart_id)
    return drawings


def read_backtest_chart_drawings(session: Session, backtest_id: int, chart_id: str, user_id: int | None = None) -> list[dict[str, Any]]:
    backtest = get_backtest(session, backtest_id, user_id)
    return chart_drawings_of(backtest.config, chart_id)


def patch_strategy_chart_drawings(
    session: Session,
    strategy_id: int,
    chart_id: str,
    patch: ChartDrawingsPatch,
    user_id: int | None = None,
) -> list[dict[str, Any]]:
    strategy = get_strategy(session, strategy_id, user_id)
    strategy = _lock_for_drawings(session, Strategy, strategy.id) or strategy
    drawings = merge_chart_drawings_patch(chart_drawings_of(strategy.definition, chart_id), patch)
    strategy.definition = _definition_with_chart_drawings(strategy.definition, chart_id, drawings)
    strategy.updated_at = datetime.now(timezone.utc)
    session.add(strategy)
    session.commit()
    publish_drawings_changed(strategy.user_id, "strategy", strategy.id, chart_id)
    return drawings


def read_strategy_chart_drawings(session: Session, strategy_id: int, chart_id: str, user_id: int | None = None) -> list[dict[str, Any]]:
    strategy = get_strategy(session, strategy_id, user_id)
    return chart_drawings_of(strategy.definition, chart_id)


def set_backtest_agent_evaluation(
    session: Session,
    backtest_id: int,
    payload: "AgentEvaluationWrite",
    user_id: int | None = None,
) -> dict[str, Any]:
    """Store the agent's final evaluation of a run (Agent Score + Agent Hint).

    The overall ``score_pct`` is derived here from the axis weights, never
    taken from the model: the same axis scores always give the same total.
    """
    from app.schemas.strategy import EVALUATION_AXES

    backtest = get_backtest(session, backtest_id, user_id)
    scores = {
        axis: {
            "score": round(float(payload.scores[axis].score), 1),
            "rationale": (payload.scores[axis].rationale or "").strip() or None,
        }
        for axis in EVALUATION_AXES
    }
    score_pct = round(sum(scores[axis]["score"] * weight for axis, weight in EVALUATION_AXES.items()), 1)
    evaluation = {
        "scores": scores,
        "score_pct": score_pct,
        "summary": payload.summary.strip(),
        "hints": [hint.model_dump() for hint in payload.hints],
        "playbook_recommended": payload.playbook_recommended,
        "agent_id": backtest.agent_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    backtest.agent_evaluation = evaluation
    session.add(backtest)
    session.commit()
    return evaluation


def update_backtest_layout(
    session: Session,
    backtest_id: int,
    payload: LayoutConfigUpdate,
    user_id: int | None = None,
) -> BacktestResult:
    """Update only the layout_config of a backtest."""
    backtest = get_backtest(session, backtest_id, user_id)
    backtest.layout_config = payload.layout_config
    session.add(backtest)
    session.commit()
    session.refresh(backtest)
    return backtest


def update_live_layout(
    session: Session,
    live_id: int,
    payload: LayoutConfigUpdate,
    user_id: int | None = None,
) -> StrategyLive:
    """Update only the layout_config of a live session."""
    sl = session.get(StrategyLive, live_id)
    if not sl:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Live session {live_id} not found",
        )
    if user_id is not None:
        _ = get_strategy(session, sl.strategy_id, user_id)
    sl.layout_config = payload.layout_config
    session.add(sl)
    session.commit()
    session.refresh(sl)
    return sl


def create_trade(session: Session, backtest_id: int, payload: TradeCreate) -> BacktestTrade:
    backtest = get_backtest(session, backtest_id)

    trade = BacktestTrade(
        backtest_id=backtest_id,
        strategy_id=backtest.strategy_id,
        entry_time=payload.entry_time,
        exit_time=payload.exit_time,
        direction=payload.direction,
        size=payload.size,
        entry_price=payload.entry_price,
        exit_price=payload.exit_price,
        pnl=payload.pnl,
        pnl_pct=payload.pnl_pct,
        session_date=payload.session_date,
        exit_reason=payload.exit_reason,
        extra=payload.extra,
    )
    session.add(trade)
    session.commit()
    session.refresh(trade)
    return trade


def list_trades(session: Session, backtest_id: int, user_id: int | None = None) -> list[BacktestTrade]:
    _ = get_backtest(session, backtest_id, user_id)
    return list(
        session.exec(
            select(BacktestTrade)
            .where(BacktestTrade.backtest_id == backtest_id)
            .order_by(BacktestTrade.id.asc())
        ).all()
    )


def create_trades_bulk(
    session: Session, backtest_id: int, trades: list[TradeCreate]
) -> list[BacktestTrade]:
    """Create multiple trades for a backtest in bulk."""
    backtest = get_backtest(session, backtest_id)
    
    created_trades = []
    for payload in trades:
        trade = BacktestTrade(
            backtest_id=backtest_id,
            strategy_id=backtest.strategy_id,
            entry_time=payload.entry_time,
            exit_time=payload.exit_time,
            direction=payload.direction,
            size=payload.size,
            entry_price=payload.entry_price,
            exit_price=payload.exit_price,
            pnl=payload.pnl,
            pnl_pct=payload.pnl_pct,
            session_date=payload.session_date,
            exit_reason=payload.exit_reason,
            extra=payload.extra,
        )
        session.add(trade)
        created_trades.append(trade)
    
    session.commit()
    for trade in created_trades:
        session.refresh(trade)
    
    return created_trades


# ─── CHAT FUNCTIONS ───


def list_strategy_chats(session: Session, strategy_id: int, user_id: int | None = None) -> list[Chat]:
    """List the design-context chats for a strategy.

    Only design chats carry ``chat.strategy_id`` (run chats are owned via
    chat.backtest_id / chat.live_id), so this is the strategy's design chats by
    the FK alone — no chat_type discriminator needed.
    """
    strategy = get_strategy(session, strategy_id, user_id)
    return list(
        session.exec(
            select(Chat)
            .options(selectinload(Chat.agent))
            .where(Chat.strategy_id == strategy_id)
            .where(Chat.user_id == strategy.user_id)
            .order_by(Chat.created_at.desc())
        ).all()
    )


def create_strategy_chat(
    session: Session,
    strategy_id: int,
    payload: ChatCreate,
    user_id: int,
) -> Chat:
    """Create a new chat for a strategy."""
    strategy = get_strategy(session, strategy_id, user_id)

    if payload.id_agent is not None:
        _get_owned_agent(session, payload.id_agent, strategy.user_id)
    
    now = datetime.now(timezone.utc)
    chat = Chat(
        strategy_id=strategy_id,
        id_agent=payload.id_agent,
        user_id=strategy.user_id,
        nome=payload.nome,
        descrizione=payload.descrizione,
        chat_type=payload.chat_type or Chat.ChatType.GENERIC,
        created_at=now,
    )
    session.add(chat)
    session.commit()
    session.refresh(chat)
    return _load_chat_with_agent(session, chat.id)


def get_strategy_chat(
    session: Session,
    strategy_id: int,
    chat_id: int,
    user_id: int | None = None,
) -> Chat:
    """Get a specific chat for a strategy."""
    strategy = get_strategy(session, strategy_id, user_id)
    chat = session.exec(
        select(Chat)
        .options(selectinload(Chat.agent))
        .where(Chat.strategy_id == strategy_id)
        .where(Chat.id == chat_id)
        .where(Chat.user_id == strategy.user_id)
    ).first()
    if not chat:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat not found")
    return chat


def update_strategy_chat(
    session: Session,
    strategy_id: int,
    chat_id: int,
    payload: ChatCreate,
    user_id: int | None = None,
) -> Chat:
    """Update a chat for a strategy."""
    chat = get_strategy_chat(session, strategy_id, chat_id, user_id)
    
    if payload.nome is not None:
        chat.nome = payload.nome
    if payload.descrizione is not None:
        chat.descrizione = payload.descrizione
    if payload.id_agent is not None:
        _get_owned_agent(session, payload.id_agent, chat.user_id)
        if chat.id_agent != payload.id_agent:
            # History keeps its author: rows answered so far belong to the
            # outgoing agent, whatever the selector says from now on.
            stamp_unattributed_agent_rows(session, chat, agent_id=chat.id_agent)
        chat.id_agent = payload.id_agent
    if payload.chat_type is not None:
        chat.chat_type = payload.chat_type
    
    session.add(chat)
    session.commit()
    session.refresh(chat)
    return _load_chat_with_agent(session, chat.id)


def delete_strategy_chat(
    session: Session,
    strategy_id: int,
    chat_id: int,
    user_id: int | None = None,
) -> None:
    """Delete a chat from a strategy."""
    chat = get_strategy_chat(session, strategy_id, chat_id, user_id)
    session.delete(chat)
    session.commit()


# ─── RULE AGENT TRIGGER ───


def trigger_rule_agent(
    session: Session,
    agent_id: int,
    chat_id: int,
    rule_context: dict,
    webhook_url: str | None = None,
    user_id: int | None = None,
) -> dict:
    """Trigger an agent webhook when an ask_agent rule is activated.
    
    This function is called during backtest execution when a rule with
    action='ask_agent' has its conditions satisfied.
    
    Args:
        session: Database session
        agent_id: ID of the agent to trigger
        chat_id: ID of the chat to use for the conversation
        rule_context: Context data from the rule evaluation including:
            - rule_name: Name of the triggered rule
            - timestamp: When the rule was triggered
            - bar_data: Current bar OHLCV data
            - indicators: Current indicator values
            - position: Current position info
            - conditions_matched: List of matched conditions
        webhook_url: Optional override for webhook URL (for backtest scenarios)
    
    Returns:
        Response from the agent webhook
    """
    # Get agent
    agent = _get_owned_agent(session, agent_id, user_id)
    
    # Get chat and its session_id
    chat = session.get(Chat, chat_id)
    if not chat or (user_id is not None and chat.user_id != user_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat with id {chat_id} not found",
        )
    # AI credits of the chat owner (402 when the monthly allowance is spent).
    check_ai_budget(session, chat.user_id)
    session_id = _chat_session_id(chat)
    request_id = str(uuid.uuid4())
    
    # The execution endpoint is always agent-svc: agent.n8n_webhook and the
    # legacy ``webhook_url`` override are ignored.
    target_webhook = agent_webhook_url()

    webhook_auth_token = issue_n8n_webhook_auth_token(
        session,
        user_id=chat.user_id,
        purpose="n8n_rule_trigger",
        extra_claims={
            "agent_id": agent_id,
            "chat_id": chat_id,
            "request_id": request_id,
            "session_id": session_id,
        },
    )
    api_auth_token, api_auth_expires_at = issue_n8n_api_access_token(
        session,
        user_id=chat.user_id,
        purpose="n8n_rule_trigger_api_access",
        extra_claims={
            "agent_id": agent_id,
            "chat_id": chat_id,
            "session_id": session_id,
        },
    )
    api_auth_metadata = build_n8n_api_auth_metadata(
        user_id=chat.user_id,
        purpose="n8n_rule_trigger_api_access",
        token=api_auth_token,
        expires_at=api_auth_expires_at,
        backend_api=build_n8n_backend_api_metadata(
            session, user_id=chat.user_id, chat_id=chat_id,
        ),
    )
    
    # Build payload using the same sendMessage envelope as chat and runner flows.
    webhook_payload = {
        "action": "sendMessage",
        "sessionId": session_id,
        "chatInput": _build_rule_trigger_chat_input(rule_context),
        "metadata": {
            "chat_id": session_id,
            "edgewalker_chat_id": chat.id,
            "request_id": request_id,
            "message_type": "rule_trigger",
            "reasoning": rule_context.get("reasoning") or None,
            "agent_tools": list(rule_context["tools"]) if isinstance(rule_context.get("tools"), list) else None,
            "requested_action": "rule_trigger",
            "agent_id": agent_id,
            "agent": build_agent_persona_block(agent),
            "rule_context": rule_context,
            "api_auth": api_auth_metadata,
        },
    }
    
    # Call agent webhook
    try:
        with httpx.Client(timeout=60.0) as client:
            response = client.post(
                target_webhook,
                json=webhook_payload,
                headers=build_n8n_webhook_auth_headers(webhook_auth_token),
            )
            response.raise_for_status()
            return response.json() if response.text else {"status": "ok"}
    except httpx.ConnectError as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Cannot connect to agent webhook at {target_webhook}: {str(e)}",
        )
    except httpx.HTTPStatusError as e:
        error_detail = f"Agent webhook returned {e.response.status_code}"
        try:
            error_body = e.response.text[:500]
            error_detail += f": {error_body}"
        except Exception:
            pass
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=error_detail,
        )
    except httpx.HTTPError as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to call agent webhook: {str(e)}",
        )


# ─── AI AGENT MANAGER ───


def get_or_create_live_session_chat(
    session: Session,
    live_session: StrategyLive,
    user_id: int | None = None,
) -> Chat:
    """Get or create the confined chat for a specific live SESSION.

    Each live session owns exactly one chat (``chat.live_id``). A restart
    creates a new session and therefore a fresh, empty chat.
    """
    strategy = get_strategy(session, live_session.strategy_id, user_id)
    resolved_manager_agent_id = resolve_strategy_manager_agent_id(
        session, live_session.strategy_id, live_session=live_session, user_id=user_id
    )

    live_chat = session.exec(
        select(Chat).where(Chat.live_id == live_session.id)
    ).first()

    if live_chat:
        if live_chat.id_agent != resolved_manager_agent_id:
            live_chat.id_agent = resolved_manager_agent_id
            session.add(live_chat)
            session.commit()
            session.refresh(live_chat)
        return _load_chat_with_agent(session, live_chat.id)

    live_chat = Chat(
        live_id=live_session.id,
        user_id=strategy.user_id,
        id_agent=resolved_manager_agent_id,
        nome="Live",
        descrizione="Chat della sessione live — l'agent manager riporta le attività in tempo reale",
        chat_type=Chat.ChatType.LIVE,
        created_at=datetime.now(timezone.utc),
    )
    session.add(live_chat)
    session.commit()
    session.refresh(live_chat)
    logger.info("Created Live chat (id=%s) for live session %s", live_chat.id, live_session.id)
    return _load_chat_with_agent(session, live_chat.id)


def update_live_manager_agent(
    session: Session,
    live_id: int,
    manager_agent_id: int | None,
    user_id: int | None = None,
) -> StrategyLive:
    """Set the manager agent of a live session and keep its chat aligned."""
    live_session = session.get(StrategyLive, live_id)
    if live_session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Live session {live_id} not found",
        )
    strategy = get_strategy(session, live_session.strategy_id, user_id)
    if manager_agent_id is not None:
        _get_owned_agent(session, manager_agent_id, strategy.user_id)

    live_session.manager_agent_id = manager_agent_id
    session.add(live_session)

    live_chat = session.exec(
        select(Chat).where(Chat.live_id == live_session.id)
    ).first()
    if live_chat and live_chat.id_agent != manager_agent_id:
        stamp_unattributed_agent_rows(session, live_chat, agent_id=live_chat.id_agent)
        live_chat.id_agent = manager_agent_id
        session.add(live_chat)

    session.commit()
    session.refresh(live_session)
    return live_session


def _current_live_session(session: Session, strategy_id: int) -> StrategyLive | None:
    """The strategy's current live session: active if any, else the most recent."""
    active = session.exec(
        select(StrategyLive)
        .where(StrategyLive.strategy_id == strategy_id)
        .where(StrategyLive.status != LiveStatus.STOPPED.value)
        .order_by(StrategyLive.id.desc())
    ).first()
    if active is not None:
        return active
    return session.exec(
        select(StrategyLive)
        .where(StrategyLive.strategy_id == strategy_id)
        .order_by(StrategyLive.id.desc())
    ).first()


def get_or_create_live_chat(session: Session, strategy_id: int, user_id: int | None = None) -> Chat:
    """Get or create the live chat for the strategy's CURRENT live session.

    Live chats are per-session: this resolves the active (else most recent)
    session and returns its confined chat. Raises 404 if the strategy has
    never had a live session (there is no live chat without a session).
    """
    _ = get_strategy(session, strategy_id, user_id)
    live_session = _current_live_session(session, strategy_id)
    if live_session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No live session for strategy {strategy_id}",
        )
    return get_or_create_live_session_chat(session, live_session, user_id)


def list_live_session_chats(session: Session, live_id: int, user_id: int | None = None) -> list[Chat]:
    """List the chat(s) confined to a live session.

    A live session sees ONLY its own dedicated chat (``chat.live_id``); a
    restart yields a new session with a fresh, empty chat.
    """
    live_session = session.get(StrategyLive, live_id)
    if not live_session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Live session {live_id} not found",
        )
    live_chat = get_or_create_live_session_chat(session, live_session, user_id)
    return [live_chat]


def notify_manager_live_start(
    session: Session,
    strategy_id: int,
    symbol: str,
    timeframe: str,
    account_config: dict | None = None,
    user_id: int | None = None,
) -> dict | None:
    """Send a context message to the strategy's manager agent when going live.

    Creates a "Live" chat if it doesn't exist, writes a system message
    with the strategy context, and fires the manager's webhook so the
    agent is aware of the live session.

    Returns the webhook response dict, or ``None`` if no manager is set.
    """
    strategy = get_strategy(session, strategy_id, user_id)

    if not strategy.manager_agent_id:
        logger.info("Strategy %s has no manager agent — skipping notification", strategy_id)
        return None

    agent = _get_owned_agent(session, strategy.manager_agent_id, strategy.user_id)
    if not agent:
        logger.warning("Manager agent %s not found for strategy %s", strategy.manager_agent_id, strategy_id)
        return None

    # Ensure live chat exists
    live_chat = get_or_create_live_chat(session, strategy_id, strategy.user_id)

    # Build context payload
    context = {
        "strategy_id": strategy_id,
        "strategy_name": strategy.name,
        "symbol": symbol,
        "timeframe": timeframe,
        "definition": strategy.definition,
        "live_started_at": datetime.now(timezone.utc).isoformat(),
    }
    if account_config:
        context["account"] = {
            k: v for k, v in account_config.items()
            if k not in ("password", "secret", "token")
        }

    # Fire webhook (fire-and-forget style, but log errors)
    chat_input = (
        f"🚀 **Strategia avviata in Live**\n\n"
        f"- **Strategia**: {strategy.name}\n"
        f"- **Simbolo**: {symbol}\n"
        f"- **Timeframe**: {timeframe}\n"
        f"- **Avvio**: {context['live_started_at']}\n\n"
        f"Sono il manager di questa strategia. "
        f"Riporterò le attività in tempo reale e risponderò alle domande."
    )
    webhook_payload = {
        "action": "sendMessage",
        "sessionId": live_chat.n8n_session_id or "",
        "chatInput": chat_input,
        "metadata": {
            "chat_id": live_chat.n8n_session_id or "",
            "agent": build_agent_persona_block(agent),
        },
    }
    try:
        webhook_url = agent_webhook_url()
        webhook_auth_token = issue_n8n_webhook_auth_token(
            session,
            user_id=strategy.user_id,
            purpose="n8n_live_start",
            extra_claims={
                "agent_id": agent.id_agent,
                "chat_id": live_chat.id,
                "strategy_id": strategy_id,
                "session_id": live_chat.n8n_session_id or "",
            },
        )
        api_auth_token, api_auth_expires_at = issue_n8n_api_access_token(
            session,
            user_id=strategy.user_id,
            purpose="n8n_live_start_api_access",
            extra_claims={
                "agent_id": agent.id_agent,
                "chat_id": live_chat.id,
                "strategy_id": strategy_id,
                "session_id": live_chat.n8n_session_id or "",
            },
        )
        webhook_payload["metadata"]["api_auth"] = build_n8n_api_auth_metadata(
            user_id=strategy.user_id,
            purpose="n8n_live_start_api_access",
            token=api_auth_token,
            expires_at=api_auth_expires_at,
            backend_api=build_n8n_backend_api_metadata(
                session,
                user_id=strategy.user_id,
                chat_id=live_chat.id,
                strategy_id=strategy_id,
            ),
        )
        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                webhook_url,
                json=webhook_payload,
                headers=build_n8n_webhook_auth_headers(webhook_auth_token),
            )
            response.raise_for_status()
            logger.info(
                "Notified manager agent '%s' about live start for strategy %s",
                agent.agent_name, strategy_id,
            )
            return response.json() if response.text else {"status": "ok"}
    except Exception as e:
        logger.warning(
            "Failed to notify manager agent '%s' for strategy %s: %s",
            agent.agent_name, strategy_id, e,
        )
        return None


def post_manager_message(
    session: Session,
    strategy_id: int,
    message: str,
    sender: str = "system",
    forward_to_webhook: bool = False,
    user_id: int | None = None,
) -> Chat:
    """Post a message to the strategy's live chat.

    Used by the strategy runner to send status updates to the manager.
    The message is written directly to the n8n chat history so it
    appears in the ChatWidget.

    When ``forward_to_webhook`` is True the message is also POSTed to
    the manager agent's n8n webhook (fire-and-forget).

    Args:
        session: DB session
        strategy_id: Strategy ID
        message: Text content of the message
        sender: 'system' | 'user' | 'ai' — maps to n8n message type
        forward_to_webhook: Also call the manager agent's webhook

    Returns:
        The live Chat object
    """
    live_chat = get_or_create_live_chat(session, strategy_id, user_id)

    # Shape mirrors the rows n8n's Postgres memory writes ({type, content, ...})
    # so the LangChain history loader keeps working on the same table.
    # "system" events are factual notifications (runner fills, lifecycle):
    # they render as neutral System bubbles in the FE and enter the LLM
    # history as SystemMessage — never as user requests or agent speech.
    if sender == "system":
        msg_type = "system"
    elif sender in ("ai", "agent"):
        msg_type = "ai"
    else:
        msg_type = "human"
    history_entry = N8nChatHistory(
        session_id=live_chat.n8n_session_id,
        message={
            "type": msg_type,
            "content": message,
        },
    )
    session.add(history_entry)
    session.commit()

    # Optionally forward to the manager agent's webhook
    if forward_to_webhook:
        strategy = get_strategy(session, strategy_id)
        if strategy.manager_agent_id:
            agent = session.get(Agent, strategy.manager_agent_id)
            if agent:
                webhook_url = agent_webhook_url()
                webhook_payload = {
                    "action": "sendMessage",
                    "sessionId": live_chat.n8n_session_id or "",
                    "chatInput": message,
                    "metadata": {
                        "chat_id": live_chat.n8n_session_id or "",
                        "agent": build_agent_persona_block(agent),
                    },
                }
                try:
                    webhook_auth_token = issue_n8n_webhook_auth_token(
                        session,
                        user_id=live_chat.user_id,
                        purpose="n8n_manager_message",
                        extra_claims={
                            "agent_id": agent.id_agent,
                            "chat_id": live_chat.id,
                            "strategy_id": strategy_id,
                            "session_id": live_chat.n8n_session_id or "",
                        },
                    )
                    api_auth_token, api_auth_expires_at = issue_n8n_api_access_token(
                        session,
                        user_id=live_chat.user_id,
                        purpose="n8n_manager_message_api_access",
                        extra_claims={
                            "agent_id": agent.id_agent,
                            "chat_id": live_chat.id,
                            "strategy_id": strategy_id,
                            "session_id": live_chat.n8n_session_id or "",
                        },
                    )
                    webhook_payload["metadata"]["api_auth"] = build_n8n_api_auth_metadata(
                        user_id=live_chat.user_id,
                        purpose="n8n_manager_message_api_access",
                        token=api_auth_token,
                        expires_at=api_auth_expires_at,
                        backend_api=build_n8n_backend_api_metadata(
                            session,
                            user_id=live_chat.user_id,
                            chat_id=live_chat.id,
                            strategy_id=strategy_id,
                        ),
                    )
                    headers = build_n8n_webhook_auth_headers(webhook_auth_token)
                    with httpx.Client(timeout=10.0) as client:
                        resp = client.post(webhook_url, json=webhook_payload, headers=headers)
                        resp.raise_for_status()
                except Exception as e:
                    logger.warning(
                        "Failed to forward message to manager webhook for strategy %s: %s",
                        strategy_id, e,
                    )

    return live_chat
