"""``GET /strategies/`` resolves the active live session and the ledger totals
of every strategy in bulk: the payload must match the per-strategy path
(``GET /strategies/{id}``) field by field, the session history must not be
hydrated, and the query count must not grow with the number of past sessions.
Run: ``venv/bin/python -m pytest tests/test_strategy_list_batched_db.py``.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import event
from sqlmodel import Session, select

import app.models.agent_lesson  # noqa: E402,F401
import app.models.agent_turn  # noqa: E402,F401
import app.models.connection  # noqa: E402,F401
import app.models.live_trading  # noqa: E402,F401
import app.models.strategy  # noqa: E402,F401
import app.models.strategy_template  # noqa: E402,F401
import app.models.user_event  # noqa: E402,F401
pytest.importorskip("pgserver")

EMAIL = "list-batched@example.com"


@pytest.fixture
def session(app_engine):
    with Session(app_engine, expire_on_commit=False) as s:
        yield s


@pytest.fixture
def tenant(session):
    from app.models.connection import Account, Connection
    from app.models.user import User

    now = datetime.now(timezone.utc)
    stale = session.exec(select(User).where(User.email == EMAIL)).first()
    if stale is not None:
        session.delete(stale)
        session.commit()
    user = User(email=EMAIL, username="user_list_batched", hashed_password="x")
    session.add(user)
    session.flush()
    conn = Connection(user_id=user.id, name="OKX demo", broker_type="okx", status="connected", created_at=now, updated_at=now)
    session.add(conn)
    session.flush()
    acc = Account(connection_id=conn.id, account_id="acc-list-batched", currency="USDT", created_at=now, updated_at=now)
    session.add(acc)
    session.commit()
    yield user, conn, acc
    session.delete(user)
    session.commit()


@pytest.fixture(autouse=True)
def no_docker(monkeypatch):
    import app.services.live_summary_service as live_summary_service

    monkeypatch.setattr(
        live_summary_service, "load_container_info_for_live",
        lambda sl: {"status": "not_found", "running": False},
    )


def _strategy(session, user, acc, name):
    from app.schemas.strategy import StrategyCreate
    from app.services.strategy_service import create_strategy

    definition = {"strategy": {
        "name": name, "symbol": "BTCUSDT", "asset": "crypto", "timeframe": "5m", "timezone": "UTC", "params": {},
        "indicators": [], "charts": [{"id": "main", "symbol": "BTCUSDT", "asset": "crypto", "timeframe": "5m", "indicators": []}], "rules": [],
    }}
    return create_strategy(session, StrategyCreate(name=name, definition=definition, account_id=acc.id), user.id)


def _live(strategy, conn, acc, status):
    from app.models.strategy import StrategyLive

    return StrategyLive(
        strategy_id=strategy.id, status=status, symbol="BTCUSDT", timeframe="5m",
        account_id=acc.id, connection_id=conn.id, definition={"snapshot": "x" * 100},
    )


def _trade(acc, live_id, exit_at, net, *, realized=True, currency="USDT"):
    from app.models.live_trading import LiveTrade

    return LiveTrade(
        strategy_live_id=live_id, account_id=acc.id, symbol="BTCUSDT", direction="long", quantity=1.0,
        entry_price=100.0, exit_price=100.0 + net,
        realized_pnl=net if realized else None, commission=0.5 if realized else None,
        net_pnl=(net - 0.5) if realized else None, currency=currency,
        entry_time=exit_at - timedelta(minutes=30), exit_time=exit_at,
    )


def _ledger_tables(session):
    """Trades and positions are migration-managed: create_all skips them."""
    from app.models.live_trading import LivePosition, LiveTrade

    for model in (LiveTrade, LivePosition):
        model.__table__.create(session.get_bind(), checkfirst=True)


def _count_selects(session):
    statements: list[str] = []

    def before(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    engine = session.get_bind()
    event.listen(engine, "before_cursor_execute", before)
    return statements, lambda: event.remove(engine, "before_cursor_execute", before)


def test_list_matches_single_strategy_path_without_loading_history(session, tenant, app_engine):
    from app.api.strategies import _serialize_strategy_with_live, list_strategies_endpoint
    from app.services.strategy_service import get_strategy

    _ledger_tables(session)
    user, conn, acc = tenant
    running = _strategy(session, user, acc, "lb-running")      # history + an active session
    stopped = _strategy(session, user, acc, "lb-stopped")      # only past sessions
    _strategy(session, user, acc, "lb-fresh")                  # never launched

    run_old = _live(running, conn, acc, "stopped")
    run_err = _live(running, conn, acc, "error")
    run_now = _live(running, conn, acc, "running")
    stop_a = _live(stopped, conn, acc, "stopped")
    stop_b = _live(stopped, conn, acc, "error")
    session.add_all([run_old, run_err, run_now, stop_a, stop_b])
    session.commit()

    t0 = datetime(2026, 10, 1, 12, tzinfo=timezone.utc)
    session.add_all([
        _trade(acc, run_old.id, t0, -10.0),
        _trade(acc, run_now.id, t0 + timedelta(days=2), 30.0),
        _trade(acc, run_now.id, t0 + timedelta(days=3), 5.0, realized=False),   # unreconciled
        _trade(acc, stop_a.id, t0 + timedelta(days=1), 20.0),
        _trade(acc, stop_b.id, t0 + timedelta(days=4), -7.0, currency="USD"),   # mixed currency
        _trade(acc, None, t0 + timedelta(hours=2), 77.0),                        # manual, unattributed
    ])
    session.commit()
    session.expunge_all()

    listed = list_strategies_endpoint(session=session, current_user=user)
    by_id = {item.id: item for item in listed}
    assert [item.name for item in listed] == ["lb-fresh", "lb-stopped", "lb-running"]

    # The session history is never hydrated by the list.
    for strategy in session.identity_map.values():
        if type(strategy).__name__ == "Strategy":
            assert "live_sessions" not in strategy.__dict__

    assert by_id[running.id].live is not None and by_id[running.id].live.id == run_now.id
    assert by_id[running.id].live_summary is not None
    assert by_id[running.id].performance_summary.sessions == 3
    assert by_id[running.id].performance_summary.total_trades == 2
    assert by_id[running.id].performance_summary.unreconciled_trades == 1
    assert by_id[stopped.id].live is None and by_id[stopped.id].live_summary is None
    assert by_id[stopped.id].performance_summary.mixed_currency is True

    # Field-by-field parity with the per-strategy serialization.
    with Session(app_engine, expire_on_commit=False) as reference:
        for item in listed:
            single = _serialize_strategy_with_live(reference, get_strategy(reference, item.id, user.id))
            assert item.model_dump() == single.model_dump()


def test_list_query_count_does_not_grow_with_session_history(session, tenant):
    from app.api.strategies import list_strategies_endpoint

    _ledger_tables(session)
    user, conn, acc = tenant
    strategies = [_strategy(session, user, acc, "lb-q0")]
    session.add_all([_live(s, conn, acc, "stopped") for s in strategies])
    session.commit()
    session.expunge_all()

    statements, stop = _count_selects(session)
    try:
        list_strategies_endpoint(session=session, current_user=user)
        baseline = len(statements)

        # More strategies and a long history of past sessions with trades.
        # (the Free plan of the test tenant caps strategies at 3)
        extra = [_strategy(session, user, acc, f"lb-q-extra{i}") for i in range(2)]
        lives = [_live(s, conn, acc, "stopped") for s in strategies + extra for _ in range(5)]
        session.add_all(lives)
        session.commit()
        t0 = datetime(2026, 10, 1, 12, tzinfo=timezone.utc)
        session.add_all([_trade(acc, live.id, t0 + timedelta(minutes=i), 1.0) for i, live in enumerate(lives)])
        session.commit()
        session.expunge_all()

        statements.clear()
        listed = list_strategies_endpoint(session=session, current_user=user)
        assert len(listed) == 3
        assert len(statements) == baseline
        # strategies, chats, accounts, connections, active sessions,
        # session ids, ledger rows.
        assert baseline <= 7, [st.split("FROM")[-1][:70] for st in statements]
    finally:
        stop()


def test_performance_endpoint_checks_ownership_without_loading_the_strategy(session, tenant):
    from fastapi import HTTPException

    from app.api.strategies import get_strategy_performance_endpoint, list_strategy_trades_endpoint
    from app.models.user import User

    _ledger_tables(session)
    user, conn, acc = tenant
    strategy = _strategy(session, user, acc, "lb-perf")
    lives = [_live(strategy, conn, acc, "stopped") for _ in range(4)]
    session.add_all(lives)
    session.commit()
    t0 = datetime(2026, 10, 1, 12, tzinfo=timezone.utc)
    session.add_all([_trade(acc, live.id, t0 + timedelta(days=i), 10.0) for i, live in enumerate(lives)])
    session.commit()
    session.expunge_all()

    stats = get_strategy_performance_endpoint(strategy.id, start=None, end=None, session=session, current_user=user)
    assert stats.totals.trades == 4
    assert len(stats.daily) == 4
    assert len(stats.breakdown) == 4
    assert {item.strategy_name for item in stats.breakdown} == {"lb-perf"}
    assert {item.symbol for item in stats.breakdown} == {"BTCUSDT"}
    assert {item.strategy_id for item in stats.breakdown} == {strategy.id}
    rows = list_strategy_trades_endpoint(strategy.id, start=None, end=None, limit=5000, session=session, current_user=user)
    assert len(rows) == 4
    # Neither endpoint hydrates the Strategy row or the session history.
    assert not [obj for obj in session.identity_map.values() if type(obj).__name__ in {"Strategy", "StrategyLive"}]

    stranger = User(id=-1, email="nobody@example.com", username="nobody", hashed_password="x")
    for call in (
        lambda: get_strategy_performance_endpoint(strategy.id, start=None, end=None, session=session, current_user=stranger),
        lambda: list_strategy_trades_endpoint(strategy.id, start=None, end=None, limit=5000, session=session, current_user=stranger),
    ):
        with pytest.raises(HTTPException) as exc:
            call()
        assert exc.value.status_code == 404
