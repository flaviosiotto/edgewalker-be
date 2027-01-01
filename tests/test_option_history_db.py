"""``GET /accounts/{id}/option-history``: the backend checks the account is
the caller's, translates it to the datalake's key (connection, broker account
code, underlying) and passes memory-svc's answer on untouched.
Run: ``venv/bin/python -m pytest tests/test_option_history_db.py``.
"""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlmodel import Session, select

import app.models.agent_lesson  # noqa: E402,F401
import app.models.agent_turn  # noqa: E402,F401
import app.models.connection  # noqa: E402,F401
import app.models.live_trading  # noqa: E402,F401
import app.models.strategy  # noqa: E402,F401
import app.models.strategy_template  # noqa: E402,F401
import app.models.user_event  # noqa: E402,F401
from app.services import option_history_service as svc

pytest.importorskip("pgserver")

HISTORY = {
    "dataset": "1-U1234567-MNQH7", "underlying": "MNQH7", "set": "held", "rows": 1, "thinned": False,
    "from_ts": 1798761600000, "to_ts": 1798761600000,
    "points": [{"ts": 1798761600000, "computed_at": 1798761601500, "underlying_price": 21400.0, "value": 1242.0,
                "cost": 1380.0, "pnl": -138.0, "delta": 1.25, "gamma": None, "theta": -31.5, "vega": 44.0, "iv": 0.21,
                "composition": "MNQH7-270319-21500-C:+3", "missing": [], "model": "black76"}],
}


@pytest.fixture
def session(app_engine):
    with Session(app_engine, expire_on_commit=False) as s:
        yield s


@pytest.fixture
def tenant(session):
    from app.models.connection import Account, Connection
    from app.models.user import User

    now = datetime.now(timezone.utc)
    for email in ("opthist@example.com", "opthist-other@example.com"):
        stale = session.exec(select(User).where(User.email == email)).first()
        if stale is not None:
            session.delete(stale)
            session.commit()
    user = User(email="opthist@example.com", username="user_opthist", hashed_password="x")
    other = User(email="opthist-other@example.com", username="user_opthist_other", hashed_password="x")
    session.add(user)
    session.add(other)
    session.flush()
    rows = []
    for owner, code in ((user, "U1234567"), (other, "U0000001")):
        connection = Connection(user_id=owner.id, name="IBKR", broker_type="ibkr", status="connected",
                                created_at=now, updated_at=now)
        session.add(connection)
        session.flush()
        account = Account(connection_id=connection.id, account_id=code, currency="USD", created_at=now, updated_at=now)
        session.add(account)
        session.flush()
        rows.append((connection, account))
    ns = SimpleNamespace(user=user, other=other, connection=rows[0][0], account=rows[0][1], foreign_account=rows[1][1])
    session.commit()
    yield ns
    session.delete(user)
    session.delete(other)
    session.commit()


@pytest.fixture
def memory(monkeypatch):
    """Records the requests to memory-svc; ``memory.reply`` decides the answer."""
    monkeypatch.setenv("INTERNAL_TOKEN_SECRET", "internal-secret")
    monkeypatch.setenv("MEMORY_SVC_URL", "http://memory-svc:8080")
    calls: list[httpx.Request] = []
    state = SimpleNamespace(calls=calls, reply=lambda request: httpx.Response(200, json=HISTORY))

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return state.reply(request)

    def get(url, **kwargs):
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            return client.get(url, **kwargs)

    monkeypatch.setattr(svc.httpx, "get", get)
    return state


def _client(user) -> TestClient:
    from app.api.accounts import router
    from app.utils.auth_utils import get_current_active_or_consultative_user

    api = FastAPI()
    api.include_router(router)
    api.dependency_overrides[get_current_active_or_consultative_user] = lambda: SimpleNamespace(id=user.id, is_active=True)
    return TestClient(api)


def test_history_is_asked_by_connection_broker_account_and_underlying(tenant, memory):
    resp = _client(tenant.user).get(
        f"/accounts/{tenant.account.id}/option-history",
        params={"underlying": "mnqh7", "from_ts": "2027-01-01T00:00:00Z", "max_points": 500},
    )
    assert resp.status_code == 200 and resp.json() == HISTORY
    (request,) = memory.calls
    assert request.url.host == "memory-svc" and request.url.path == "/internal/options/history"
    assert dict(request.url.params) == {
        "connection_id": str(tenant.connection.id), "account": "U1234567", "underlying": "MNQH7",
        "set": "held", "from_ts": "2027-01-01T00:00:00Z", "max_points": "500",
    }
    from edgewalker_platform.auth.service_token import verify_service_token

    claims = verify_service_token(request.headers["authorization"].split(" ", 1)[1], audience="memory-svc")
    assert "memory:query" in claims["scope"]


def test_history_of_another_users_account_is_not_found(tenant, memory):
    resp = _client(tenant.user).get(f"/accounts/{tenant.foreign_account.id}/option-history", params={"underlying": "MNQH7"})
    assert resp.status_code == 404 and memory.calls == []


def test_a_datalake_failure_is_a_424_with_a_code_and_a_bad_window_a_422(tenant, memory):
    client = _client(tenant.user)
    url = f"/accounts/{tenant.account.id}/option-history"
    memory.reply = lambda request: httpx.Response(503, text="down")
    resp = client.get(url, params={"underlying": "MNQH7"})
    assert resp.status_code == 424 and resp.json()["detail"]["code"] == "OPTION_HISTORY_UNAVAILABLE"

    def boom(request):
        raise httpx.ConnectError("no route")

    memory.reply = boom
    assert client.get(url, params={"underlying": "MNQH7"}).status_code == 424
    memory.reply = lambda request: httpx.Response(422, json={"detail": "as_of non valido: ieri"})
    resp = client.get(url, params={"underlying": "MNQH7", "from_ts": "ieri"})
    assert resp.status_code == 422 and "ieri" in resp.json()["detail"]
    assert client.get(url).status_code == 422          # the underlying is required
