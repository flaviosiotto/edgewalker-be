"""Option strategies (migr. 083): a draft saved by the trader or proposed by
an agent is the same row for both; rows are the owner's only; legs must be
canonical options on the strategy's underlying; discarded rows leave the
default list. Run: ``venv/bin/python -m pytest tests/test_option_strategies_db.py``.
"""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlmodel import Session, select

pytest.importorskip("pgserver")

CALL = "MNQZ9-291221-21500-C"
CALL_HIGH = "MNQZ9-291221-21700-C"


@pytest.fixture
def session(app_engine):
    with Session(app_engine, expire_on_commit=False) as s:
        yield s


@pytest.fixture
def tenant(session):
    from app.models.connection import Account, Connection
    from app.models.user import User

    now = datetime.now(timezone.utc)
    out = []
    for tag in ("os", "os-other"):
        stale = session.exec(select(User).where(User.email == f"{tag}@example.com")).first()
        if stale is not None:
            session.delete(stale)
            session.commit()
        user = User(email=f"{tag}@example.com", username=f"user_{tag}", hashed_password="x")
        session.add(user)
        session.flush()
        conn = Connection(user_id=user.id, name=f"conn-{tag}", broker_type="ibkr", status="connected", created_at=now, updated_at=now)
        session.add(conn)
        session.flush()
        account = Account(connection_id=conn.id, account_id=f"acc-{tag}", currency="USD", created_at=now, updated_at=now)
        session.add(account)
        session.flush()
        out.append((user, account, conn))
    session.commit()
    yield out
    for user, _, _ in out:
        session.delete(user)
    session.commit()


@pytest.fixture
def client_for(app_engine):
    from app.api.option_strategies import router
    from app.db.database import get_session
    from app.utils.auth_utils import get_current_active_user

    def build(user) -> TestClient:
        def _session():
            with Session(app_engine, expire_on_commit=False) as s:
                yield s

        api = FastAPI()
        api.include_router(router)
        api.dependency_overrides[get_current_active_user] = lambda: SimpleNamespace(id=user.id, is_active=True)
        api.dependency_overrides[get_session] = _session
        return TestClient(api)

    return build


def body(account, **extra):
    return {
        "account_id": account.id, "underlying": " mnqz9 ", "name": "  Bull   call spread ", "template_id": "bull-call-spread",
        "legs": [
            {"symbol": CALL.lower(), "side": "buy", "quantity": 1, "price": 120.25},
            {"symbol": CALL_HIGH, "side": "sell", "quantity": 1, "price": None},
        ],
        **extra,
    }


def test_a_draft_is_saved_read_changed_and_discarded(client_for, tenant):
    (user, account, _), _ = tenant
    client = client_for(user)
    created = client.post("/option-strategies/", json=body(account))
    assert created.status_code == 201, created.text
    row = created.json()
    assert row["underlying"] == "MNQZ9" and row["name"] == "Bull call spread" and row["status"] == "draft"
    assert row["source"] == "user" and row["agent_id"] is None
    assert row["legs"] == [
        {"symbol": CALL, "side": "buy", "quantity": 1, "price": 120.25},
        {"symbol": CALL_HIGH, "side": "sell", "quantity": 1, "price": None},
    ]
    assert client.get(f"/option-strategies/{row['id']}").json() == row
    assert [r["id"] for r in client.get("/option-strategies/", params={"account_id": account.id, "underlying": "mnqz9"}).json()] == [row["id"]]

    changed = client.patch(f"/option-strategies/{row['id']}", json={"legs": [{"symbol": CALL, "side": "buy", "quantity": 2, "price": 118}]})
    assert changed.status_code == 200 and changed.json()["legs"][0]["quantity"] == 2
    assert changed.json()["name"] == "Bull call spread"           # a field not sent does not change
    assert changed.json()["updated_at"] >= row["updated_at"]

    assert client.patch(f"/option-strategies/{row['id']}", json={"status": "discarded"}).json()["status"] == "discarded"
    assert client.get("/option-strategies/", params={"account_id": account.id}).json() == []
    assert len(client.get("/option-strategies/", params={"account_id": account.id, "status": "discarded"}).json()) == 1

    assert client.delete(f"/option-strategies/{row['id']}").status_code == 204
    assert client.get(f"/option-strategies/{row['id']}").status_code == 404


def test_a_proposal_of_an_agent_keeps_who_and_why(client_for, tenant):
    (user, account, _), _ = tenant
    client = client_for(user)
    row = client.post("/option-strategies/", json=body(
        account, source="agent", agent_id=7, agent_name="Ada", strategy_id=19, rationale="  IV alta sul lato put.  ",
    )).json()
    assert (row["source"], row["agent_id"], row["agent_name"], row["strategy_id"]) == ("agent", 7, "Ada", 19)
    assert row["rationale"] == "IV alta sul lato put."
    # A trader's own draft carries no agent, whatever the body says.
    own = client.post("/option-strategies/", json=body(account, agent_id=7, agent_name="Ada")).json()
    assert own["source"] == "user" and own["agent_id"] is None and own["agent_name"] is None
    # Newest first.
    assert [r["id"] for r in client.get("/option-strategies/").json()] == [own["id"], row["id"]]


def test_legs_must_be_canonical_options_on_the_underlying(client_for, tenant):
    (user, account, _), _ = tenant
    client = client_for(user)
    other = client.post("/option-strategies/", json=body(account, legs=[{"symbol": "MESZ9-291221-5000-C", "side": "buy", "quantity": 1}]))
    assert other.status_code == 422 and "MESZ9" in other.text
    assert client.post("/option-strategies/", json=body(account, legs=[{"symbol": "MNQZ9", "side": "buy", "quantity": 1}])).status_code == 422
    assert client.post("/option-strategies/", json=body(account, legs=[])).status_code == 422
    assert client.post("/option-strategies/", json=body(account, legs=[{"symbol": CALL, "side": "buy", "quantity": 0}])).status_code == 422
    assert client.post("/option-strategies/", json=body(account, name="   ")).status_code == 422
    row = client.post("/option-strategies/", json=body(account)).json()
    moved = client.patch(f"/option-strategies/{row['id']}", json={"legs": [{"symbol": "MESZ9-291221-5000-C", "side": "buy", "quantity": 1}]})
    assert moved.status_code == 422 and "MNQZ9" in moved.text
    assert client.patch(f"/option-strategies/{row['id']}", json={"status": "sent"}).status_code == 422


def test_rows_are_private_and_follow_the_account(client_for, tenant, session):
    from app.models.option_strategy import OptionStrategy

    (user, account, conn), (other, other_account, _) = tenant
    client, stranger = client_for(user), client_for(other)
    row = client.post("/option-strategies/", json=body(account)).json()

    assert stranger.get("/option-strategies/").json() == []
    assert stranger.get(f"/option-strategies/{row['id']}").status_code == 404
    assert stranger.patch(f"/option-strategies/{row['id']}", json={"name": "x"}).status_code == 404
    assert stranger.delete(f"/option-strategies/{row['id']}").status_code == 404
    # Another user's account is refused.
    assert stranger.post("/option-strategies/", json=body(account)).status_code == 404
    assert client.post("/option-strategies/", json=body(other_account)).status_code == 404

    session.delete(conn)   # connection → accounts → strategies
    session.commit()
    assert session.exec(select(OptionStrategy).where(OptionStrategy.id == row["id"])).first() is None
