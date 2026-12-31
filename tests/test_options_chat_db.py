"""Chat of the Options page (migr. 084): one chat per account and underlying,
created on first use with the picked agent; another agent continues the same
conversation; accounts and agents of another user are a 404; an agent that
cannot read market data is a 409. Run:
``venv/bin/python -m pytest tests/test_options_chat_db.py``.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi import HTTPException
from sqlmodel import Session, select

pytest.importorskip("pgserver")

MIGRATION = Path(__file__).resolve().parents[1] / "migrations" / "084_chat_options.sql"


@pytest.fixture(scope="module", autouse=True)
def migrated(app_engine):
    """The scratch database outlives a run and create_all never adds columns:
    the migration itself (idempotent) brings an older `chat` table up to date."""
    with app_engine.connect() as conn:
        conn.exec_driver_sql(MIGRATION.read_text(encoding="utf-8"))


@pytest.fixture
def session(app_engine):
    with Session(app_engine, expire_on_commit=False) as s:
        yield s


@pytest.fixture
def tenant(session):
    from app.models.agent import Agent
    from app.models.connection import Account, Connection
    from app.models.user import User

    now = datetime.now(timezone.utc)
    out = []
    for tag in ("oc", "oc-other"):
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
        agents = [Agent(user_id=user.id, agent_name=f"{tag}-{name}", n8n_webhook="", kind=kind, tool_policy=policy)
                  for name, kind, policy in (("ada", "hosted", {}), ("bob", "hosted", {}), ("blind", "hosted", {"market": "off"}), ("ext", "external", {}))]
        session.add_all(agents)
        session.flush()
        out.append((user, account, agents))
    session.commit()
    yield out
    for user, _, _ in out:
        session.delete(user)
    session.commit()


def chat_for(session, user, account, underlying="MNQZ6", agent=None):
    from app.services.options_chat_service import get_or_create_options_chat

    return get_or_create_options_chat(session, user.id, account_id=account.id, underlying=underlying, agent_id=agent.id_agent if agent else None)


def test_one_chat_per_account_and_underlying_created_on_first_use(session, tenant):
    from app.models.agent import Chat

    (user, account, (ada, bob, _blind, _ext)), _ = tenant
    with pytest.raises(HTTPException) as no_agent:
        chat_for(session, user, account)
    assert no_agent.value.status_code == 409

    chat = chat_for(session, user, account, " mnqz6 ", ada)
    assert chat.chat_type == Chat.ChatType.OPTIONS and chat.options_account_id == account.id and chat.options_underlying == "MNQZ6"
    assert chat.id_agent == ada.id_agent and chat.strategy_id is None and chat.studio_id is None
    assert chat.agent.agent_name == ada.agent_name

    # the same chat afterwards, with or without naming the agent
    assert chat_for(session, user, account, "MNQZ6").id == chat.id
    assert chat_for(session, user, account, "MNQZ6", ada).id == chat.id
    # another underlying is another conversation
    other = chat_for(session, user, account, "NQZ6", ada)
    assert other.id != chat.id and other.options_underlying == "NQZ6"

    # another agent continues the same conversation
    switched = chat_for(session, user, account, "MNQZ6", bob)
    assert switched.id == chat.id and switched.id_agent == bob.id_agent
    assert chat_for(session, user, account, "MNQZ6").id_agent == bob.id_agent


def test_only_own_accounts_and_agents_that_read_the_market(session, tenant):
    (user, account, (ada, _bob, blind, ext)), (other_user, other_account, (other_ada, *_)) = tenant
    for bad_account, agent, code in ((other_account, ada, 404), (account, other_ada, 404), (account, blind, 409), (account, ext, 409)):
        with pytest.raises(HTTPException) as refused:
            chat_for(session, user, bad_account, "MNQZ6", agent)
        assert refused.value.status_code == code
    # the other user's chat on the same underlying is theirs alone
    mine = chat_for(session, user, account, "MNQZ6", ada)
    theirs = chat_for(session, other_user, other_account, "MNQZ6", other_ada)
    assert mine.id != theirs.id and theirs.user_id == other_user.id


def test_the_route_is_declared_before_the_chat_id_routes():
    """`/chats/options` must not be read as `/chats/{chat_id}`."""
    from app.api.chats import router

    paths = [route.path for route in router.routes]
    assert "/chats/options" in paths
    by_id = [i for i, path in enumerate(paths) if path.startswith("/chats/{")]
    assert not by_id or paths.index("/chats/options") < min(by_id)
