"""The chat of the Options page (migr. 084).

One chat per account and option underlying, created on first use with the
agent the trader picks on the page; picking another agent later continues
the same conversation with the new one (as the chat of a Studio does).
agent-svc routes the chat to the ``options`` scope from
``chat.options_account_id``: the agent reads the chain, values and proposes
option strategies; what it proposes is a draft the trader finds in the
builder (``option_strategies``, migr. 083).
"""
from __future__ import annotations

from datetime import datetime

from fastapi import HTTPException, status
from sqlalchemy.orm import selectinload
from sqlmodel import Session, select

from edgewalker_platform import agent_tools

from app.models.agent import Agent, Chat
from app.services.connection_service import get_account


def options_agent_allowed(agent: Agent) -> bool:
    """A hosted agent whose policy does not switch the market tools off: the
    chain and the analysis of a strategy are market reads."""
    if agent.kind != "hosted":
        return False
    policy = agent_tools.group_policy(agent.tool_policy or {}, kind=agent.kind, autonomy=(agent.settings or {}).get("autonomy") or "execute")
    return policy.get("market") != "off"


def _usable_agent(session: Session, agent_id: int, user_id: int) -> Agent:
    agent = session.get(Agent, int(agent_id))
    if agent is None or agent.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Agent not found")
    if not options_agent_allowed(agent):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This agent cannot work on options (external agent, or market tools switched off): pick another agent",
        )
    return agent


def get_or_create_options_chat(
    session: Session, user_id: int, *, account_id: int, underlying: str, agent_id: int | None = None,
) -> Chat:
    """The chat of the Options page on ``account_id`` / ``underlying``.

    404 for an account of another user; 409 when there is no agent to talk to
    (none given and none on the chat) or the agent cannot work on options.
    """
    if get_account(session, account_id, user_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Account not found")
    symbol = " ".join(str(underlying or "").split()).upper()
    if not symbol:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="underlying is required")

    chat = session.exec(
        select(Chat)
        .where(Chat.user_id == user_id, Chat.options_account_id == account_id, Chat.options_underlying == symbol)
        .order_by(Chat.id.desc())
    ).first()
    wanted = agent_id if agent_id is not None else (chat.id_agent if chat is not None else None)
    if wanted is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Pick an agent to talk to")
    agent = _usable_agent(session, wanted, user_id)

    if chat is None:
        chat = Chat(
            user_id=user_id,
            id_agent=agent.id_agent,
            options_account_id=account_id,
            options_underlying=symbol,
            nome=f"Opzioni {symbol}",
            descrizione="Chat della pagina Opzioni",
            chat_type=Chat.ChatType.OPTIONS,
            created_at=datetime.now(),
        )
        session.add(chat)
        session.commit()
    elif chat.id_agent != agent.id_agent:
        # Another agent was picked: the conversation continues with it.
        chat.id_agent = agent.id_agent
        session.add(chat)
        session.commit()
    return session.exec(select(Chat).options(selectinload(Chat.agent)).where(Chat.id == chat.id)).first()
