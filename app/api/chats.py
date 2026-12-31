import asyncio
import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from sqlmodel import Session

from app.db.database import get_session
from app.models.user import User
from app.schemas.chat import (
    ChatHistoryAppendRequest,
    ChatHistoryAppendResponse,
    ChatAskAnswerRequest,
    ChatAskCreateRequest,
    ChatHistoryPage,
    ChatSendMessageRequest,
    ChatSendMessageResponse,
)
from app.schemas.chat import ChatRead
from app.services.chat_ask_service import answer_ask, close_ask, open_ask, read_pending_ask, wait_answer
from app.services.chat_realtime import subscribe, unsubscribe
from app.services.studio_chat_service import get_or_create_studio_chat
from app.services.options_chat_service import get_or_create_options_chat
from app.services.chat_service import (
    ASKER_KINDS,
    get_chat_session_id,
    list_chat_history,
    persist_asker_message,
    resolve_asker_from_claims,
    send_chat_message,
    stream_chat_message,
)
from app.utils.auth_utils import (
    AuthPrincipal,
    get_current_active_or_runner_user,
    get_current_active_principal,
    get_current_active_user,
)
from app.utils.redis_async import close_pubsub, get_async_redis

logger = logging.getLogger(__name__)

CHAT_EVENT_HEARTBEAT_SECONDS = 15.0

# Redis channel where runners publish streamed agent-turn chunks
# (see strategy-runner ChatStreamPublisher). Payload types map 1:1 onto the
# SSE events emitted to the frontend.
from app.services.chat_service import CHAT_STREAM_CHANNEL_PREFIX, read_active_turn  # noqa: E402
_AGENT_TURN_EVENT_MAP = {
    "turn_start": "agent_turn_start",
    "delta": "agent_delta",
    "tool_call": "agent_tool_call",
    "activity": "agent_activity",
    # Mid-turn question to the trader and its outcome (services/user_ask.py):
    # published on the same channel by chat_ask_service.
    "ask": "agent_ask",
    "ask_resolved": "agent_ask_resolved",
    "turn_end": "agent_turn_end",
    "turn_error": "agent_turn_error",
}

router = APIRouter(prefix="/chats", tags=["chats"])

# Runner-facing routes live on a separate router: ``router`` is mounted in
# main.py with a router-level ``get_current_active_user`` dependency that
# rejects runner-delegated tokens before any endpoint dependency runs, so an
# endpoint declared there can never be reached by the strategy-runner.
runner_router = APIRouter(prefix="/chats", tags=["chats"])


@router.get("/options", response_model=ChatRead)
def get_options_chat_endpoint(
    account_id: int = Query(..., description="Account the Options page is on"),
    underlying: str = Query(..., min_length=1, max_length=64, description="Option underlying, e.g. MNQZ6"),
    agent_id: int | None = Query(None, description="Agent to talk to; omitted = the one the chat already has"),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """The chat of the Options page for an account and an underlying (created
    on first use). 409 when no agent is given and the chat has none, or when
    the agent cannot read market data (tool policy, external)."""
    return get_or_create_options_chat(session, current_user.id, account_id=account_id, underlying=underlying, agent_id=agent_id)


@router.get("/studio/{studio_id}", response_model=ChatRead)
def get_studio_chat_endpoint(
    studio_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """The chat of a Studio (created on first use with the Studio's agent).
    Under /chats and not /studios: in production /studios is routed to
    studio-svc. 409 when the Studio has no usable agent."""
    return get_or_create_studio_chat(session, studio_id, current_user.id)


@router.get("/{chat_id}/messages", response_model=ChatHistoryPage)
def list_chat_messages_endpoint(
    chat_id: int,
    limit: int = Query(default=20, ge=1, le=100),
    before_id: int | None = Query(default=None, ge=1),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    return list_chat_history(
        session,
        chat_id=chat_id,
        user_id=current_user.id,
        limit=limit,
        before_id=before_id,
    )


@router.post("/{chat_id}/messages", response_model=ChatSendMessageResponse)
def send_chat_message_endpoint(
    chat_id: int,
    payload: ChatSendMessageRequest,
    session: Session = Depends(get_session),
    principal: AuthPrincipal = Depends(get_current_active_principal),
):
    sender_kind, sender_label = resolve_asker_from_claims(principal.claims)
    return send_chat_message(
        session,
        chat_id=chat_id,
        user_id=principal.user.id,
        text=payload.text,
        metadata=payload.metadata,
        sender_kind=sender_kind,
        sender_label=sender_label,
    )


@runner_router.post("/{chat_id}/history", response_model=ChatHistoryAppendResponse)
def append_chat_history_endpoint(
    chat_id: int,
    payload: ChatHistoryAppendRequest,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_or_runner_user),
):
    """Record an attributed message in the chat history WITHOUT calling the agent.

    Called by the strategy-runner right before it dispatches a rule/alert/
    lifecycle prompt to the n8n webhook, so the FE shows who is interrogating
    the agent while the reply streams. Ownership is enforced through the
    runner's delegated token (same user as the strategy owner).
    """
    session_id = get_chat_session_id(session, chat_id=chat_id, user_id=current_user.id)
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Message text is required")
    sender_kind = payload.sender_kind if payload.sender_kind in ASKER_KINDS else "runner"
    message_id = persist_asker_message(
        session,
        session_id=session_id,
        text=text,
        sender_kind=sender_kind,
        sender_label=payload.sender_label,
        metadata=payload.metadata,
        message_type=payload.message_type,
    )
    return ChatHistoryAppendResponse(
        status="ok", chat_id=chat_id, session_id=session_id, message_id=message_id
    )


@router.post("/{chat_id}/messages/stream")
async def stream_chat_message_endpoint(
    chat_id: int,
    payload: ChatSendMessageRequest,
    session: Session = Depends(get_session),
    principal: AuthPrincipal = Depends(get_current_active_principal),
):
    sender_kind, sender_label = resolve_asker_from_claims(principal.claims)
    request_id, event_stream = await stream_chat_message(
        session,
        chat_id=chat_id,
        user_id=principal.user.id,
        text=payload.text,
        metadata=payload.metadata,
        sender_kind=sender_kind,
        sender_label=sender_label,
    )
    return StreamingResponse(
        event_stream,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Chat-Request-Id": request_id,
        },
    )


# Asker side of the mid-turn questions (services/user_ask.py): the agent
# service calls these with the token of the turn, which in a live session is
# the runner's — hence the runner router.
@runner_router.post("/{chat_id}/asks", status_code=201)
async def open_chat_ask_endpoint(
    chat_id: int,
    payload: ChatAskCreateRequest,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_or_runner_user),
):
    """Ask the chat's owner a question in the middle of an agent turn."""
    session_id = get_chat_session_id(session, chat_id=chat_id, user_id=current_user.id)
    session.close()
    return await open_ask(session_id, **payload.model_dump())


@runner_router.get("/{chat_id}/asks/{ask_id}/wait")
async def wait_chat_ask_endpoint(
    chat_id: int,
    ask_id: str,
    seconds: float = Query(default=10.0, ge=1.0, le=20.0),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_or_runner_user),
):
    """Long poll for the answer: ``pending`` (ask again), ``answered`` /
    ``skipped``, ``timeout`` or ``gone``."""
    session_id = get_chat_session_id(session, chat_id=chat_id, user_id=current_user.id)
    session.close()
    return await wait_answer(session_id, ask_id, seconds=seconds)


@runner_router.delete("/{chat_id}/asks/{ask_id}")
async def close_chat_ask_endpoint(
    chat_id: int,
    ask_id: str,
    reason: str = Query(default="cancelled"),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_or_runner_user),
):
    """The asker withdraws its question (turn over or cancelled)."""
    session_id = get_chat_session_id(session, chat_id=chat_id, user_id=current_user.id)
    session.close()
    return await close_ask(session_id, ask_id, reason=reason)


@router.get("/{chat_id}/asks/pending")
async def get_pending_chat_ask_endpoint(
    chat_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """The question the agent is waiting on in this chat, or ``null``."""
    session_id = get_chat_session_id(session, chat_id=chat_id, user_id=current_user.id)
    session.close()
    return {"pending_ask": await read_pending_ask(session_id)}


@router.post("/{chat_id}/asks/{ask_id}/answer")
async def answer_chat_ask_endpoint(
    chat_id: int,
    ask_id: str,
    payload: ChatAskAnswerRequest,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """Answer a question the agent asked in the middle of a turn: one of
    ``option`` (index of a button), ``text`` or ``skip``. The turn that is
    waiting resumes with it."""
    session_id = get_chat_session_id(session, chat_id=chat_id, user_id=current_user.id)
    session.close()
    return await answer_ask(
        session_id, ask_id, option=payload.option, text=payload.text, skip=payload.skip, user_id=current_user.id
    )


@router.get("/{chat_id}/events")
async def chat_events_endpoint(
    chat_id: int,
    request: Request,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_active_user),
):
    """SSE stream with chat realtime events.

    Emits ``new_message`` whenever a row is inserted in ``n8n_chat_histories``
    for this chat's session (frontends then refresh via
    ``GET /chats/{id}/messages``), plus ``agent_turn_start`` / ``agent_delta``
    / ``agent_turn_end`` / ``agent_turn_error`` relayed from the Redis channel
    ``chat-stream:{session_id}`` where runners publish the n8n agent stream.
    Redis being unavailable degrades to new_message-only behaviour.
    """
    session_id = get_chat_session_id(session, chat_id=chat_id, user_id=current_user.id)
    # Release the pooled DB connection before streaming: the get_session
    # dependency is torn down only when the response completes, and an SSE
    # response lives for minutes — a held session sits idle in transaction
    # until the Postgres guardrail kills it after 60s.
    session.close()
    queue = subscribe(session_id)

    async def event_stream() -> AsyncIterator[str]:
        events: asyncio.Queue[tuple[str, dict]] = asyncio.Queue()
        pump_tasks: list[asyncio.Task] = []
        pubsub = None

        async def pump_pg_notify() -> None:
            while True:
                row_id = await queue.get()
                await events.put(("new_message", {"id": row_id}))

        pump_tasks.append(asyncio.create_task(pump_pg_notify()))

        redis_client = get_async_redis()
        if redis_client is not None:
            try:
                pubsub = redis_client.pubsub()
                await pubsub.subscribe(f"{CHAT_STREAM_CHANNEL_PREFIX}{session_id}")

                async def pump_agent_stream() -> None:
                    while True:
                        message = await pubsub.get_message(
                            ignore_subscribe_messages=True, timeout=5.0
                        )
                        if not message or message.get("type") != "message":
                            continue
                        try:
                            payload = json.loads(message.get("data") or "")
                        except (TypeError, ValueError):
                            continue
                        event_name = _AGENT_TURN_EVENT_MAP.get(payload.get("type"))
                        if event_name:
                            await events.put((event_name, payload))

                pump_tasks.append(asyncio.create_task(pump_agent_stream()))
            except Exception as exc:  # noqa: BLE001 - relay is best-effort
                logger.warning("chat %s: agent stream relay unavailable: %s", chat_id, exc)
                if pubsub is not None:
                    await close_pubsub(pubsub)
                    pubsub = None

        try:
            # Initial connected marker so clients know the subscription is live.
            # ``active_turn``: the channel has no history, so a client that
            # connects mid-turn learns here that the agent is at work.
            ready = {
                "session_id": session_id,
                "active_turn": await read_active_turn(session_id),
                # a question the agent is waiting on survives a page reload
                "pending_ask": await read_pending_ask(session_id),
            }
            yield f"event: ready\ndata: {json.dumps(ready)}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event_name, payload = await asyncio.wait_for(
                        events.get(), timeout=CHAT_EVENT_HEARTBEAT_SECONDS
                    )
                except asyncio.TimeoutError:
                    # SSE comment as keep-alive (ignored by EventSource clients)
                    yield ": ping\n\n"
                    continue
                yield f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"
        finally:
            for task in pump_tasks:
                task.cancel()
            unsubscribe(session_id, queue)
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