from datetime import datetime
from typing import Literal, Any, Optional

from pydantic import BaseModel, Field

from app.models.agent import Chat


class ChatCreate(BaseModel):
    nome: str
    descrizione: Optional[str] = None
    chat_type: Optional[Chat.ChatType] = None
    user_id: Optional[int] = None
    strategy_id: Optional[int] = None
    id_agent: Optional[int] = None


class ChatRead(BaseModel):
    id: int
    id_agent: Optional[int]
    agent_name: Optional[str] = None
    agent_webhook_url: Optional[str] = None
    user_id: Optional[int]
    strategy_id: Optional[int]
    studio_id: Optional[int] = None
    options_account_id: Optional[int] = None
    options_underlying: Optional[str] = None
    nome: str
    descrizione: Optional[str]
    chat_type: Chat.ChatType
    created_at: datetime
    n8n_session_id: Optional[str]

    class Config:
        from_attributes = True


class ChatHistoryMessageRead(BaseModel):
    id: int
    session_id: str
    message: dict[str, Any]
    text: str
    message_type: Optional[str] = None
    sender_kind: Optional[str] = None
    sender_label: Optional[str] = None
    timestamp: Optional[datetime] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    format: Optional[str] = None


class ChatHistoryPage(BaseModel):
    chat_id: int
    session_id: str
    items: list[ChatHistoryMessageRead]
    limit: int
    next_before: Optional[int] = None
    has_more: bool


class ChatSendMessageRequest(BaseModel):
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatAskCreateRequest(BaseModel):
    """A question the agent asks in the middle of a turn (services/user_ask.py)."""

    question: str
    options: list[str]
    kind: Literal["choice", "confirm"] = "choice"
    allow_text: bool = True
    timeout_seconds: float = Field(default=180.0, ge=10, le=900)
    turn_id: str = Field(default="", max_length=64)
    request_id: str = Field(default="", max_length=128)
    agent_name: str = Field(default="", max_length=255)


class ChatAskAnswerRequest(BaseModel):
    """Answer to a mid-turn question of the agent: exactly one of the three."""

    option: Optional[int] = None
    text: Optional[str] = Field(default=None, max_length=500)
    skip: bool = False


class ChatHistoryAppendRequest(BaseModel):
    """Append one row to the chat history without invoking the agent.

    Used by the strategy-runner to record WHO is interrogating the agent
    (rule / alert / lifecycle event) before the agent webhook is called, so
    the question shows up attributed while the answer is still streaming.
    """

    text: str
    message_type: Literal["human", "ai", "system"] = "human"
    sender_kind: Optional[str] = None
    sender_label: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatHistoryAppendResponse(BaseModel):
    status: str
    chat_id: int
    session_id: str
    message_id: int


class ChatSendMessageResponse(BaseModel):
    status: str
    chat_id: int
    session_id: str
    request_id: Optional[str] = None
