from __future__ import annotations

import enum
from datetime import datetime
from typing import TYPE_CHECKING, Optional

from sqlalchemy import (
    Boolean,
    Column,
    Computed,
    Enum as SAEnum,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship
from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from app.models.strategy import Strategy


def _enum_values_callable(enum_cls: type[enum.Enum]) -> list[str]:
    return [e.value for e in enum_cls]


class Agent(SQLModel, table=True):
    __table_args__ = (UniqueConstraint("user_id", "agent_name", name="uq_agent_user_name"),)

    id_agent: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("user.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    agent_name: str = Field(sa_column=Column(String(255), nullable=False))
    n8n_webhook: str = Field(sa_column=Column(String(512), nullable=False))
    is_default: bool = Field(sa_column=Column(Boolean, nullable=False, server_default="false"))
    # --- Kind (migr. 066, agent bridge F1) ----------------------------------
    # hosted   = runs in agent-svc and trades through strategies (the only kind
    #            that can be the manager of a strategy / live / backtest);
    # external = the identity of an agent running in the user's own
    #            orchestrator (OpenClaw, Hermes, Claude Code, Paperclip…) that
    #            reaches EdgeWalker through MCP / the API with a PAT bound to
    #            it. In v1 it designs, backtests and reads; it never trades.
    # Enforced by the services (agent_service.require_hosted_agent), never by
    # a schema constraint: the scenario "external agent with a strategy" must
    # stay openable without a migration (docs/valutazione-agent-bridge.md D2).
    kind: str = Field(
        default="hosted",
        sa_column=Column(String(16), nullable=False, server_default="hosted"),
    )

    # --- Persona (migr. 049) ---------------------------------------------
    # There is no agent_kind any more: every agent can both design a strategy
    # and trade it. What distinguishes agents is who they are, and that whole
    # block travels to n8n as `metadata.agent` in the webhook payload.
    #
    # `avatar` is a key of the FE's inline SVG set, `accent_color` a #RRGGBB
    # hex; `avatar_url` is an optional external image (we store no files).
    avatar: str = Field(
        default="analyst",
        sa_column=Column(String(64), nullable=False, server_default="analyst"),
    )
    accent_color: str = Field(
        default="#6c757d",
        sa_column=Column(String(16), nullable=False, server_default="#6c757d"),
    )
    avatar_url: Optional[str] = Field(
        default=None,
        sa_column=Column(String(1024), nullable=True),
    )
    description: Optional[str] = Field(
        default=None,
        sa_column=Column(Text, nullable=True),
    )
    risk_profile: str = Field(
        default="balanced",
        sa_column=Column(String(16), nullable=False, server_default="balanced"),
    )
    # Extensible traits: {horizon, max_risk_per_trade_pct, style, notes}.
    # default_factory (not default={}) so the empty dict is not shared between
    # instances; server_default keeps the column NOT NULL for raw SQL inserts.
    persona: dict = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False, server_default="{}"),
    )
    # --- Behaviour (migr. 058, fase 2 agent-svc) ---------------------------
    # {reasoning: quick|balanced|deep, autonomy: propose|execute,
    #  include_chart: bool, lessons_enabled: bool}. Validated by the schema
    # (AgentSettings); agent-svc reads the row and maps `reasoning` to the
    # real model through ai_model_policy. Never a model name in here.
    settings: dict = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False, server_default="{}"),
    )
    # --- Agent model (migr. 068, agent bridge F3) ---------------------------
    # tool_policy: {"<tool|group>": "allow"|"ask"|"off"}, validated with the
    # shared catalogue (edgewalker_platform.agent_tools). Empty = defaults
    # derived from settings.autonomy; an external agent never trades.
    tool_policy: dict = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False, server_default="{}"),
    )
    # Allowlist of agent_skill.name this agent loads (empty = all).
    skills: list = Field(
        default_factory=list,
        sa_column=Column(JSONB, nullable=False, server_default="[]"),
    )
    # Stable public name, unique per user (Agent Card / run endpoint).
    slug: Optional[str] = Field(default=None, sa_column=Column(String(64), nullable=True))
    # migr. 069: monthly cap on the AI credits spent by external runs
    # (POST /agents/{id}/runs, Paperclip, A2A). NULL = only the wallet limits.
    budget_credits_month: Optional[int] = Field(default=None, sa_column=Column(Integer, nullable=True))



class Chat(SQLModel, table=True):
    __allow_unmapped__ = True
    id: Optional[int] = Field(default=None, primary_key=True)

    user_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("user.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        description="ID dell'utente proprietario della chat",
    )

    id_agent: Optional[int] = Field(
        default=None,
        sa_column=Column(
            ForeignKey("agent.id_agent", ondelete="SET NULL"),
            nullable=True,
        ),
        description="FK all'agente associato alla chat",
    )

    # A chat is owned by exactly ONE context, expressed as a chat-side FK:
    # design -> strategy_id, backtest -> backtest_id, live -> live_id. Only one
    # of the three is set. All ON DELETE CASCADE, so deleting a context removes
    # its chat(s). This replaces the old `chat_type`-based discrimination.
    strategy_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey("strategies.id", ondelete="CASCADE"),
            nullable=True,
            index=True,
        ),
        description="FK alla strategia (SOLO chat di design)",
    )

    backtest_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey("strategy_backtests.id", ondelete="CASCADE"),
            nullable=True,
            index=True,
        ),
        description="FK al backtest proprietario (chat di backtest)",
    )

    live_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey("strategy_live.id", ondelete="CASCADE"),
            nullable=True,
            index=True,
        ),
        description="FK alla sessione live proprietaria (chat live per-sessione)",
    )

    # Chat di uno Studio (migr. 072): l'agente dello Studio lavora sul suo
    # notebook. La tabella `studio` e' di studio-svc (stesso DB) e NON sta
    # nei metadati del backend: la FK (ON DELETE CASCADE) vive solo nella
    # migrazione, qui la colonna e' un intero semplice, altrimenti il
    # bootstrap create_all fallisce con NoReferencedTableError.
    studio_id: Optional[int] = Field(
        default=None,
        sa_column=Column(Integer, nullable=True, index=True),
        description="Studio della chat (chat dello Studio); FK solo nella migrazione 072",
    )

    # Chat of the Options page (migr. 084): bound to an account and an option
    # underlying; agent-svc routes it to the "options" scope.
    options_account_id: Optional[int] = Field(
        default=None,
        sa_column=Column(Integer, ForeignKey("accounts.id", ondelete="CASCADE"), nullable=True, index=True),
        description="Account of the Options page chat",
    )
    options_underlying: Optional[str] = Field(
        default=None,
        max_length=64,
        description="Option underlying of the Options page chat, e.g. MNQZ6",
    )

    nome: str = Field(max_length=255, description="Nome della chat")
    descrizione: Optional[str] = Field(
        default=None,
        max_length=1000,
        description="Descrizione della chat",
    )

    class ChatType(str, enum.Enum):
        USER = "user"
        SYSTEM = "system"
        STRATEGY = "strategy"
        GENERIC = "generic"
        LIVE = "live"
        BACKTEST = "backtest"
        STUDIO = "studio"
        OPTIONS = "options"

    chat_type: "Chat.ChatType" = Field(
        sa_column=Column(
            SAEnum(ChatType, native_enum=False, values_callable=_enum_values_callable),
            nullable=False,
            server_default="user",
        ),
        description="Tipo chat: user|system|strategy|generic|live|backtest|studio|options",
    )
    created_at: datetime = Field(default_factory=datetime.now, description="Timestamp di creazione")

    n8n_session_id: Optional[str] = Field(
        default=None,
        sa_column=Column(
            String(255),
            Computed("id::text", persisted=True),
            unique=True,
            nullable=False,
        ),
        description="ID chat in formato string (usato da n8n_chat_histories)",
    )

    # Relationships
    chat_histories: list["N8nChatHistory"] = Relationship(
        sa_relationship=relationship(
            "N8nChatHistory",
            back_populates="chat",
            cascade="all, delete-orphan",
        )
    )

    # Owning context (exactly one is set). Design chats via strategy; run chats
    # via their run entity.
    strategy: Optional["Strategy"] = Relationship(
        sa_relationship=relationship(
            "Strategy",
            foreign_keys="[Chat.strategy_id]",
            back_populates="chats",
        )
    )

    backtest: Optional["BacktestResult"] = Relationship(
        sa_relationship=relationship(
            "BacktestResult",
            foreign_keys="[Chat.backtest_id]",
            back_populates="chat",
        )
    )

    live_session: Optional["StrategyLive"] = Relationship(
        sa_relationship=relationship(
            "StrategyLive",
            foreign_keys="[Chat.live_id]",
            back_populates="chat",
        )
    )

    agent: Optional["Agent"] = Relationship(
        sa_relationship=relationship(
            "Agent",
            foreign_keys="[Chat.id_agent]",
        )
    )

    @property
    def agent_name(self) -> Optional[str]:
        return self.agent.agent_name if self.agent else None

    @property
    def agent_webhook_url(self) -> Optional[str]:
        return self.agent.n8n_webhook if self.agent else None


from app.models.n8n_chat_history import N8nChatHistory  # noqa: E402
from app.models.strategy import Strategy  # noqa: E402

