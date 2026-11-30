from __future__ import annotations

from datetime import datetime, date, timezone
from decimal import Decimal
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

from sqlalchemy import Boolean, Column, Date, DateTime, Float, ForeignKey, Integer, Numeric, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship
from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from app.models.agent import Agent, Chat
    from app.models.live_trading import LiveOrder, LiveFill, LivePosition
    from app.models.strategy import LiveAlert


class BacktestStatus(str, Enum):
    """Status of a backtest execution.
    
    State transitions:
    - pending: Initial state when backtest is created
    - running: Set by n8n workflow when execution starts
    - completed: Set by n8n workflow on successful completion
    - failed: Set by n8n workflow on execution failure
    - error: Set by backend if webhook call fails (cannot start workflow)
    """
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    ERROR = "error"  # Backend error (webhook unreachable, etc.)


class LiveStatus(str, Enum):
    """Status of a live strategy execution.
    
    State transitions:
    - stopped: Initial state / after manual stop
    - starting: Container is being created
    - running: Container is running and processing events
    - paused: Container is running but rule conditions/alerts are suspended
    - stopping: Container stop requested
    - error: Container failed or crashed
    """
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    ERROR = "error"

    @classmethod
    def active_values(cls) -> frozenset[str]:
        """Statuses that represent a live session with a runner that is (or is
        expected to be) alive, i.e. worth opening the live view for.

        Explicitly excludes STOPPED (manually stopped) and ERROR (runner
        crashed): those must route the user back to the strategy design.
        """
        return frozenset({cls.STARTING.value, cls.RUNNING.value, cls.PAUSED.value, cls.STOPPING.value})


# Instance-dict slot (not a mapped column) holding the active live session
# resolved in bulk by ``strategy_service.list_strategies``; see ``Strategy.live``.
PRELOADED_LIVE_KEY = "_preloaded_live"


class Strategy(SQLModel, table=True):
    """Design-time strategy definition. No runtime/live state here."""
    __tablename__ = "strategies"
    __allow_unmapped__ = True
    # Name unique per (user, account) since migr. 053: the same strategy can
    # exist under the same name on two accounts (copy to a new Prop account).
    __table_args__ = (
        UniqueConstraint("user_id", "account_id", "name", name="uq_strategies_user_account_name"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)

    user_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("user.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    name: str = Field(sa_column=Column(String(255), nullable=False, index=True))

    # Declarative strategy syntax/config
    definition: Any = Field(sa_column=Column(JSONB, nullable=False))

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )
    # Who made the last change (migr. 066): the user from the UI, an agent
    # through a bound PAT, the hosted agent from a turn. See core/actor.py.
    updated_by: Optional[Any] = Field(default=None, sa_column=Column(JSONB, nullable=True))

    # ── ACCOUNT BINDING (single source of truth, mandatory from birth) ──
    # The trading account this strategy belongs to. Live sessions inherit it;
    # the datafeed connection below is derived from it.
    account_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("accounts.id", ondelete="RESTRICT"),
            nullable=False,
            index=True,
        ),
    )

    # ── DATAFEED BINDING (denormalized: == account.connection_id) ──
    # Written by the backend from the bound account, never by the client.
    connection_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("connections.id", ondelete="RESTRICT"),
            nullable=False,
            index=True,
        ),
    )

    account: Optional["Account"] = Relationship(
        sa_relationship=relationship(
            "Account",
            foreign_keys="[Strategy.account_id]",
        )
    )

    # AI Agent Manager – the agent overseeing this strategy's live execution
    manager_agent_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey("agent.id_agent", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )

    # Backtest whose output playbook is the strategy's current one (migr. 062):
    # default input of new backtests and default attachment of live.
    playbook_backtest_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey("strategy_backtests.id", ondelete="SET NULL", use_alter=True),
            nullable=True,
        ),
    )

    # UI layout persistence (grid positions, time range, timezone)
    layout_config: Optional[Any] = Field(
        default=None,
        sa_column=Column(JSONB, nullable=True),
    )

    # Starred by the owner (migr. 071): the header dropdown lists only the
    # favourites and the Strategies page pins them above the account groups.
    # A UI preference: toggling it does not bump updated_at/updated_by.
    is_favorite: bool = Field(
        default=False,
        sa_column=Column(Boolean, nullable=False, server_default="false"),
    )

    manager_agent: Optional["Agent"] = Relationship(
        sa_relationship=relationship(
            "Agent",
            foreign_keys="[Strategy.manager_agent_id]",
        )
    )

    backtests: list["BacktestResult"] = Relationship(
        sa_relationship=relationship(
            "BacktestResult",
            # strategies.playbook_backtest_id adds a second FK between the two
            # tables: the collection follows the child's strategy_id only.
            foreign_keys="[BacktestResult.strategy_id]",
            back_populates="strategy",
            cascade="all, delete-orphan",
        )
    )

    # Design chats. Only design chats carry `chat.strategy_id` now (run chats are
    # owned via chat.backtest_id / chat.live_id), so this collection IS the
    # strategy's design chats — a plain FK relationship, no discriminator.
    chats: list["Chat"] = Relationship(
        sa_relationship=relationship(
            "Chat",
            foreign_keys="[Chat.strategy_id]",
            back_populates="strategy",
            cascade="all, delete-orphan",
            passive_deletes=True,
            order_by="Chat.created_at.desc()",
        )
    )

    # One-to-many: a strategy can have multiple live sessions (history)
    live_sessions: list["StrategyLive"] = Relationship(
        sa_relationship=relationship(
            "StrategyLive",
            back_populates="strategy",
            cascade="all, delete-orphan",
            order_by="StrategyLive.id.desc()",
        )
    )

    @property
    def live(self) -> Optional["StrategyLive"]:
        """Return the active live session, if any.

        A session counts as "live" only if its runner is (or is expected to be)
        alive — see LiveStatus.active_values(). A crashed (error) or stopped
        session is NOT returned, so the caller routes the user to the strategy
        design instead of into a dead live view.

        The list endpoint resolves the active session of every strategy with
        one query and parks it under ``PRELOADED_LIVE_KEY``: reading it from
        there avoids hydrating the whole session history (heavy JSONB rows)
        only to pick one.
        """
        if PRELOADED_LIVE_KEY in self.__dict__:
            return self.__dict__[PRELOADED_LIVE_KEY]
        if not self.live_sessions:
            return None
        # live_sessions is ordered id DESC (most recent first).
        active = LiveStatus.active_values()
        for sl in self.live_sessions:
            if sl.status in active:
                return sl
        return None


class StrategyLive(SQLModel, table=True):
    """Runtime state for a live strategy execution."""
    __tablename__ = "strategy_live"
    __allow_unmapped__ = True

    id: Optional[int] = Field(default=None, primary_key=True)

    strategy_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("strategies.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    manager_agent_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey("agent.id_agent", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )

    status: str = Field(
        default=LiveStatus.STOPPED.value,
        sa_column=Column(String(20), nullable=False, index=True),
    )
    container_id: Optional[str] = Field(
        default=None,
        sa_column=Column(String(100), nullable=True),
    )
    symbol: Optional[str] = Field(
        default=None,
        sa_column=Column(String(30), nullable=True),
    )
    timeframe: Optional[str] = Field(
        default=None,
        sa_column=Column(String(10), nullable=True),
    )
    account_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey("accounts.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
    connection_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey("connections.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
    # Snapshot of the strategy definition at live session creation time.
    # Decoupled from the design — used on restart.
    definition: Optional[Any] = Field(
        default=None,
        sa_column=Column(JSONB, nullable=True),
    )
    started_at: Optional[datetime] = Field(
        default=None,
        sa_column=Column(DateTime(timezone=True), nullable=True),
    )
    # Who started the session (migr. 066), see core/actor.py.
    started_by: Optional[Any] = Field(default=None, sa_column=Column(JSONB, nullable=True))
    stopped_at: Optional[datetime] = Field(
        default=None,
        sa_column=Column(DateTime(timezone=True), nullable=True),
    )
    error_message: Optional[str] = Field(
        default=None,
        sa_column=Column(Text, nullable=True),
    )
    metrics: Optional[Any] = Field(
        default=None,
        sa_column=Column(JSONB, nullable=True),
    )

    # Playbook attached at launch (migr. 062): the output of one backtest, or
    # None. Audit only — live never writes lessons.
    playbook_backtest_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey("strategy_backtests.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )

    # UI layout persistence (grid widget positions, chart settings)
    layout_config: Optional[Any] = Field(
        default=None,
        sa_column=Column(JSONB, nullable=True),
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )

    # Relationships
    strategy: Strategy = Relationship(
        sa_relationship=relationship("Strategy", back_populates="live_sessions")
    )

    # This session's confined chat (chat.live_id -> this row). A restart creates
    # a new StrategyLive, hence a fresh empty chat. Deleting the session
    # cascade-deletes its chat via the DB FK.
    chat: Optional["Chat"] = Relationship(
        sa_relationship=relationship(
            "Chat",
            foreign_keys="[Chat.live_id]",
            back_populates="live_session",
            uselist=False,
            passive_deletes=True,
        )
    )

    @property
    def chat_id(self) -> Optional[int]:
        """Read-only id of this session's chat (the FK now lives on chat.live_id)."""
        return self.chat.id if self.chat is not None else None

    manager_agent: Optional["Agent"] = Relationship(
        sa_relationship=relationship("Agent", foreign_keys="[StrategyLive.manager_agent_id]")
    )

    orders: list["LiveOrder"] = Relationship(
        sa_relationship=relationship("LiveOrder", back_populates="strategy_live")
    )
    fills: list["LiveFill"] = Relationship(
        sa_relationship=relationship("LiveFill", back_populates="strategy_live")
    )
    positions: list["LivePosition"] = Relationship(
        sa_relationship=relationship("LivePosition", back_populates="strategy_live")
    )
    alerts: list["LiveAlert"] = Relationship(
        sa_relationship=relationship(
            "LiveAlert",
            back_populates="strategy_live",
            cascade="all, delete-orphan",
            order_by="LiveAlert.created_at.desc()",
        )
    )


class LiveAlert(SQLModel, table=True):
    """Persistent alert definition for a live strategy session."""
    __tablename__ = "live_alert"
    __allow_unmapped__ = True

    id: Optional[int] = Field(default=None, primary_key=True)

    strategy_live_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("strategy_live.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    request_id: Optional[str] = Field(
        default=None,
        sa_column=Column(String(100), nullable=True, index=True),
    )
    name: str = Field(sa_column=Column(String(255), nullable=False))
    trigger_type: str = Field(sa_column=Column(String(32), nullable=False, index=True))
    trigger: Any = Field(sa_column=Column(JSONB, nullable=False))
    recipient: str = Field(default="agent", sa_column=Column(String(32), nullable=False))
    fire_mode: str = Field(default="once", sa_column=Column(String(16), nullable=False))
    enabled: bool = Field(default=True, sa_column=Column(Boolean, nullable=False, server_default="true"))
    status: str = Field(default="active", sa_column=Column(String(20), nullable=False, index=True))
    message: Optional[str] = Field(default=None, sa_column=Column(Text, nullable=True))
    expires_at: Optional[datetime] = Field(
        default=None,
        sa_column=Column(DateTime(timezone=True), nullable=True),
    )
    last_triggered_at: Optional[datetime] = Field(
        default=None,
        sa_column=Column(DateTime(timezone=True), nullable=True),
    )
    trigger_count: int = Field(default=0, sa_column=Column(Integer, nullable=False, server_default="0"))
    last_triggered_price: Optional[float] = Field(default=None, sa_column=Column(Float, nullable=True))
    last_error: Optional[str] = Field(default=None, sa_column=Column(Text, nullable=True))
    target: Optional[Any] = Field(default=None, sa_column=Column(JSONB, nullable=True))
    metadata_json: Optional[Any] = Field(
        default=None,
        sa_column=Column("metadata", JSONB, nullable=True),
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )

    strategy_live: "StrategyLive" = Relationship(
        sa_relationship=relationship("StrategyLive", back_populates="alerts")
    )


class BacktestResult(SQLModel, table=True):
    __tablename__ = "strategy_backtests"
    __allow_unmapped__ = True

    id: Optional[int] = Field(default=None, primary_key=True)

    strategy_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("strategies.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )


    # Agent that executes this backtest via n8n webhook
    agent_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey("agent.id_agent", ondelete="SET NULL"),
            nullable=True,
            index=True,
        )
    )

    # ── INPUT (immutable after creation) ──
    symbol: str = Field(sa_column=Column(String(32), nullable=False, index=True))
    start_date: date = Field(sa_column=Column(Date, nullable=False))
    end_date: date = Field(sa_column=Column(Date, nullable=False))
    
    # Data source parameters (for fetch)
    source: Optional[str] = Field(default="ibkr", sa_column=Column(String(20), nullable=True))
    timeframe: Optional[str] = Field(default="5m", sa_column=Column(String(10), nullable=True))
    # Replay clock finer than the primary chart (migr. 064); NULL = primary chart bars
    simulation_timeframe: Optional[str] = Field(default=None, sa_column=Column(String(10), nullable=True))
    # How the run is executed (migr. 075): "replay" = runner container fed by
    # Redis streams at a pace (forming bars, agent turns); "bulk" = rules
    # applied in-process over the whole dataset on closed bars, no agent.
    mode: str = Field(default="replay", sa_column=Column(String(16), nullable=False, server_default="replay"))
    # Parameter exploration of a bulk run (migr. 076): {"request": {...},
    # "state": {...}}. The backend writes "request" once at creation and
    # never "state", which belongs to the coordinator. NULL = no exploration.
    exploration: Optional[Any] = Field(default=None, sa_column=Column(JSONB, nullable=True))
    asset: Optional[str] = Field(default="stock", sa_column=Column(String(20), nullable=True))
    rth: Optional[bool] = Field(default=True, sa_column=Column(String(10), nullable=True))  # stored as string for simplicity
    
    # IBKR-specific parameters
    ibkr_config: Optional[str] = Field(default=None, sa_column=Column(String(255), nullable=True))
    exchange: Optional[str] = Field(default="SMART", sa_column=Column(String(20), nullable=True))
    currency: Optional[str] = Field(default="USD", sa_column=Column(String(10), nullable=True))
    expiry: Optional[str] = Field(default=None, sa_column=Column(String(20), nullable=True))
    
    # Backtest execution parameters
    initial_capital: Optional[float] = Field(default=100000.0, sa_column=Column(Float, nullable=True))
    commission: Optional[float] = Field(default=0.0, sa_column=Column(Float, nullable=True))
    
    # Additional config overrides (JSONB)
    parameters: Optional[Any] = Field(default=None, sa_column=Column(JSONB, nullable=True))

    # Full strategy configuration snapshot at creation time (immutable)
    config: Optional[Any] = Field(default=None, sa_column=Column(JSONB, nullable=True))

    # ── STATUS ──
    status: str = Field(
        default=BacktestStatus.PENDING.value,
        sa_column=Column(String(20), nullable=False, index=True),
    )
    started_at: Optional[datetime] = Field(
        default=None,
        sa_column=Column(DateTime(timezone=True), nullable=True),
    )
    completed_at: Optional[datetime] = Field(
        default=None,
        sa_column=Column(DateTime(timezone=True), nullable=True),
    )
    error_message: Optional[str] = Field(
        default=None,
        sa_column=Column(Text, nullable=True),
    )
    # Tail of the runner container's log, captured by the backend reaper
    # before it removes an exited runner of a failed run (migr. 065): the
    # container is gone minutes after the failure and with it the only
    # evidence of what the runner was doing.
    runner_log_tail: Optional[str] = Field(default=None, sa_column=Column(Text, nullable=True))
    # Why a terminal failed/error row ended (migr. 073): user_stop | shutdown |
    # agent_timeout | runner_attach | data | start | internal. The backend
    # writes user_stop before the cancel, the coordinator fills the rest.
    failure_kind: Optional[str] = Field(default=None, sa_column=Column(String(32), nullable=True))
    # The attempt this row repeats (F0 "Riprova", migr. 073): same inputs and
    # config snapshot, fresh chat and playbook copy, its own id everywhere.
    retried_from_backtest_id: Optional[int] = Field(
        default=None,
        sa_column=Column(Integer, ForeignKey("strategy_backtests.id", ondelete="SET NULL"), nullable=True, index=True),
    )

    # ── OUTPUT (populated on completion by n8n workflow) ──
    # Raw stats dict from edgewalker/backtesting.py
    metrics: Optional[Any] = Field(default=None, sa_column=Column(JSONB, nullable=True))

    # The agent's final evaluation of the run (migr. 063): axis scores for the
    # radar, overall score_pct, diagnosis and hints.
    agent_evaluation: Optional[Any] = Field(default=None, sa_column=Column(JSONB(none_as_null=True), nullable=True))
    
    # Key metrics extracted for easy querying (from edgewalker BacktestResult.stats)
    return_pct: Optional[float] = Field(default=None, sa_column=Column(Float, nullable=True))
    sharpe_ratio: Optional[float] = Field(default=None, sa_column=Column(Float, nullable=True))
    max_drawdown_pct: Optional[float] = Field(default=None, sa_column=Column(Float, nullable=True))
    win_rate_pct: Optional[float] = Field(default=None, sa_column=Column(Float, nullable=True))
    profit_factor: Optional[float] = Field(default=None, sa_column=Column(Float, nullable=True))
    total_trades: Optional[int] = Field(default=None, sa_column=Column(Integer, nullable=True))
    equity_final: Optional[float] = Field(default=None, sa_column=Column(Float, nullable=True))
    equity_peak: Optional[float] = Field(default=None, sa_column=Column(Float, nullable=True))
    
    # HTML report path/URL
    html_report_url: Optional[str] = Field(
        default=None,
        sa_column=Column(String(500), nullable=True),
    )

    # UI layout persistence (grid positions, time range, timezone)
    layout_config: Optional[Any] = Field(
        default=None,
        sa_column=Column(JSONB, nullable=True),
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )

    strategy: Strategy | None = Relationship(
        sa_relationship=relationship(
            "Strategy", foreign_keys="[BacktestResult.strategy_id]", back_populates="backtests"
        )
    )

    # This backtest's dedicated chat (chat.backtest_id -> this row). Deleting the
    # backtest cascade-deletes its chat via the DB FK.
    chat: Optional["Chat"] = Relationship(
        sa_relationship=relationship(
            "Chat",
            foreign_keys="[Chat.backtest_id]",
            back_populates="backtest",
            uselist=False,
            passive_deletes=True,
        )
    )

    @property
    def chat_id(self) -> Optional[int]:
        """Read-only id of this backtest's chat (the FK now lives on chat.backtest_id)."""
        return self.chat.id if self.chat is not None else None

    agent: "Agent | None" = Relationship(
        sa_relationship=relationship("Agent")
    )

    trades: list["BacktestTrade"] = Relationship(
        sa_relationship=relationship(
            "BacktestTrade",
            back_populates="backtest",
            cascade="all, delete-orphan",
        )
    )


class BacktestTrial(SQLModel, table=True):
    """One trial of a backtest's parameter exploration (migr. 076).

    Written by the coordinator only: the values tried (``params``, keyed
    ``main.bb.timeperiod`` / ``params.sl_atr``) and the scalar measures over
    the whole period, the in-sample and the out-of-sample segments. No
    ledger, no dataset. ``trial_index`` 0 is the backtest itself.
    """
    __tablename__ = "strategy_backtest_trials"
    __table_args__ = (
        UniqueConstraint("backtest_id", "trial_index", name="uq_strategy_backtest_trials_backtest_index"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    backtest_id: int = Field(
        sa_column=Column(Integer, ForeignKey("strategy_backtests.id", ondelete="CASCADE"), nullable=False, index=True)
    )
    trial_index: int = Field(sa_column=Column(Integer, nullable=False))
    is_reference: bool = Field(default=False, sa_column=Column(Boolean, nullable=False, default=False))
    params: Any = Field(default=None, sa_column=Column(JSONB, nullable=False))
    metrics: Optional[Any] = Field(default=None, sa_column=Column(JSONB, nullable=True))
    in_sample: Optional[Any] = Field(default=None, sa_column=Column(JSONB, nullable=True))
    out_of_sample: Optional[Any] = Field(default=None, sa_column=Column(JSONB, nullable=True))
    error: Optional[str] = Field(default=None, sa_column=Column(Text, nullable=True))
    elapsed_s: Optional[float] = Field(default=None, sa_column=Column(Float, nullable=True))


class BacktestTrade(SQLModel, table=True):
    """Trade record from backtest execution.
    
    Aligned with edgewalker's TradeRecord dataclass.
    """
    __tablename__ = "strategy_backtest_trades"
    __allow_unmapped__ = True

    id: Optional[int] = Field(default=None, primary_key=True)

    backtest_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("strategy_backtests.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    # Redundant but useful for filtering without join
    strategy_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("strategies.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    # Trade timing (from edgewalker TradeRecord)
    entry_time: datetime = Field(sa_column=Column(DateTime(timezone=True), nullable=False, index=True))
    exit_time: Optional[datetime] = Field(default=None, sa_column=Column(DateTime(timezone=True), nullable=True))
    
    # Trade direction: 'long' or 'short'
    direction: str = Field(sa_column=Column(String(8), nullable=False))
    
    # Position size
    size: float = Field(sa_column=Column(Numeric(20, 8), nullable=False))

    # Prices
    entry_price: float = Field(sa_column=Column(Numeric(20, 8), nullable=False))
    exit_price: Optional[float] = Field(default=None, sa_column=Column(Numeric(20, 8), nullable=True))

    # P&L
    pnl: Optional[float] = Field(default=None, sa_column=Column(Numeric(20, 8), nullable=True))
    pnl_pct: Optional[float] = Field(default=None, sa_column=Column(Float, nullable=True))
    
    # Session context (for session-based strategies)
    session_date: Optional[date] = Field(default=None, sa_column=Column(Date, nullable=True))
    
    # Exit reason (stop_loss, take_profit, end_of_session, etc.)
    exit_reason: Optional[str] = Field(default=None, sa_column=Column(String(50), nullable=True))
    
    # Additional data as JSON (called 'extra' to avoid SQLAlchemy reserved 'metadata')
    extra: Optional[Any] = Field(default=None, sa_column=Column(JSONB, nullable=True))

    backtest: BacktestResult | None = Relationship(
        sa_relationship=relationship("BacktestResult", back_populates="trades")
    )


# Import at end to avoid circular imports
from app.models.agent import Agent  # noqa: E402, F401
from app.models.connection import Account  # noqa: E402, F401
