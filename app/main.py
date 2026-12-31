from fastapi import Depends, FastAPI, Request
from contextlib import asynccontextmanager
import logging
import os
import uuid
import contextlib
import asyncio
from pathlib import Path

from starlette.middleware.base import BaseHTTPMiddleware

from app.core.actor import reset_current_actor, set_current_actor
from app.services.webhook_dispatcher import dispatcher_loop
from app.services.webhook_sources import start_webhook_sources, stop_webhook_sources
from app.core.config import settings
from app.observability import init_telemetry, instrument_app
from app.db.database import create_db_and_tables, get_session_context
from app.services.user_service import ensure_bootstrap_admin
from app.services.strategy_template_service import sync_system_templates
from app.api.auth import router as auth_router
from app.api.onboarding import router as onboarding_router
from app.api.users import router as users_router
from app.api.admin_users import router as admin_users_router
from app.api.healthcheck import router as system_router
from app.api.agents import router as agents_router
from app.api.chats import router as chats_router
from app.api.chats import runner_router as chats_runner_router
from app.api.strategies import router as strategies_router
from app.api.strategy_templates import router as strategy_templates_router
from app.api.backtests import router as backtests_router
from app.api.scans import router as scans_router
from app.api.watchlist import router as watchlist_router
from app.api.option_strategies import router as option_strategies_router
from app.api.marketdata import router as marketdata_router
from app.api.live import router as live_router
from app.api.runners import router as runners_router
from app.api.accounts import router as accounts_router
from app.api.agent_lessons import router as agent_lessons_router
from app.api.connections import router as connections_router
from app.api.brokers import router as brokers_router
from app.api.tws_launch import router as tws_launch_router
from app.api.pats import router as pats_router
from app.api.webhooks import router as webhooks_router
from app.api.user_events import router as user_events_router
from app.api.agent_model import action_router, agents_ext_router, skills_router
from app.api.agent_runs import a2a_router, runs_router
from app.services.agent_action_service import sweeper_loop as action_sweeper_loop
from app.api.lab import router as lab_router
from app.api.secrets import router as secrets_router
from app.api.studio_access import router as studio_access_router
from app.api.billing import router as billing_router
from app.api.admin_agent_turns import router as admin_agent_turns_router
from app.api.admin_billing import router as admin_billing_router
from app.api.admin_wallet import router as admin_wallet_router
from app.services.connection_events import install_connection_event_listeners
from app.services.ledger_events import ledger_relay_loop
from app.services.connection_manager import start_connection_manager, stop_connection_manager
from app.services.live_runner_monitor import start_live_runner_monitor, stop_live_runner_monitor
from app.services.backtest_runner_monitor import start_backtest_runner_monitor, stop_backtest_runner_monitor
from app.services.chat_realtime import start_chat_realtime, stop_chat_realtime
from app.services.billing.billing_service import ensure_billing_schema, ensure_billing_seed
from app.services.billing.billing_sweeper import start_billing_sweeper, stop_billing_sweeper
from app.utils.auth_utils import get_current_active_user
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.gzip import GZipMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles

# ---------------------------------------------------------------------------
# Telemetry + Logging (replaces manual logging.basicConfig)
# ---------------------------------------------------------------------------
init_telemetry("backend", log_level=settings.LOG_LEVEL)


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_db_and_tables()

    with get_session_context() as session:
        ensure_bootstrap_admin(session)

    # Subscription plans: the user_effective_limits view (create_all knows
    # nothing about views) + default plan for every account.
    ensure_billing_schema()
    with get_session_context() as session:
        ensure_billing_seed(session)

    # Official strategy templates: system_templates/*.json → DB (upsert by
    # key). A broken file is logged and skipped, never blocks the startup.
    with get_session_context() as session:
        sync_system_templates(session)

    # Must precede the connection manager: its startup reconcile (probe, then
    # reset of what the probe could not verify) is the first status write we
    # want relayed to connected clients.
    install_connection_event_listeners()

    # Start connection manager (broker connect/disconnect lifecycle)
    await start_connection_manager()
    logging.getLogger(__name__).info("Started connection manager")

    await start_live_runner_monitor()
    logging.getLogger(__name__).info("Started live runner monitor")

    await start_backtest_runner_monitor()
    logging.getLogger(__name__).info("Started backtest runner monitor")

    start_chat_realtime()
    logging.getLogger(__name__).info("Started chat realtime listener")

    await start_billing_sweeper()
    logging.getLogger(__name__).info("Started billing sweeper")

    # Outbound webhooks (migr. 067): the NOTIFY listener turns table writes
    # into deliveries, the dispatcher POSTs them with retries.
    start_webhook_sources()
    webhook_stop = asyncio.Event()
    webhook_task = asyncio.create_task(dispatcher_loop(webhook_stop), name="webhook-dispatcher")
    logging.getLogger(__name__).info("Started webhook sources listener and dispatcher")
    # Agent action requests (migr. 068): pending approvals expire after their TTL.
    action_task = asyncio.create_task(action_sweeper_loop(webhook_stop), name="action-request-sweeper")
    # Ledger push: events:projection (post-commit, order-aggregator) →
    # ledger_changed on the per-user SSE, so the live workspace refetches
    # orders/fills/trades/positions right away instead of polling.
    ledger_task = asyncio.create_task(ledger_relay_loop(webhook_stop), name="ledger-events-relay")
    logging.getLogger(__name__).info("Started ledger events relay")

    yield

    # Cleanup
    webhook_stop.set()
    with contextlib.suppress(Exception):
        await asyncio.wait_for(webhook_task, timeout=15)
    with contextlib.suppress(Exception):
        await asyncio.wait_for(action_task, timeout=5)
    with contextlib.suppress(Exception):
        await asyncio.wait_for(ledger_task, timeout=5)
    stop_webhook_sources()
    await stop_billing_sweeper()
    stop_chat_realtime()
    await stop_backtest_runner_monitor()
    await stop_live_runner_monitor()
    await stop_connection_manager()


logging.getLogger(__name__).info("Backend observability initialized")

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    root_path=settings.API_ROOT_PATH,
    docs_url=None,
    redoc_url=None,
    openapi_url="/openapi.json",
    lifespan=lifespan
)
instrument_app(app)

_swagger_ui_dir = Path(os.environ.get("SWAGGER_UI_DIR", "/opt/swagger-ui"))
_has_local_swagger_ui = _swagger_ui_dir.exists() and _swagger_ui_dir.is_dir()
if _has_local_swagger_ui:
    app.mount(
        "/static/swagger-ui",
        StaticFiles(directory=str(_swagger_ui_dir)),
        name="swagger-ui",
    )


@app.get("/docs", include_in_schema=False)
async def swagger_ui_html(request: Request):
    root_path = request.scope.get("root_path", "")
    openapi_url = f"{root_path}{app.openapi_url}"
    if _has_local_swagger_ui:
        return get_swagger_ui_html(
            openapi_url=openapi_url,
            title=f"{app.title} - Swagger UI",
            swagger_js_url=f"{root_path}/static/swagger-ui/swagger-ui-bundle.js",
            swagger_css_url=f"{root_path}/static/swagger-ui/swagger-ui.css",
            swagger_favicon_url=f"{root_path}/static/swagger-ui/favicon-32x32.png",
        )

    # Fallback to FastAPI defaults (Swagger UI v5 CDN). Useful for local dev.
    return get_swagger_ui_html(
        openapi_url=openapi_url,
        title=f"{app.title} - Swagger UI",
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.BACKEND_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# The live workspace ledger (orders with fills, 500 fills, 500 trades) is
# ~1 MB of JSON per refresh: gzip it. Starlette skips text/event-stream, so
# the SSE relays are unaffected.
app.add_middleware(GZipMiddleware, minimum_size=2048)


# ── Track-ID middleware (end-to-end tracing) ──
class TrackIDMiddleware(BaseHTTPMiddleware):
    """Propagate X-Track-Id header for end-to-end request tracing."""

    async def dispatch(self, request, call_next):
        track_id = request.headers.get("X-Track-Id") or str(uuid.uuid4())
        request.state.track_id = track_id
        response = await call_next(request)
        response.headers["X-Track-Id"] = track_id
        return response


app.add_middleware(TrackIDMiddleware)


# ── Actor scope (attribution, core/actor.py) ──
class ActorScopeMiddleware:
    """Start every request with no actor; the auth dependencies set it.

    Pure ASGI (no BaseHTTPMiddleware task hop) so the contextvar token is
    reset on the very context the request ran in.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        token = set_current_actor(None)
        try:
            await self.app(scope, receive, send)
        finally:
            reset_current_actor(token)


app.add_middleware(ActorScopeMiddleware)

app.include_router(auth_router)
app.include_router(onboarding_router)
app.include_router(users_router)
app.include_router(admin_users_router)
app.include_router(admin_billing_router)
app.include_router(admin_wallet_router)
app.include_router(admin_agent_turns_router)
app.include_router(billing_router)
app.include_router(system_router)
app.include_router(agents_router, dependencies=[Depends(get_current_active_user)])
app.include_router(chats_router, dependencies=[Depends(get_current_active_user)])
# No router-level gate: the endpoint authenticates user OR runner token itself.
app.include_router(chats_runner_router)
# No router-level gate: GET/PATCH /strategies/{id} accept the agent's
# consultative token too (one agent designs AND trades — redesign 29/08), and
# a router-level get_current_active_user would reject it. Every other endpoint
# declares get_current_active_user explicitly.
app.include_router(strategies_router)
app.include_router(strategy_templates_router)
# No router-level auth: like /accounts, each endpoint accepts the agent's
# consultative token besides user JWT/PAT (a router-level
# get_current_active_user would reject it).
app.include_router(backtests_router)
app.include_router(scans_router)
app.include_router(watchlist_router)
app.include_router(option_strategies_router)
app.include_router(marketdata_router, dependencies=[Depends(get_current_active_user)])
app.include_router(live_router)
app.include_router(runners_router)
app.include_router(accounts_router)
app.include_router(agent_lessons_router)
app.include_router(connections_router, dependencies=[Depends(get_current_active_user)])
app.include_router(brokers_router, dependencies=[Depends(get_current_active_user)])
app.include_router(pats_router)
app.include_router(webhooks_router)
app.include_router(user_events_router)
app.include_router(skills_router)
app.include_router(agents_ext_router)
app.include_router(action_router)
app.include_router(runs_router)
app.include_router(a2a_router)
# Studio Lab launch: interactive-session-only mint of the JupyterHub URL.
app.include_router(lab_router)
app.include_router(secrets_router)
app.include_router(studio_access_router)
# Interactive IB Gateway launch + forwardAuth gate (cookie-scoped, no JWT).
app.include_router(tws_launch_router)
