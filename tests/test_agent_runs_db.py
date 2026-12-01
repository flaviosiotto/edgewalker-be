"""Runs (migr. 069, bridge F4) against an embedded Postgres: creation and
chat resolution, budget, execution as a chat turn (dispatch monkeypatched),
Paperclip heartbeat (issue read + comment/status report), A2A task mapping.
Run: ``venv/bin/python -m pytest tests/test_agent_runs_db.py``.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal

import pytest
from fastapi import HTTPException
from sqlmodel import Session, select

import app.models.agent_turn  # noqa: E402,F401
import app.models.connection  # noqa: E402,F401
import app.models.live_trading  # noqa: E402,F401
import app.models.strategy  # noqa: E402,F401
import app.models.strategy_template  # noqa: E402,F401
import app.models.agent_model  # noqa: E402,F401
pytest.importorskip("pgserver")


@pytest.fixture
def session(app_engine):
    with Session(app_engine, expire_on_commit=False) as s:
        yield s


@pytest.fixture(autouse=True)
def _secret_key(monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "SECRETS_ENCRYPTION_KEY", None)
    monkeypatch.setattr(settings, "SECRET_KEY", "unit-test-secret-key-for-runs")


@pytest.fixture
def tenant(session):
    from app.models.connection import Account, Connection
    from app.models.user import User

    now = datetime.now(timezone.utc)
    stale = session.exec(select(User).where(User.email == "run@example.com")).first()
    if stale is not None:
        session.delete(stale)
        session.commit()
    user = User(email="run@example.com", username="user_run", hashed_password="x")
    session.add(user)
    session.flush()
    conn = Connection(user_id=user.id, name="conn-run", broker_type="binance", status="connected", created_at=now, updated_at=now)
    session.add(conn)
    session.flush()
    acc = Account(connection_id=conn.id, account_id="acc-run", currency="USDT", created_at=now, updated_at=now)
    session.add(acc)
    session.commit()
    yield user, conn, acc
    session.delete(user)
    session.commit()


def _agent(session, user, name="Runner", **kw):
    from app.schemas.agent import AgentCreate
    from app.services.agent_service import create_agent

    return create_agent(session, AgentCreate(agent_name=name, **kw), user.id)


def _fake_dispatch(monkeypatch, *, answer="Fatto: le live vanno bene.", credits=0.7, raise_exc=None):
    """Stand-in for chat_service.send_chat_message: writes the agent's answer
    row the way agent-svc does (turn_usage with the request id)."""
    from app.schemas.chat import ChatSendMessageResponse
    from app.services import chat_service

    calls = []

    def fake(session, *, chat_id, user_id, text, metadata=None, sender_kind="user", sender_label=None, turn_timeout_seconds=None):
        calls.append({"chat_id": chat_id, "text": text, "metadata": metadata, "sender_kind": sender_kind, "sender_label": sender_label, "turn_timeout_seconds": turn_timeout_seconds})
        if raise_exc:
            raise raise_exc
        request_id = f"req-{len(calls)}"
        chat_service.persist_asker_message(session, session_id=str(chat_id), text=text, sender_kind=sender_kind, sender_label=sender_label, metadata={"request_id": request_id})
        from app.models.n8n_chat_history import N8nChatHistory

        session.add(N8nChatHistory(session_id=str(chat_id), message={
            "type": "ai", "content": answer, "tool_calls": [], "additional_kwargs": {},
            "response_metadata": {"edgewalker": {"turn_usage": {"correlation_id": request_id, "credits": credits, "input_tokens": 120, "output_tokens": 40, "tokens_cached": 10, "wallet_cents": 3}}},
            "metadata": {"agent_name": "Runner"},
        }))
        session.commit()
        return ChatSendMessageResponse(status="ok", chat_id=chat_id, session_id=str(chat_id), request_id=request_id)

    monkeypatch.setattr(chat_service, "send_chat_message", fake)
    return calls


def test_create_run_resolves_chat_and_enforces_rules(session, tenant):
    from app.models.agent import Chat
    from app.models.agent_model import AgentRun
    from app.schemas.agent_run import RunCreate
    from app.schemas.strategy import StrategyCreate
    from app.services import agent_run_service as runs
    from app.services.strategy_service import create_strategy

    user, conn, acc = tenant
    agent, default_chat = _agent(session, user)
    run = runs.create_run(session, user_id=user.id, agent_id=agent.id_agent, payload=RunCreate(task="Briefing", context={"from": "test"}))
    assert run.status == "queued" and run.chat_id == default_chat.id and run.scope == "agent"

    with pytest.raises(HTTPException) as exc:
        runs.create_run(session, user_id=user.id, agent_id=agent.id_agent, payload=RunCreate(task="x", scope="strategy"))
    assert exc.value.status_code == 400
    definition = {"strategy": {
        "name": "r", "symbol": "BTCUSDT", "asset": "crypto", "timeframe": "5m", "timezone": "UTC", "params": {},
        "indicators": [], "charts": [{"id": "main", "symbol": "BTCUSDT", "asset": "crypto", "timeframe": "5m", "indicators": []}], "rules": [],
    }}
    strategy = create_strategy(session, StrategyCreate(name="R", definition=definition, account_id=acc.id), user.id)
    run2 = runs.create_run(session, user_id=user.id, agent_id=agent.id_agent, payload=RunCreate(task="Aggiungi un filtro", scope="strategy", strategy_id=strategy.id))
    chat = session.get(Chat, run2.chat_id)
    assert chat.strategy_id == strategy.id and chat.id_agent == agent.id_agent
    run3 = runs.create_run(session, user_id=user.id, agent_id=agent.id_agent, payload=RunCreate(task="Ancora", scope="strategy", strategy_id=strategy.id))
    assert run3.chat_id == run2.chat_id  # reused

    ext, _ = _agent(session, user, "Ext", kind="external")
    with pytest.raises(HTTPException) as exc:
        runs.create_run(session, user_id=user.id, agent_id=ext.id_agent, payload=RunCreate(task="x"))
    assert exc.value.status_code == 422

    # budget: 1 credit/month, 1.5 already spent → 402
    agent.budget_credits_month = 1
    session.add(agent)
    run.cost_credits = Decimal("1.5")
    session.add(run)
    session.commit()
    assert runs.credits_spent_this_month(session, agent.id_agent) == 1.5
    with pytest.raises(HTTPException) as exc:
        runs.create_run(session, user_id=user.id, agent_id=agent.id_agent, payload=RunCreate(task="x"))
    assert exc.value.status_code == 402
    assert [r.id for r in runs.list_runs(session, user_id=user.id, agent_id=agent.id_agent)] == [run3.id, run2.id, run.id]
    assert isinstance(session.get(AgentRun, run.id), AgentRun)


def test_execute_run_copies_answer_usage_and_emits_event(session, tenant, monkeypatch):
    from app.models.webhook import WebhookDelivery
    from app.schemas.agent_run import RunCreate
    from app.services import agent_run_service as runs
    from app.services import webhook_service as ws

    user, _, _ = tenant
    agent, _ = _agent(session, user)
    sub, _ = ws.create_subscription(session, user_id=user.id, name="hook", url="https://example.com/h", events=["agent.run.completed"])
    calls = _fake_dispatch(monkeypatch)
    run = runs.create_run(session, user_id=user.id, agent_id=agent.id_agent, payload=RunCreate(task="Come stanno le live?", context={"issue": "PC-12"}, external_run_id="ext-1"))
    done = runs.execute_run(session, run.id)
    assert done.status == "succeeded" and done.result == "Fatto: le live vanno bene."
    # the run's own deadline, not the chat's 120 s
    from app.core.config import settings

    assert calls[0]["turn_timeout_seconds"] == float(settings.AGENT_RUN_TURN_TIMEOUT_SECONDS)
    assert float(done.cost_credits) == 0.7 and done.usage["input_tokens"] == 120 and done.request_id == "req-1"
    assert calls[0]["sender_kind"] == "external_agent" and calls[0]["sender_label"] == "API · run #%d" % run.id
    assert calls[0]["text"].startswith("Come stanno le live?") and "- issue: PC-12" in calls[0]["text"]
    assert calls[0]["metadata"]["run_id"] == run.id
    deliveries = session.exec(select(WebhookDelivery).where(WebhookDelivery.subscription_id == sub.id)).all()
    assert len(deliveries) == 1 and deliveries[0].payload["data"]["status"] == "succeeded" and deliveries[0].payload["data"]["external_run_id"] == "ext-1"

    # dispatch failure → failed, with the detail
    _fake_dispatch(monkeypatch, raise_exc=HTTPException(status_code=402, detail="AI credits exhausted"))
    run2 = runs.create_run(session, user_id=user.id, agent_id=agent.id_agent, payload=RunCreate(task="x"))
    failed = runs.execute_run(session, run2.id)
    assert failed.status == "failed" and failed.error == "AI credits exhausted"
    assert runs.execute_run(session, run2.id).status == "failed"  # idempotent: not queued any more


def test_paperclip_heartbeat_reads_issue_and_reports_on_it(session, tenant, monkeypatch):
    import httpx

    from app.schemas.agent_run import PaperclipHeartbeat
    from app.services import agent_run_service as runs

    user, _, _ = tenant
    agent, _ = _agent(session, user)
    _fake_dispatch(monkeypatch, answer="Task PC-12 completato.")
    calls = []

    class FakeClient:
        def __init__(self, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, params=None, headers=None):
            calls.append(("GET", url, params, headers))
            if url.endswith("/comments"):
                return httpx.Response(200, json=[
                    {"id": "c2", "body": "Puoi usare il conto demo?", "authorUserId": "u1"},
                    {"id": "c1", "body": "Parto dal backtest.", "authorAgentId": "ag_1"},
                ])
            return httpx.Response(200, json={"id": "task_9", "identifier": "PC-12", "title": "Backtest strategia 3", "description": "Ultimo mese, conto demo.", "status": "todo", "priority": "high"})

        def post(self, url, json=None, headers=None):
            calls.append(("POST", url, json, headers))
            return httpx.Response(200, json={"ok": True})

        def patch(self, url, json=None, headers=None):
            calls.append(("PATCH", url, json, headers))
            return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(runs.httpx, "Client", FakeClient)
    # real adapter body: payloadTemplate keys at the root, run context nested
    beat = PaperclipHeartbeat.model_validate({
        "agentId": "ag_1", "runId": "run_abc",
        "context": {"taskId": "task_9", "wakeReason": "issue_commented", "commentId": "c2", "companyId": "co_1", "paperclipWorkspace": {"cwd": "/w"}},
        "connectionInstructions": None,
        "paperclipApiUrl": "https://paperclip.example/", "paperclipApiKey": "pk_secret", "paperclipDoneStatus": "in_review", "priority": "high",
    })
    assert beat.taskId == "task_9" and beat.wakeReason == "issue_commented" and beat.commentId == "c2" and beat.companyId == "co_1"
    run = runs.run_from_paperclip(session, user_id=user.id, agent_id=agent.id_agent, beat=beat)
    assert run.source == "paperclip" and run.external_run_id == "run_abc"
    assert run.callback_url == "https://paperclip.example/api/issues/task_9"
    assert run.callback_auth and run.callback_auth != "pk_secret" and runs._decrypt(run.callback_auth) == "pk_secret"
    # the issue was read with the agent key and the run id
    reads = [c for c in calls if c[0] == "GET"]
    assert [c[1] for c in reads] == ["https://paperclip.example/api/issues/task_9", "https://paperclip.example/api/issues/task_9/comments"]
    assert reads[0][3]["Authorization"] == "Bearer pk_secret" and reads[0][3]["X-Paperclip-Run-Id"] == "run_abc"
    assert run.task.startswith("Richiesta da Paperclip (issue_commented: task PC-12).")
    assert "Task: Backtest strategia 3" in run.task and "Ultimo mese, conto demo." in run.task
    assert run.task.index("Parto dal backtest.") < run.task.index("Puoi usare il conto demo?") and "← nuovo" in run.task
    assert "nuovo commento" in run.task
    pc = run.context["paperclip"]
    assert pc["taskId"] == "task_9" and pc["doneStatus"] == "in_review" and pc["issue"]["identifier"] == "PC-12"
    assert "paperclipWorkspace" not in pc and run.context["priority"] == "high" and "connectionInstructions" not in run.context

    done = runs.execute_run(session, run.id)
    assert done.status == "succeeded" and done.callback_status == "delivered", done.callback_error
    writes = [c for c in calls if c[0] in ("POST", "PATCH")]
    assert writes[0][:2] == ("POST", "https://paperclip.example/api/issues/task_9/checkout")
    assert writes[0][2] == {"agentId": "ag_1", "expectedStatuses": runs.PAPERCLIP_CHECKOUT_STATUSES}
    method, url, body, headers = writes[1]
    assert (method, url) == ("PATCH", "https://paperclip.example/api/issues/task_9")
    assert body["status"] == "in_review" and body["comment"].startswith("Task PC-12 completato.") and "run #" in body["comment"] and "0.7 crediti" in body["comment"]
    assert headers["Authorization"] == "Bearer pk_secret" and headers["X-Paperclip-Run-Id"] == "run_abc"

    # timer heartbeat (no issue): default briefing text, nothing to report back
    calls.clear()
    beat2 = PaperclipHeartbeat.model_validate({"runId": "run_2", "agentId": "ag_1", "context": {"wakeReason": "scheduled"}, "paperclipApiUrl": "https://paperclip.example", "paperclipApiKey": "pk_secret"})
    run2 = runs.run_from_paperclip(session, user_id=user.id, agent_id=agent.id_agent, beat=beat2)
    assert run2.callback_url is None and "briefing" in run2.task and calls == []
    done2 = runs.execute_run(session, run2.id)
    assert done2.callback_status is None and calls == []

    # assignment + explicit instructions; a failed run moves the issue to blocked
    _fake_dispatch(monkeypatch, raise_exc=RuntimeError("boom"))
    beat3 = PaperclipHeartbeat.model_validate({"runId": "run_3", "agentId": "ag_1", "context": {"taskId": "task_10", "wakeReason": "issue_assigned"}, "paperclipApiUrl": "https://paperclip.example", "paperclipApiKey": "pk_secret", "task": "Fai un backtest della strategia 3."})
    run3 = runs.run_from_paperclip(session, user_id=user.id, agent_id=agent.id_agent, beat=beat3)
    assert run3.task.endswith("Fai un backtest della strategia 3.") and run3.context["paperclip"]["doneStatus"] == "done"
    calls.clear()
    done3 = runs.execute_run(session, run3.id)
    assert done3.status == "failed" and done3.callback_status == "delivered"
    patch = [c for c in calls if c[0] == "PATCH"][0]
    assert patch[2]["status"] == "blocked" and "boom" in patch[2]["comment"]

    # generic callback body for API runs is untouched
    from app.schemas.agent_run import RunCreate

    run4 = runs.create_run(session, user_id=user.id, agent_id=agent.id_agent, payload=RunCreate(task="x", callback_url="https://me.example/cb", callback_auth="Bearer tok"))
    done4 = runs.execute_run(session, run4.id)
    post = [c for c in calls if c[0] == "POST" and c[1] == "https://me.example/cb"][0]
    assert done4.status == "failed" and post[3]["Authorization"] == "Bearer tok"
    assert post[2]["status"] == "failed" and post[2]["error"] == "boom" and post[2]["run_id"] == run4.id


def test_a2a_task_and_agent_card(session, tenant, monkeypatch):
    from app.schemas.agent_run import RunCreate
    from app.services import agent_run_service as runs

    user, _, _ = tenant
    agent, _ = _agent(session, user, "Card Agent")
    card = runs.agent_card(agent, base_url="https://api.edgewalker.tech")
    assert card["url"] == f"https://api.edgewalker.tech/a2a/agents/{agent.id_agent}" and card["name"] == "Card Agent"
    assert {s["id"] for s in card["skills"]} == {"briefing", "design", "review"} and card["metadata"]["edgewalker"]["slug"] == "card-agent"
    assert runs.a2a_message_text({"parts": [{"kind": "text", "text": "Ciao"}, {"kind": "file"}, {"text": " mondo"}]}) == "Ciao\n mondo"

    _fake_dispatch(monkeypatch, answer="Risposta A2A")
    run = runs.create_run(session, user_id=user.id, agent_id=agent.id_agent, payload=RunCreate(task="Ciao", source="a2a", external_run_id="msg-1"))
    task = runs.a2a_task(run)
    assert task["status"]["state"] == "submitted" and task["id"] == str(run.id) and "artifacts" not in task
    done = runs.execute_run(session, run.id)
    task = runs.a2a_task(done)
    assert task["status"]["state"] == "completed" and task["artifacts"][0]["parts"][0]["text"] == "Risposta A2A"
    assert json.dumps(task)  # JSON-safe


def test_paperclip_run_skills_are_ephemeral_and_visible_to_the_turn(session, tenant):
    """Skills shipped by the Paperclip adapter live in the run context and are
    served to that run's turn by GET /skills?run_id= next to the user's own
    skills; nothing lands in agent_skill."""
    import pydantic

    from app.schemas.agent_model import SkillCreate
    from app.schemas.agent_run import PaperclipHeartbeat
    from app.services import agent_run_service as runs
    from app.services import agent_skill_service as skills

    user, _, _ = tenant
    agent, _ = _agent(session, user)
    skills.create_skill(session, user.id, SkillCreate(name="cot-report", description="COT", body="# COT\nRead it."))
    skills.create_skill(session, user.id, SkillCreate(name="risk", description="mine", body="# Risk (user)"))

    beat = PaperclipHeartbeat.model_validate({
        "runId": "run_sk_1", "agentId": "ag_pc", "context": {"wakeReason": "manual"},
        "skills": [
            {"name": "trading-room-brief", "description": "Daily brief", "body": "# Brief\nThree bullets.", "version": "v7"},
            {"name": "risk", "body": "# Risk (paperclip)"},
        ],
    })
    run = runs.run_from_paperclip(session, user_id=user.id, agent_id=agent.id_agent, beat=beat)
    assert [s["name"] for s in run.context["skills"]] == ["trading-room-brief", "risk"]
    assert run.context["skills"][0]["version"] == "v7"

    SYSTEM = ["backtest-review", "live-risk-review", "morning-briefing", "strategy-design", "studio-data", "symbol-scan", "video-strategy"]
    rows = skills.list_skills_for_turn(session, user.id, run_id=run.id)
    assert [(r["name"] if isinstance(r, dict) else r.name) for r in rows] == ["trading-room-brief", "risk", *SYSTEM, "cot-report"]
    assert rows[0]["origin"] == "paperclip" and rows[0]["id"] == 0 and rows[0]["read_only"] is True
    # the run's skill shadows the user's skill with the same name, for this run only
    assert skills.get_skill_for_turn(session, user.id, "risk", run_id=run.id)["body"] == "# Risk (paperclip)"
    assert skills.get_skill_for_turn(session, user.id, "risk").body == "# Risk (user)"
    # the agent allowlist still applies to the user's skills, never to the run's
    names = [(r["name"] if isinstance(r, dict) else r.name) for r in skills.list_skills_for_turn(session, user.id, names=["cot-report"], run_id=run.id)]
    assert names == ["trading-room-brief", "risk", "cot-report"]
    # nothing persisted
    assert {r.name for r in skills.list_skills(session, user.id)} == {"cot-report", "risk"}
    # unknown run → system + the user's skills
    assert [(r["name"] if isinstance(r, dict) else r.name) for r in skills.list_skills_for_turn(session, user.id, run_id=999999)] == [*SYSTEM, "cot-report", "risk"]

    with pytest.raises(pydantic.ValidationError):
        PaperclipHeartbeat.model_validate({"runId": "r", "skills": [{"name": "has space", "body": "x"}]})
    with pytest.raises(pydantic.ValidationError):
        PaperclipHeartbeat.model_validate({"runId": "r", "skills": [{"name": f"s{i}", "body": "x"} for i in range(21)]})



def test_paperclip_context_is_filtered_and_rendered_as_lines(session, tenant):
    """Paperclip sends its whole runtime context (scratch dirs, workspace
    realization, environment…): only the who/why survives, and the agent
    never gets a raw dump of nested objects."""
    from app.schemas.agent_run import PaperclipHeartbeat
    from app.services import agent_run_service as runs

    user, _, _ = tenant
    agent, _ = _agent(session, user)
    beat = PaperclipHeartbeat.model_validate({
        "runId": "run_ctx_1", "agentId": "ag_pc", "companyId": "co_1",
        "context": {
            "wakeSource": "on_demand", "triggeredBy": "board", "responsibleUserId": "u1", "wakeTriggerDetail": "manual",
            "paperclipScratch": {"dir": "/tmp/x", "cleanupPolicy": "terminal_run"},
            "paperclipEnvironment": {"id": "env1", "driver": "local", "workspaceRealization": {"mode": "copy"}},
            "paperclipWorkspaces": [], "issueIds": [],
        },
        "skills": [{"name": "brief", "body": "# B"}],
    })
    run = runs.run_from_paperclip(session, user_id=user.id, agent_id=agent.id_agent, beat=beat)
    pc = run.context["paperclip"]
    assert "paperclipScratch" not in pc and "paperclipEnvironment" not in pc and "paperclipWorkspaces" not in pc
    assert pc["wakeSource"] == "on_demand" and pc["triggeredBy"] == "board"
    text = runs._task_message(run)
    assert "{" not in text and "paperclipScratch" not in text and "# B" not in text and "skills" not in text
    assert "- paperclip: " in text and "runId=run_ctx_1" in text and "wakeSource=on_demand" in text
    assert "doneStatus=done" in text
