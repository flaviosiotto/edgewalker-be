"""History of the net measures of an account's option positions.

The options aggregator follows the option legs an account holds and samples
their net measures (value, P&L, greeks, implied volatility); memory-svc keeps
the samples in the datalake. The backend adds nothing to the numbers: it
checks that the account is the caller's, translates it to what the datalake
is keyed by (connection, broker account code, underlying) and passes the
answer on.
"""
from __future__ import annotations

import logging
import os
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_SERVICE_NAME = "backend"
_TIMEOUT_S = 10.0


class OptionHistoryUnavailable(Exception):
    """memory-svc did not answer, or refused the request."""


def fetch_option_history(
    *,
    connection_id: int,
    broker_account: str,
    underlying: str,
    set_id: str = "held",
    from_ts: str | None = None,
    to_ts: str | None = None,
    max_points: int | None = None,
) -> dict[str, Any]:
    """The samples of one set of legs, oldest first (memory-svc's answer)."""
    from edgewalker_platform.auth.service_token import mint_service_token

    base_url = os.getenv("MEMORY_SVC_URL", "http://memory-svc:8080").rstrip("/")
    params: dict[str, Any] = {
        "connection_id": str(connection_id), "account": broker_account,
        "underlying": underlying, "set": set_id,
    }
    for name, value in (("from_ts", from_ts), ("to_ts", to_ts), ("max_points", max_points)):
        if value not in (None, ""):
            params[name] = value
    try:
        token = mint_service_token(issuer=_SERVICE_NAME, audience="memory-svc", scopes=["memory:query"])
        response = httpx.get(
            f"{base_url}/internal/options/history",
            params=params,
            headers={"Authorization": f"Bearer {token}"},
            timeout=_TIMEOUT_S,
        )
    except Exception as exc:  # noqa: BLE001 — unreachable, or no secret to sign with
        logger.warning("option history: memory-svc not reachable: %s", exc)
        raise OptionHistoryUnavailable(str(exc)) from exc
    if response.status_code == 422:
        raise ValueError(_detail(response))
    if response.status_code != 200:
        logger.warning("option history: memory-svc answered %s", response.status_code)
        raise OptionHistoryUnavailable(f"memory-svc answered {response.status_code}")
    return response.json()


def _detail(response: httpx.Response) -> str:
    try:
        return str(response.json().get("detail") or "invalid request")
    except ValueError:
        return "invalid request"
