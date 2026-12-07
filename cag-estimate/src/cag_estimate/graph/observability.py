"""Tracing of the graph nodes (one Logfire span per node) and the Logfire wiring."""

from contextlib import AbstractContextManager

import logfire
from fastapi import FastAPI


def node_span(name: str) -> AbstractContextManager[logfire.LogfireSpan]:
    """A span titled ``node: <name>`` (the node name is also a span attribute)."""
    return logfire.span("node: {name}", name=name)


_clients_instrumented = False
_APP_FLAG = "logfire_instrumented"


def _instrument_clients() -> None:
    """Instrument asyncpg and httpx once per process."""
    global _clients_instrumented
    if _clients_instrumented:
        return
    logfire.instrument_asyncpg()
    logfire.instrument_httpx()
    _clients_instrumented = True


def _instrument_app(app: FastAPI) -> None:
    """Instrument one app once (the lifespan runs on every ``with TestClient(app)``)."""
    if getattr(app.state, _APP_FLAG, False):
        return
    logfire.instrument_fastapi(app)
    setattr(app.state, _APP_FLAG, True)


def configure_observability(app: FastAPI | None, token: str | None) -> None:
    """Send traces to Logfire only when a token is present; instrument the app and clients.

    Safe to call repeatedly; ``app=None`` (scripts) skips the FastAPI instrumentation.
    """
    logfire.configure(service_name="cag-estimate", token=token, send_to_logfire="if-token-present")
    if app is not None:
        _instrument_app(app)
    _instrument_clients()
