"""Tracing of the graph nodes (one Logfire span per node) and the Logfire wiring."""

from contextlib import AbstractContextManager

import logfire
from fastapi import FastAPI


def node_span(name: str) -> AbstractContextManager[logfire.LogfireSpan]:
    """A span titled ``node: <name>`` (the node name is also a span attribute)."""
    return logfire.span("node: {name}", name=name)


def configure_observability(app: FastAPI, token: str | None) -> None:
    """Send traces to Logfire only when a token is present; instrument the app and clients."""
    logfire.configure(service_name="cag-estimate", token=token, send_to_logfire="if-token-present")
    logfire.instrument_fastapi(app)
    logfire.instrument_asyncpg()
    logfire.instrument_httpx()
