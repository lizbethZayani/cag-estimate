"""Logfire wiring: safe without a token, never leaks it."""

import warnings
from typing import Any

import logfire
import pytest
from fastapi import FastAPI

from cag_estimate.graph.observability import configure_observability

TOKEN = "pylf_v1_us_supersecrettoken"


def test_configures_without_a_token_and_without_warnings() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        configure_observability(FastAPI(), None)
        configure_observability(FastAPI(), None)


def test_token_only_reaches_configure_and_is_never_logged(
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The real call would try to validate the token over the network, so it is recorded."""
    calls: list[tuple[str, dict[str, Any]]] = []
    for name in ("configure", "instrument_fastapi", "instrument_asyncpg", "instrument_httpx"):
        monkeypatch.setattr(
            logfire, name, lambda *args, _name=name, **kwargs: calls.append((_name, kwargs))
        )

    configure_observability(FastAPI(), TOKEN)

    assert [name for name, _ in calls] == [
        "configure",
        "instrument_fastapi",
        "instrument_asyncpg",
        "instrument_httpx",
    ]
    assert calls[0][1] == {
        "service_name": "cag-estimate",
        "token": TOKEN,
        "send_to_logfire": "if-token-present",
    }
    out, err = capfd.readouterr()
    assert TOKEN not in out + err + caplog.text
