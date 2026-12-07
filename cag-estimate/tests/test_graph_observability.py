"""Logfire wiring: safe without a token, never leaks it."""

import warnings
from typing import Any

import logfire
import pytest
from fastapi import FastAPI

from cag_estimate.graph import observability
from cag_estimate.graph.observability import configure_observability

TOKEN = "pylf_v1_us_supersecrettoken"


@pytest.fixture(autouse=True)
def fresh_client_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(observability, "_clients_instrumented", False)


def record_logfire_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    for name in ("configure", "instrument_fastapi", "instrument_asyncpg", "instrument_httpx"):
        monkeypatch.setattr(logfire, name, lambda *a, _name=name, **k: calls.append(_name))
    return calls


def test_repeated_calls_instrument_the_app_and_clients_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = record_logfire_calls(monkeypatch)
    app = FastAPI()

    configure_observability(app, None)
    configure_observability(app, None)

    assert calls.count("instrument_fastapi") == 1
    assert calls.count("instrument_asyncpg") == 1
    assert calls.count("instrument_httpx") == 1


def test_without_an_app_the_fastapi_instrumentation_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = record_logfire_calls(monkeypatch)

    configure_observability(None, None)

    assert "instrument_fastapi" not in calls
    assert "instrument_httpx" in calls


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
