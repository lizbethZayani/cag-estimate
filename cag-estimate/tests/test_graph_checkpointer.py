"""Checkpointer helpers: URL conversion and the fail-soft factory (no real Postgres)."""

from typing import Any

import pytest
from structlog.testing import capture_logs

from cag_estimate.graph.checkpointer import (
    PostgresCheckpointer,
    create_checkpointer,
    to_psycopg_conninfo,
)

SECRET_URL = "postgresql+asyncpg://user:s3cret@db.example:5433/estimator?sslmode=disable"


def test_converts_the_asyncpg_url() -> None:
    assert (
        to_psycopg_conninfo(SECRET_URL)
        == "postgresql://user:s3cret@db.example:5433/estimator?sslmode=disable"
    )


def test_plain_url_is_unchanged() -> None:
    url = "postgresql://u:p@localhost/db"
    assert to_psycopg_conninfo(url) == url


def test_bad_scheme_is_rejected_without_leaking_the_url() -> None:
    with pytest.raises(ValueError) as error:
        to_psycopg_conninfo("mysql://user:s3cret@host/db")

    assert "s3cret" not in str(error.value)
    assert "host" not in str(error.value)


async def test_no_database_url_means_no_checkpointer() -> None:
    assert await create_checkpointer(None) is None
    assert await create_checkpointer("") is None


class FakePool:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.opened = False
        self.closed = False

    async def open(self) -> None:
        if self.fail:
            raise OSError("connect to s3cret@db failed")
        self.opened = True

    async def close(self) -> None:
        self.closed = True


class FakeSaver:
    def __init__(self, pool: Any) -> None:
        self.pool = pool
        self.setups = 0

    async def setup(self) -> None:
        self.setups += 1


async def test_start_opens_the_pool_and_sets_up_once() -> None:
    pool = FakePool()
    checkpointer = PostgresCheckpointer(
        SECRET_URL, pool_factory=lambda conninfo: pool, saver_factory=FakeSaver
    )

    await checkpointer.start()
    await checkpointer.start()
    await checkpointer.close()

    assert pool.opened and pool.closed
    assert checkpointer.saver.setups == 1


async def test_failing_start_returns_none_and_logs_without_credentials() -> None:
    with capture_logs() as logs:
        result = await create_checkpointer(
            SECRET_URL,
            pool_factory=lambda conninfo: FakePool(fail=True),
            saver_factory=FakeSaver,
        )

    assert result is None
    event = next(log for log in logs if log["event"] == "checkpointer_unavailable")
    assert event["error_type"] == "OSError"
    assert "s3cret" not in str(logs)
