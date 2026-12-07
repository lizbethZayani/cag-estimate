"""Postgres-backed LangGraph checkpointer with a fail-soft factory.

Only ``checkpointer_ready`` / ``checkpointer_closed`` / ``checkpointer_unavailable`` events are
logged, and the latter carries the error type only, so credentials never reach the logs.
"""

from collections.abc import Callable
from typing import Any

import structlog
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

log = structlog.get_logger()

ASYNCPG_SCHEME = "postgresql+asyncpg://"
PLAIN_SCHEME = "postgresql://"
CONNECTION_KWARGS = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}


def to_psycopg_conninfo(database_url: str) -> str:
    """Turn the SQLAlchemy/asyncpg URL into a plain libpq URL for psycopg.

    Raises:
        ValueError: The scheme is not PostgreSQL (the message never carries the URL).
    """
    if database_url.startswith(ASYNCPG_SCHEME):
        return PLAIN_SCHEME + database_url[len(ASYNCPG_SCHEME) :]
    if database_url.startswith(PLAIN_SCHEME):
        return database_url
    raise ValueError("unsupported database URL scheme for the checkpointer")


def _default_pool(conninfo: str) -> AsyncConnectionPool:
    return AsyncConnectionPool(conninfo, kwargs=CONNECTION_KWARGS, open=False)


class PostgresCheckpointer:
    """Owns the connection pool and the ``AsyncPostgresSaver`` built on it."""

    def __init__(
        self,
        database_url: str,
        pool_factory: Callable[[str], Any] = _default_pool,
        saver_factory: Callable[[Any], Any] = AsyncPostgresSaver,
    ) -> None:
        self._pool = pool_factory(to_psycopg_conninfo(database_url))
        self.saver = saver_factory(self._pool)
        self._started = False

    async def start(self) -> None:
        """Open the pool and create the checkpoint tables, once."""
        if self._started:
            return
        await self._pool.open()
        await self.saver.setup()
        self._started = True
        log.info("checkpointer_ready")

    async def close(self) -> None:
        await self._pool.close()
        self._started = False
        log.info("checkpointer_closed")


async def create_checkpointer(
    database_url: str | None,
    pool_factory: Callable[[str], Any] = _default_pool,
    saver_factory: Callable[[Any], Any] = AsyncPostgresSaver,
) -> PostgresCheckpointer | None:
    """A started checkpointer, or ``None`` when there is no database or it cannot start."""
    if not database_url:
        return None
    try:
        checkpointer = PostgresCheckpointer(database_url, pool_factory, saver_factory)
        await checkpointer.start()
    except Exception as exc:  # noqa: BLE001 - the app must still boot without a checkpointer
        log.warning("checkpointer_unavailable", error_type=type(exc).__name__)
        return None
    return checkpointer
