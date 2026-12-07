"""The graph checkpoint survives a new checkpointer instance (real Postgres, fakes for the rest)."""

import uuid

import asyncpg
import logfire
import pytest

from cag_estimate.graph.build import build_graph, run_graph
from cag_estimate.graph.checkpointer import PostgresCheckpointer
from cag_estimate.graph.nodes import EstimationNodes
from tests.graph_fakes import TRANSCRIPT, healthy_retriever, llm_script
from tests.integration.conftest import TEST_DATABASE_URL, probe_database

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _offline_logfire() -> None:
    logfire.configure(send_to_logfire=False, console=False)


async def test_state_is_read_back_from_a_second_checkpointer() -> None:
    try:
        await probe_database()
    except (OSError, asyncpg.PostgresError, TimeoutError) as error:
        pytest.skip(f"pgvector test database not reachable at {TEST_DATABASE_URL}: {error}")
    thread_id = f"it-{uuid.uuid4()}"
    first = PostgresCheckpointer(TEST_DATABASE_URL)
    await first.start()
    try:
        graph = build_graph(EstimationNodes(llm_script(), healthy_retriever()), first.saver)
        await run_graph(graph, TRANSCRIPT, thread_id)
    finally:
        await first.close()

    second = PostgresCheckpointer(TEST_DATABASE_URL)
    await second.start()
    try:
        reader = build_graph(EstimationNodes(llm_script(), healthy_retriever()), second.saver)
        snapshot = await reader.aget_state({"configurable": {"thread_id": thread_id}})
    finally:
        await second.close()

    assert snapshot.values["status"] == "validated"
    assert snapshot.values["transcript"] == TRANSCRIPT
