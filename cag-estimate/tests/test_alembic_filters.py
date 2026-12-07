"""Autogenerate must never touch the LangGraph checkpoint tables."""

import pytest

from cag_estimate.db.alembic_filters import include_object

CHECKPOINT_TABLES = [
    "checkpoints",
    "checkpoint_blobs",
    "checkpoint_writes",
    "checkpoint_migrations",
]


@pytest.mark.parametrize("name", CHECKPOINT_TABLES)
def test_checkpoint_tables_are_excluded(name: str) -> None:
    assert include_object(None, name, "table", True, None) is False


@pytest.mark.parametrize("name", ["rag_chunks", "budgets", "checkpoints_extra"])
def test_other_tables_are_included(name: str) -> None:
    assert include_object(None, name, "table", True, None) is True


def test_non_table_objects_are_included() -> None:
    assert include_object(None, "checkpoints", "index", True, None) is True
