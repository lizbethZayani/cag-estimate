"""Alembic ``include_object`` filter: LangGraph owns its checkpoint tables, not Alembic."""

from typing import Any

LANGGRAPH_TABLES = frozenset(
    {"checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations"}
)


def include_object(
    obj: Any, name: str | None, type_: str, reflected: bool, compare_to: Any
) -> bool:
    """False for the LangGraph checkpoint tables, so autogenerate never touches them."""
    return not (type_ == "table" and name in LANGGRAPH_TABLES)
