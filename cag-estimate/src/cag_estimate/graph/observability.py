"""Tracing of the graph nodes: one Logfire span per node."""

from contextlib import AbstractContextManager

import logfire


def node_span(name: str) -> AbstractContextManager[logfire.LogfireSpan]:
    """A span titled ``node: <name>`` (the node name is also a span attribute)."""
    return logfire.span("node: {name}", name=name)
