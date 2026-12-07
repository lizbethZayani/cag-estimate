"""Errors of the estimation graph; none of them carries raw provider text."""


class GraphError(Exception):
    """Base class of the graph's LLM failures."""


class GraphGenerationError(GraphError):
    """The model produced no usable answer (provider failure or no parsed output)."""


class GraphOutputError(GraphError):
    """The answer broke a validation rule; the message names the failed rule only."""
