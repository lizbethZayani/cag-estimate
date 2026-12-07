"""Trace of an agent run: one step per model turn (reasoning, actions, observations)."""

from dataclasses import dataclass, field
from typing import Any

from cag_estimate.schemas.agent_estimate import AgentEstimate


@dataclass(frozen=True)
class TraceAction:
    tool: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class TraceStep:
    index: int
    reasoning: str
    actions: list[TraceAction]
    observations: list[str]


@dataclass(frozen=True)
class AgentTrace:
    steps: list[TraceStep] = field(default_factory=list)


@dataclass(frozen=True)
class AgentResult:
    estimate: AgentEstimate
    trace: AgentTrace
