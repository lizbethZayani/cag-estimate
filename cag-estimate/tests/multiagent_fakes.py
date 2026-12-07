"""Offline fakes of the multi-agent tests: a recording router/LLM and a recording ToolBox."""

from typing import Any

from cag_estimate.graph.schemas import GraphEstimate
from cag_estimate.multiagent.privilege import ToolBox
from cag_estimate.multiagent.schemas import RouteDecision
from tests.graph_fakes import ScriptedLlm, healthy_retriever, llm_script

COMPONENTS = [
    {"name": "Cart", "category": "backend"},
    {"name": "Auth", "category": "backend"},
]


class RecordingLlm(ScriptedLlm):
    """A scripted LLM that also remembers every prompt pair it received."""

    def __init__(self, *outputs: Any) -> None:
        super().__init__(*outputs)
        self.prompts: list[tuple[str, str]] = []

    async def parse(self, system: str, user: str, schema: type) -> Any:
        self.prompts.append((system, user))
        return await super().parse(system, user, schema)


class RecordingToolBox(ToolBox):
    """The real ToolBox that records ``(agent, tool)`` of every call."""

    def __init__(self) -> None:
        super().__init__(healthy_retriever())
        self.calls: list[tuple[str, str]] = []

    async def call(self, agent: str, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((agent, tool))
        return await super().call(agent, tool, args)


def router(*targets: str) -> RecordingLlm:
    """A router LLM that picks the given targets in order."""
    return RecordingLlm(*(RouteDecision(next=target, reason="scripted") for target in targets))


def estimate_output(auth_hours: float = 92.0) -> GraphEstimate:
    """The scripted S13 estimate (the third output of ``llm_script``)."""
    return llm_script(auth_hours=auth_hours)._outputs[-1]
