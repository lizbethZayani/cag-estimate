"""Agent failures. Messages are generic: provider text never leaks into them."""

from cag_estimate.agent.trace import AgentTrace


class AgentError(Exception):
    """Base class of every agent failure."""


class AgentGenerationError(AgentError):
    """The model call failed."""


class AgentOutputError(AgentError):
    """The final answer is missing or broke the estimate rules."""


class AgentMaxIterationsError(AgentError):
    """The agent did not return a final answer within the iteration limit."""

    def __init__(self, max_iterations: int, trace: AgentTrace) -> None:
        super().__init__(f"the agent did not finish within {max_iterations} iterations")
        self.trace = trace
