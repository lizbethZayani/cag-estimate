"""Structured LLM access of the graph nodes through the OpenAI Responses API."""

from typing import Protocol, TypeVar

import structlog
from pydantic import BaseModel, ValidationError

from cag_estimate.graph.errors import GraphGenerationError, GraphOutputError
from cag_estimate.services.rag_generation import ResponsesClient, failed_rules

log = structlog.get_logger()

T = TypeVar("T", bound=BaseModel)


class StructuredLlm(Protocol):
    """What the nodes need: one prompt pair in, one validated Pydantic object out."""

    async def parse(self, system: str, user: str, schema: type[T]) -> T: ...


class GraphLlm:
    """``StructuredLlm`` backed by ``client.responses.parse`` with a strict ``text_format``."""

    def __init__(self, client: ResponsesClient, model: str, max_output_tokens: int) -> None:
        self._client = client
        self._model = model
        self._max_output_tokens = max_output_tokens

    async def parse(self, system: str, user: str, schema: type[T]) -> T:
        """Return the parsed output.

        Raises:
            GraphOutputError: The answer broke the schema's integrity rules.
            GraphGenerationError: The provider failed or returned no parsed answer.
        """
        try:
            response = await self._client.responses.parse(
                model=self._model,
                input=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                text_format=schema,
                max_output_tokens=self._max_output_tokens,
            )
        except ValidationError as exc:
            raise GraphOutputError(failed_rules(exc)) from exc
        except Exception as exc:
            log.warning("graph_llm_failed", error_type=type(exc).__name__)
            raise GraphGenerationError("the generation request failed") from exc
        if response.output_parsed is None:
            raise GraphGenerationError("the model returned no parsable output")
        return response.output_parsed
