#!/usr/bin/env python3
"""Run the tool-calling estimation agent on a transcript file and print its Markdown report.

It needs the pgvector container with the ingested budgets and these variables, for example in
``.env``. COST: a run calls the real OpenAI API (several reasoning turns).

    DATABASE_URL=postgresql+asyncpg://estimator:estimator@localhost:5433/estimator
    OPENAI_API_KEY=...

    PYTHONPATH=src uv run python scripts/run_agent.py session12/sample_transcript_simple.txt \
        --model gpt-5-mini
    PYTHONPATH=src uv run python scripts/run_agent.py session12/sample_transcript_complex.txt \
        --out session12/TRACE_complex.md

The report (estimate table and step-by-step trace) goes to stdout and, with ``--out``, to a file.
Logs go to stderr. Exit codes: 0 success, 1 not configured or the agent failed (generic message
on stderr, the partial trace on stdout when the step limit was hit), 2 bad usage or input.
"""

import argparse
import asyncio
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, TextIO

import structlog

from cag_estimate.agent.errors import AgentError, AgentMaxIterationsError
from cag_estimate.agent.trace import AgentResult
from cag_estimate.agent.trace_render import render_report, render_trace
from cag_estimate.config import get_settings
from cag_estimate.dependencies import build_agent_loop
from cag_estimate.logging_config import configure_logging

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_BAD_INPUT = 2

MODELS = ("gpt-5-nano", "gpt-5-mini", "gpt-5")
NOT_CONFIGURED = "error: the agent is not configured (needs OPENAI_API_KEY and DATABASE_URL)"
AGENT_FAILED = "error: the agent failed; see the logs on stderr"
AGENT_DID_NOT_FINISH = "error: the agent did not finish within its step limit; partial trace above"


class AgentRunner(Protocol):
    async def run(self, transcript: str) -> AgentResult: ...


LoopBuilder = Callable[[str | None], AgentRunner | None]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the estimation agent on a transcript.")
    parser.add_argument("transcript", type=Path, help="UTF-8 text file with the transcript")
    parser.add_argument("--model", choices=MODELS, default=None, help="overrides AGENT_MODEL")
    parser.add_argument("--out", type=Path, default=None, help="also write the report here")
    return parser.parse_args(argv)


def read_transcript(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def emit_report(report: str, stdout: TextIO, out_path: Path | None) -> None:
    stdout.write(report)
    if out_path is not None:
        out_path.write_text(report, encoding="utf-8")


def _fail(error: AgentError, stdout: TextIO, stderr: TextIO) -> int:
    if isinstance(error, AgentMaxIterationsError):
        stdout.write(render_trace(error.trace) + "\n")
        stderr.write(AGENT_DID_NOT_FINISH + "\n")
    else:
        stderr.write(AGENT_FAILED + "\n")
    return EXIT_FAILED


def main(
    argv: Sequence[str] | None = None,
    build_loop: LoopBuilder = build_agent_loop,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    out = stdout or sys.stdout
    err = stderr or sys.stderr
    args = parse_args(argv)
    try:
        transcript = read_transcript(args.transcript)
    except (OSError, UnicodeDecodeError):
        err.write("error: cannot read the transcript file as UTF-8 text\n")
        return EXIT_BAD_INPUT
    loop = build_loop(args.model)
    if loop is None:
        err.write(NOT_CONFIGURED + "\n")
        return EXIT_FAILED
    try:
        result = asyncio.run(loop.run(transcript))
    except AgentError as exc:
        return _fail(exc, out, err)
    emit_report(render_report(result), out, args.out)
    return EXIT_OK


def _configure_stderr_logging() -> None:
    configure_logging(get_settings().log_level)
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(file=sys.stderr))


if __name__ == "__main__":
    _configure_stderr_logging()
    sys.exit(main())
