#!/usr/bin/env python3
"""Run the LangGraph estimation on a transcript file and print its plain-text report.

Usage (hours are the unit everywhere):

    PYTHONPATH=src uv run python scripts/run_graph.py session12/sample_transcript_complex.txt \
        [--estimation-id ID] [--model NAME] [--out PATH]

It needs the pgvector container with the ingested budgets and, for example in ``.env``:

    DATABASE_URL=postgresql+asyncpg://estimator:estimator@localhost:5433/estimator
    OPENAI_API_KEY=...

COST: a real run calls the OpenAI API and writes checkpoints to the project Postgres (thread id =
estimation id). Spans go to Logfire only when ``LOGFIRE_TOKEN`` is set; otherwise tracing is a no-op.

The report goes to stdout and, with ``--out``, to a file. Logs go to stderr. Exit codes: 0 success,
1 the graph is not configured or the run failed (generic message on stderr), 2 unreadable transcript.
"""

import argparse
import asyncio
import sys
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, TextIO
from uuid import uuid4

import structlog

from cag_estimate.config import get_settings
from cag_estimate.graph.assembly import GraphAssembly, build_estimation_graph
from cag_estimate.graph.build import run_graph
from cag_estimate.graph.observability import configure_observability
from cag_estimate.graph.report import render_graph_report
from cag_estimate.logging_config import configure_logging

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_BAD_INPUT = 2

NOT_CONFIGURED = (
    "error: the estimation graph is not configured (reason: {reason}); "
    "it needs DATABASE_URL, OPENAI_API_KEY and the ingested budgets"
)
RUN_FAILED = "error: the estimation graph failed; see the logs on stderr"

log = structlog.get_logger()

AssemblyBuilder = Callable[[Any], Awaitable[GraphAssembly]]
GraphRunner = Callable[[Any, str, str], Awaitable[dict]]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the estimation graph on a transcript.")
    parser.add_argument("transcript", type=Path, help="UTF-8 text file with the transcript")
    parser.add_argument("--estimation-id", default=None, help="thread id (default: a new uuid)")
    parser.add_argument("--model", default=None, help="overrides GRAPH_MODEL")
    parser.add_argument("--out", type=Path, default=None, help="also write the report here")
    return parser.parse_args(argv)


def read_transcript(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def apply_model_override(settings: Any, model: str | None) -> Any:
    """A copy of the settings with ``graph_model`` replaced; the cached object is untouched."""
    if model is None:
        return settings
    return settings.model_copy(update={"graph_model": model})


def emit_report(report: str, stdout: TextIO, out_path: Path | None) -> None:
    stdout.write(report)
    if out_path is not None:
        out_path.write_text(report, encoding="utf-8")


def flush_logfire() -> None:
    """Export pending spans before the process exits; never fails the run."""
    try:
        import logfire

        logfire.force_flush()
    except Exception as exc:  # noqa: BLE001 - tracing must never break the CLI
        log.warning("logfire_flush_failed", error_type=type(exc).__name__)


async def _execute(
    assembly: GraphAssembly, run: GraphRunner, transcript: str, estimation_id: str
) -> dict | None:
    """Run the graph; the checkpointer is closed whatever happens. ``None`` means it failed."""
    try:
        return await run(assembly.graph, transcript, estimation_id)
    except Exception as exc:  # noqa: BLE001 - the CLI reports a generic failure
        log.error("graph_run_failed", error_type=type(exc).__name__)
        return None
    finally:
        if assembly.checkpointer is not None:
            await assembly.checkpointer.close()


async def _amain(
    settings: Any,
    build_assembly: AssemblyBuilder,
    run: GraphRunner,
    transcript: str,
    estimation_id: str,
) -> tuple[GraphAssembly, dict | None]:
    assembly = await build_assembly(settings)
    if assembly.graph is None:
        return assembly, None
    return assembly, await _execute(assembly, run, transcript, estimation_id)


def main(
    argv: Sequence[str] | None = None,
    build_assembly: AssemblyBuilder = build_estimation_graph,
    run: GraphRunner = run_graph,
    configure: Callable[[str | None], None] = lambda token: configure_observability(None, token),
    flush: Callable[[], None] = flush_logfire,
    settings: Any = None,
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
    effective = apply_model_override(settings or get_settings(), args.model)
    estimation_id = args.estimation_id or uuid4().hex
    configure(effective.logfire_token)
    try:
        assembly, state = asyncio.run(
            _amain(effective, build_assembly, run, transcript, estimation_id)
        )
    finally:
        flush()
    if assembly.graph is None:
        err.write(NOT_CONFIGURED.format(reason=assembly.reason) + "\n")
        return EXIT_FAILED
    if state is None:
        err.write(RUN_FAILED + "\n")
        return EXIT_FAILED
    emit_report(render_graph_report(state), out, args.out)
    err.write(f"estimation_id (thread id of the checkpoints and trace): {estimation_id}\n")
    return EXIT_OK


def _configure_stderr_logging() -> None:
    configure_logging(get_settings().log_level)
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(file=sys.stderr))


if __name__ == "__main__":
    _configure_stderr_logging()
    sys.exit(main())
