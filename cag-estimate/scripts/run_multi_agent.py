#!/usr/bin/env python3
"""Run the multi-agent estimation with a human review pause, in two separate processes.

Start (runs the graph; a paused run exits 0 and prints how to resume it):

    PYTHONPATH=src uv run python scripts/run_multi_agent.py session14/sample_transcript_edge_case.txt \
        [--estimation-id ID] [--model NAME] [--out PATH]

Resume (the checkpoint lives in Postgres, so this can be a fresh process, even after a restart):

    PYTHONPATH=src uv run python scripts/run_multi_agent.py --resume ESTIMATION_ID \
        --decision approve|adjust|reject [--adjust "Component name=HOURS" ...] [--note TEXT] \
        [--out PATH]

It needs the pgvector container with the ingested budgets and, for example in ``.env``:

    DATABASE_URL=postgresql+asyncpg://estimator:estimator@localhost:5433/estimator
    OPENAI_API_KEY=...

COST: a real start calls the OpenAI API and writes checkpoints to the project Postgres (thread id =
estimation id). Spans go to Logfire only when ``LOGFIRE_TOKEN`` is set; otherwise tracing is a no-op.

The report goes to stdout and, with ``--out``, to a file. Logs go to stderr. Exit codes: 0 success
(including a run paused for review), 1 the graph is not configured, the run failed or there is
nothing to resume, 2 bad input (unreadable transcript, invalid decision or arguments).
"""

import argparse
import asyncio
import sys
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, TextIO
from uuid import uuid4

import structlog
from pydantic import ValidationError
from run_graph import (
    EXIT_BAD_INPUT,
    EXIT_FAILED,
    EXIT_OK,
    _configure_stderr_logging,
    apply_model_override,
    emit_report,
    flush_logfire,
    read_transcript,
)

from cag_estimate.config import get_settings
from cag_estimate.graph.assembly import GraphAssembly, build_estimation_graph
from cag_estimate.graph.observability import configure_observability
from cag_estimate.multiagent.assembly import build_multiagent_assembly
from cag_estimate.multiagent.build import (
    pending_review,
    resume_multiagent,
    review_state,
    run_multiagent,
)
from cag_estimate.multiagent.report import render_multiagent_report
from cag_estimate.multiagent.schemas import HumanDecision

NOT_CONFIGURED = (
    "error: the multi-agent graph is not configured (reason: {reason}); "
    "it needs DATABASE_URL, OPENAI_API_KEY and the ingested budgets"
)
RUN_FAILED = "error: the multi-agent run failed; see the logs on stderr"
NO_CHECKPOINT = "error: no checkpoint for that estimation id"
NOT_PAUSED = "error: the run is not paused"
BAD_ADJUST = "error: --adjust must look like 'Component name=HOURS'"
RESUME_HINT = (
    "paused for human review. Resume with: PYTHONPATH=src uv run python "
    "scripts/run_multi_agent.py --resume {id} --decision approve|adjust|reject "
    '[--adjust "Component name=HOURS" ...] [--note TEXT]'
)

log = structlog.get_logger()

AssemblyBuilder = Callable[[Any], Awaitable[GraphAssembly]]
Job = Callable[[Any], Awaitable[dict]]


class CliError(Exception):
    """A failure reported on stderr with its exit code; the message never carries internals."""

    def __init__(self, message: str, code: int = EXIT_FAILED) -> None:
        super().__init__(message)
        self.code = code


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the multi-agent estimation or resume it.")
    parser.add_argument("transcript", nargs="?", type=Path, help="UTF-8 text file (start mode)")
    parser.add_argument("--estimation-id", default=None, help="thread id (default: a new uuid)")
    parser.add_argument("--model", default=None, help="overrides GRAPH_MODEL")
    parser.add_argument("--out", type=Path, default=None, help="also write the report here")
    parser.add_argument("--resume", metavar="ESTIMATION_ID", default=None, help="resume this run")
    parser.add_argument("--decision", choices=("approve", "adjust", "reject"), default=None)
    parser.add_argument("--adjust", action="append", default=[], metavar="COMPONENT=HOURS")
    parser.add_argument("--note", default=None, help="free-text note stored with the decision")
    args = parser.parse_args(argv)
    if (args.transcript is None) == (args.resume is None):
        parser.error("give either a transcript (start) or --resume ESTIMATION_ID")
    if args.resume is None and (args.decision or args.adjust or args.note):
        parser.error("--decision, --adjust and --note are only valid with --resume")
    if args.resume is not None and args.decision is None:
        parser.error("--resume requires --decision")
    return args


def _parse_adjustment(raw: str) -> dict[str, Any]:
    name, _, hours = raw.rpartition("=")
    try:
        return {"component": name.strip(), "estimated_hours": float(hours)}
    except ValueError:
        raise CliError(BAD_ADJUST, EXIT_BAD_INPUT) from None


def build_decision(args: argparse.Namespace) -> HumanDecision:
    """The validated decision; an invalid one names the rule only, never the input values."""
    adjustments = [_parse_adjustment(raw) for raw in args.adjust]
    try:
        return HumanDecision(action=args.decision, adjustments=adjustments, note=args.note)
    except ValidationError as exc:
        rules = "; ".join(sorted({e["msg"].removeprefix("Value error, ") for e in exc.errors()}))
        raise CliError(f"error: invalid decision: {rules}", EXIT_BAD_INPUT) from None


async def build_multiagent(settings: Any) -> GraphAssembly:
    """The S13 assembly supplies the Postgres checkpointer; the multi-agent graph reuses its saver."""
    base = await build_estimation_graph(settings)
    if base.checkpointer is None:
        return base
    assembly = build_multiagent_assembly(settings, base.checkpointer.saver)
    if assembly.graph is None:
        await base.checkpointer.close()
        return GraphAssembly(reason=assembly.reason)
    return GraphAssembly(graph=assembly.graph, checkpointer=base.checkpointer)


async def _amain(settings: Any, build_assembly: AssemblyBuilder, job: Job) -> dict:
    """Build, run the job and always close the checkpointer; failures become ``CliError``."""
    assembly = await build_assembly(settings)
    if assembly.graph is None:
        raise CliError(NOT_CONFIGURED.format(reason=assembly.reason))
    try:
        return await job(assembly.graph)
    except CliError:
        raise
    except Exception as exc:  # noqa: BLE001 - the CLI reports a generic failure
        log.error("multiagent_run_failed", error_type=type(exc).__name__)
        raise CliError(RUN_FAILED) from None
    finally:
        if assembly.checkpointer is not None:
            await assembly.checkpointer.close()


def _start_job(run: Callable[..., Awaitable[dict]], transcript: str, estimation_id: str) -> Job:
    async def job(graph: Any) -> dict:
        return await run(graph, transcript, estimation_id)

    return job


def _resume_job(
    inspect: Callable[..., Awaitable[str]],
    resume: Callable[..., Awaitable[dict]],
    estimation_id: str,
    decision: HumanDecision,
) -> Job:
    async def job(graph: Any) -> dict:
        state = await inspect(graph, estimation_id)
        if state == "missing":
            raise CliError(NO_CHECKPOINT)
        if state == "finished":
            raise CliError(NOT_PAUSED)
        return await resume(graph, estimation_id, decision)

    return job


def _plan(args: argparse.Namespace, run: Any, resume: Any, inspect: Any) -> tuple[Job, str]:
    """The job to run and the estimation id it works on; bad input raises ``CliError``."""
    if args.resume is not None:
        return _resume_job(inspect, resume, args.resume, build_decision(args)), args.resume
    try:
        transcript = read_transcript(args.transcript)
    except (OSError, UnicodeDecodeError):
        raise CliError(
            "error: cannot read the transcript file as UTF-8 text", EXIT_BAD_INPUT
        ) from None
    estimation_id = args.estimation_id or uuid4().hex
    return _start_job(run, transcript, estimation_id), estimation_id


def _hint(result: dict, estimation_id: str) -> str:
    if pending_review(result):
        return RESUME_HINT.format(id=estimation_id)
    return f"estimation_id (thread id of the checkpoints and trace): {estimation_id}"


def main(
    argv: Sequence[str] | None = None,
    build_assembly: AssemblyBuilder = build_multiagent,
    run: Callable[..., Awaitable[dict]] = run_multiagent,
    resume: Callable[..., Awaitable[dict]] = resume_multiagent,
    inspect: Callable[..., Awaitable[str]] = review_state,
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
        job, estimation_id = _plan(args, run, resume, inspect)
        effective = apply_model_override(settings or get_settings(), args.model)
        configure(effective.logfire_token)
        try:
            result = asyncio.run(_amain(effective, build_assembly, job))
        finally:
            flush()
    except CliError as exc:
        err.write(f"{exc}\n")
        return exc.code
    emit_report(render_multiagent_report(result), out, args.out)
    err.write(_hint(result, estimation_id) + "\n")
    return EXIT_OK


if __name__ == "__main__":
    _configure_stderr_logging()
    sys.exit(main())
