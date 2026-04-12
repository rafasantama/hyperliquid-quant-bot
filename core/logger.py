"""Structured JSON logging via structlog."""
from __future__ import annotations

import atexit
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, IO, TextIO

import structlog


class _TeeTextIO:
    """Write to multiple text streams (stdout + run log file)."""

    def __init__(self, *streams: TextIO) -> None:
        self._streams = streams

    def write(self, s: str) -> int:
        for st in self._streams:
            st.write(s)
        return len(s)

    def flush(self) -> None:
        for st in self._streams:
            st.flush()


def setup_logging(
    level: str = "INFO",
    *,
    log_dir: Path | None = None,
    write_run_file: bool = True,
) -> Path | None:
    """Configure structlog for structured JSON to stdout and optionally a run file.

    When ``write_run_file`` is True, each process writes one JSONL file under
    ``log_dir`` (default ``logs/runs``) named ``bot_<UTC>_<pid>.jsonl`` for
    offline analysis. Returns the path, or ``None`` if file logging is off.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    run_log: IO[str] | None = None
    run_path: Path | None = None
    output: TextIO = sys.stdout

    if write_run_file:
        base = log_dir or Path("logs/runs")
        base.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_path = base / f"bot_{ts}_{os.getpid()}.jsonl"
        run_log = open(run_path, "w", encoding="utf-8")
        atexit.register(run_log.close)
        output = _TeeTextIO(sys.stdout, run_log)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.dev.set_exc_info,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=output),
        cache_logger_on_first_use=True,
    )

    return run_path


def get_logger(name: str | None = None, **initial_context: Any) -> structlog.BoundLogger:
    """Get a structured logger, optionally bound with initial context fields."""
    logger: structlog.BoundLogger = structlog.get_logger(name)
    if initial_context:
        logger = logger.bind(**initial_context)
    return logger
