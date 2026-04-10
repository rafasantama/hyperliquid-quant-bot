"""Parquet-based data storage using Polars, partitioned by date."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from core.logger import get_logger

log = get_logger("store")


class ParquetStore:
    """Buffered writer that flushes records to date-partitioned Parquet files."""

    def __init__(
        self,
        base_dir: Path,
        *,
        flush_threshold: int = 1000,
    ) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._flush_threshold = flush_threshold
        self._buffers: dict[str, list[dict[str, Any]]] = {}

    def append(self, table: str, record: dict[str, Any]) -> None:
        """Append a single record to the named table buffer."""
        if table not in self._buffers:
            self._buffers[table] = []
        self._buffers[table].append(record)
        if len(self._buffers[table]) >= self._flush_threshold:
            self.flush(table)

    def flush(self, table: str | None = None) -> None:
        """Flush one or all table buffers to Parquet on disk."""
        tables = [table] if table else list(self._buffers.keys())
        for t in tables:
            buf = self._buffers.get(t, [])
            if not buf:
                continue
            try:
                df = pl.DataFrame(buf)
                date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                table_dir = self.base_dir / t
                table_dir.mkdir(parents=True, exist_ok=True)
                path = table_dir / f"{date_str}.parquet"

                if path.exists():
                    existing = pl.read_parquet(path)
                    df = pl.concat([existing, df], how="diagonal_relaxed")

                df.write_parquet(path)
                log.debug("flushed_parquet", table=t, records=len(buf), path=str(path))
                self._buffers[t] = []
            except Exception:
                log.exception("flush_failed", table=t, records=len(buf))

    def flush_all(self) -> None:
        """Flush every table buffer."""
        self.flush()

    def read(
        self,
        table: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pl.DataFrame:
        """Read Parquet files for a table, optionally filtered by date range."""
        table_dir = self.base_dir / table
        if not table_dir.exists():
            return pl.DataFrame()

        files = sorted(table_dir.glob("*.parquet"))
        if start_date:
            files = [f for f in files if f.stem >= start_date]
        if end_date:
            files = [f for f in files if f.stem <= end_date]
        if not files:
            return pl.DataFrame()

        frames = [pl.read_parquet(f) for f in files]
        return pl.concat(frames, how="diagonal_relaxed")

    @property
    def buffer_sizes(self) -> dict[str, int]:
        """Current record count per table buffer (un-flushed)."""
        return {t: len(buf) for t, buf in self._buffers.items() if buf}
