"""Append immutable step snapshots to a JSON-lines trace."""

import json
from dataclasses import asdict
from pathlib import Path

from forkserve.engine.types import StepTrace


class TraceWriter:
    """Keep each step on one flushed line so readers can follow a running server."""

    def __init__(self, path: Path):
        self._file = path.open("a", encoding="utf-8")

    def write(self, trace: StepTrace) -> None:
        """Append one complete JSON record."""
        self._file.write(json.dumps(asdict(trace), allow_nan=False) + "\n")
        self._file.flush()

    def close(self) -> None:
        """Close the trace; repeated closes are harmless."""
        self._file.close()

    def __enter__(self) -> "TraceWriter":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
