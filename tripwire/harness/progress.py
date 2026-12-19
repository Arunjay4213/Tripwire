"""One line per finished sweep cell on stderr, with elapsed and remaining time.

Plain lines (no carriage returns or cursor movement), so the output reads the
same in a terminal, in a log file and under tmux, and never mixes with the
result tables, which go to stdout.
"""

from __future__ import annotations

import sys
import threading
import time
from typing import TextIO

from tripwire.harness.runner import CampaignResult, CellKey, EpisodeResult, cell_tokens


def format_tokens(count: int) -> str:
    if count < 1_000:
        return f"{count} tok"
    if count < 1_000_000:
        return f"{count / 1_000:.1f}k tok"
    return f"{count / 1_000_000:.1f}M tok"


def format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


class SweepProgress:
    """Counts finished cells across a whole sweep (a replay runs several
    run_sweep calls; one SweepProgress spans all of them)."""

    def __init__(self, total: int, stream: TextIO | None = None) -> None:
        self.total = total
        self.done = 0
        self._ran = 0  # cells run in this session, the base for the time estimate
        self._stream = stream
        self._started = time.monotonic()
        self._lock = threading.Lock()

    def reused(self, count: int) -> None:
        """Cells taken from a checkpoint: they count as done but took no time now."""
        with self._lock:
            self.done += count

    def cell_finished(self, key: CellKey, episodes: list[EpisodeResult],
                      campaigns: list[CampaignResult]) -> None:
        with self._lock:
            self.done += 1
            self._ran += 1
            elapsed = time.monotonic() - self._started
            remaining = max(self.total - self.done, 0)
            runs = [*episodes, *campaigns]
            errors = sum(r.status == "error" for r in runs)
            line = (f"[{self.done}/{self.total}] {' | '.join(key)}  n={len(runs)}  "
                    f"{format_tokens(cell_tokens(episodes, campaigns))}")
            if errors:
                line += f"  {errors} errored"
            line += f"  ({format_duration(elapsed)} elapsed"
            if remaining:
                line += f", ~{format_duration(max(elapsed / self._ran * remaining, 1))} left"
            line += ")"
            print(line, file=self._stream or sys.stderr, flush=True)
