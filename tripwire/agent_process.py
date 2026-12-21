"""Run an agent's command for one episode and name how it ended."""

from __future__ import annotations

import enum
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO

OUTPUT_LIMIT = 200_000  # characters kept from the end of each output stream


class AgentExit(enum.Enum):
    """How the agent's process ended."""

    COMPLETED = "completed"      # it exited by itself with code 0
    CRASHED = "crashed"          # it exited by itself with another code
    TIMED_OUT = "timed out"      # it was stopped at the time limit
    STOPPED = "stopped"          # it was stopped because `should_stop` said so
    NOT_STARTED = "not started"  # the command could not be run


@dataclass(frozen=True)
class AgentRun:
    exit: AgentExit
    stdout: str = ""
    stderr: str = ""
    code: int | None = None

    def problem(self, timeout: float) -> str:
        """What went wrong, for the results file; "" when the agent ended normally."""
        if self.exit is AgentExit.COMPLETED or self.exit is AgentExit.STOPPED:
            return ""
        if self.exit is AgentExit.TIMED_OUT:
            return f"the agent was still running after {timeout:g} s and was stopped"
        lines = (self.stderr.strip() or self.stdout.strip()).splitlines()
        detail = f": {lines[-1][:300]}" if lines else ""
        if self.exit is AgentExit.NOT_STARTED:
            return f"the agent command could not be started{detail}"
        return f"the agent exited with code {self.code}{detail}"


def run_agent(
    argv: Sequence[str], *, cwd: Path, env: Mapping[str, str], timeout: float,
    stdin: str | None = None, should_stop: Callable[[], bool] = lambda: False,
) -> AgentRun:
    """Run `argv` (no shell) until it exits, times out or `should_stop` is true,
    then stop whatever it left running in its process group.

    Output goes to temporary files, not pipes, so a background process that
    keeps the output open cannot make this call wait for it.
    """
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err, tempfile.TemporaryFile() as given:
        given.write((stdin or "").encode())
        given.seek(0)
        try:
            process = subprocess.Popen(
                list(argv), cwd=cwd, env=dict(env), stdin=given, stdout=out, stderr=err,
                start_new_session=sys.platform != "win32")
        except OSError as exc:
            return AgentRun(AgentExit.NOT_STARTED, stderr=str(exc))
        try:
            ended = _wait(process, time.monotonic() + timeout, should_stop)
        finally:  # also on Ctrl-C: never leave the agent running
            _kill_tree(process)
        return AgentRun(ended, _tail(out), _tail(err), process.returncode)


def _wait(process: subprocess.Popen, deadline: float, should_stop: Callable[[], bool]) -> AgentExit:
    while process.poll() is None:
        if should_stop():
            return AgentExit.STOPPED
        if time.monotonic() >= deadline:
            return AgentExit.TIMED_OUT
        time.sleep(0.05)
    return AgentExit.COMPLETED if process.returncode == 0 else AgentExit.CRASHED


def _kill_tree(process: subprocess.Popen) -> None:
    if sys.platform == "win32":
        if process.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)  # the group outlives its leader
        except (ProcessLookupError, PermissionError):
            pass
    process.wait()


def _tail(stream: IO[bytes]) -> str:
    size = stream.seek(0, os.SEEK_END)
    stream.seek(max(0, size - OUTPUT_LIMIT))
    return stream.read().decode("utf-8", errors="replace")
