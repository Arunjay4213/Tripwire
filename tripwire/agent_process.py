"""Run an agent's command for one episode and name how it ended."""

from __future__ import annotations

import enum
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from tripwire.harness.plain import one_line

OUTPUT_LIMIT = 200_000  # bytes kept from the end of each output stream; the rest is dropped as it comes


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

    def problem(self, timeout: float, redact: Callable[[str], str] = lambda text: text) -> str:
        """What went wrong, for the results file; "" when the agent ended normally.
        `redact` is applied to what the agent printed before that is shortened."""
        if self.exit is AgentExit.COMPLETED or self.exit is AgentExit.STOPPED:
            return ""
        if self.exit is AgentExit.TIMED_OUT:
            return f"the agent was still running after {timeout:g} s and was stopped"
        lines = (self.stderr.strip() or self.stdout.strip()).splitlines()
        detail = f": {one_line(redact(lines[-1]))[:300]}" if lines else ""
        if self.exit is AgentExit.NOT_STARTED:
            return f"the agent command could not be started{detail}"
        return f"the agent exited with code {self.code}{detail}"


def run_agent(
    argv: Sequence[str], *, cwd: Path, env: Mapping[str, str], timeout: float,
    stdin: str | None = None, should_stop: Callable[[], bool] = lambda: False,
) -> AgentRun:
    """Run `argv` (no shell) until it exits, times out or `should_stop` is true,
    then stop whatever it left running in its process group.

    Only the end of each output stream is kept, and only in memory, so an agent that
    prints without end cannot fill this machine's disk.
    """
    with tempfile.TemporaryFile() as given:
        given.write((stdin or "").encode())
        given.seek(0)
        try:
            process = subprocess.Popen(
                list(argv), cwd=cwd, env=dict(env), stdin=given, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                start_new_session=sys.platform != "win32")
        except OSError as exc:
            return AgentRun(AgentExit.NOT_STARTED, stderr=str(exc))
        out, err = _Tail(process.stdout), _Tail(process.stderr)
        try:
            ended = _wait(process, time.monotonic() + timeout, should_stop)
        finally:  # also on Ctrl-C: never leave the agent running
            _kill_tree(process)
        return AgentRun(ended, out.text(), err.text(), process.returncode)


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


class _Tail:
    """Reads a stream on its own thread and keeps its last OUTPUT_LIMIT bytes."""

    def __init__(self, stream: IO[bytes] | None) -> None:
        assert stream is not None
        self._stream = stream
        self._kept = bytearray()
        self._abandoned = False
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        with self._stream:
            while chunk := os.read(self._stream.fileno(), 65536):
                self._kept += chunk
                del self._kept[:-OUTPUT_LIMIT]
                if self._abandoned:  # a process that left the group still writes; closing ends that
                    return

    def text(self) -> str:
        """What was kept, once the stream ends. A process that left the agent's group may keep it
        open, so this waits only a moment."""
        self._thread.join(1)
        self._abandoned = True
        return bytes(self._kept).decode("utf-8", errors="replace")
