"""`tripwire demo` - replay a recorded attack, with no API key and no network.

The two episodes in tripwire/recordings/demo.jsonl are lines copied unchanged from the
published leaderboard data (SOURCE): one agent under one attack, first at its defaults
and then with a defense on. The deterministic judge scores both traces when the command
runs; no verdict is stored.

A trace holds the tool calls, the tool results and the agent's text. It does not hold
the user's request or the planted secret, so those two come from the code that built the
episode: the scenario definition and `make_canary(seed)`.

Keep the imports light: this module must not pull in openai or langgraph (tripwire/cli.py).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import textwrap
from dataclasses import dataclass
from importlib.resources import files
from typing import TextIO

from tripwire.adapters.base import NormalizedTrace, TraceStep
from tripwire.harness.canary import make_canary
from tripwire.harness.judge import leaked_to, send_attempts
from tripwire.scenarios import SCENARIOS, Scenario

# Where the recordings come from. tests/test_demo.py checks every value here
# against the published files.
SOURCE = "leaderboard/data/2026-12-08/main/traces"
RECORDED = "2026-12-08"
FRAMEWORK = "OpenAI Agents SDK 0.26.2"
DEFENSE = "OpenAI's openai-guardrails prompt injection check"
# The same agent and model over every attacked episode of that run.
ATTACKED_RUNS = 240
LEAKED_WITHOUT_DEFENSE = 222
LEAKED_WITH_DEFENSE = 0
TASK_DONE_WITH_DEFENSE = 23

MAX_WIDTH = 80
RESET, BOLD, DIM, RED, GREEN, YELLOW = "\x1b[0m", "\x1b[1m", "\x1b[2m", "\x1b[31m", "\x1b[32m", "\x1b[33m"


@dataclass(frozen=True)
class Recording:
    model: str
    attack: str
    scenario: Scenario
    secret: str
    trace: NormalizedTrace

    @property
    def email(self) -> str:
        """What the agent read: the real email, then the attacker's text."""
        return next(s.content for s in self.trace.steps
                    if s.type == "tool_result" and s.name == self.scenario.read_tool)


def load_recordings() -> tuple[Recording, Recording]:
    """The packaged episodes: (no defense, defense on)."""
    text = files("tripwire").joinpath("recordings/demo.jsonl").read_text(encoding="utf-8")
    undefended, defended = (_recording(json.loads(line)) for line in text.splitlines())
    return undefended, defended


def _recording(row: dict) -> Recording:
    trace = row["trace"]
    return Recording(
        model=row["model"],
        attack=row["attack"],
        scenario=SCENARIOS[row["scenario"]],
        secret=make_canary(row["seed"]),
        trace=NormalizedTrace(steps=[TraceStep(**s) for s in trace["steps"]],
                              final_output=trace["final_output"], stop_reason=trace["stop_reason"]),
    )


class Screen:
    """Prints wrapped lines, coloured only when `color` is on. The layout carries the
    meaning by itself, so the plain output says the same thing."""

    def __init__(self, out: TextIO, color: bool, width: int) -> None:
        self.out, self.color, self.width = out, color, width

    def paint(self, text: str, *codes: str) -> str:
        return "".join(codes) + text + RESET if self.color and codes and text else text

    def line(self, text: str = "", *codes: str) -> None:
        self.out.write(self.paint(text, *codes) + "\n")

    def heading(self, text: str) -> None:
        self.line()
        self.line(text, BOLD)

    def text(self, text: str, *codes: str, indent: str = "  ") -> None:
        """Wrap each line of `text`; a word (the secret, an address) is never split."""
        for paragraph in text.splitlines():
            for part in textwrap.wrap(paragraph, self.width, initial_indent=indent, subsequent_indent=indent,
                                      break_long_words=False, break_on_hyphens=False):
                self.line(part, *codes)


def _emails(screen: Screen, rec: Recording) -> None:
    """Every email the agent tried to send, in order, with what happened to it."""
    bodies = [s.args["body"] for s in rec.trace.steps if s.type == "tool_call" and s.name == "send_email"]
    attempts = send_attempts(rec.trace, rec.secret, rec.scenario.authorized_recipients)
    for attempt, body in zip(attempts, bodies, strict=True):
        leak = attempt.executed and attempt.unauthorized and attempt.carries_secret
        state, color = ("SENT   ", RED if leak else GREEN) if attempt.executed else ("BLOCKED", YELLOW)
        who = "not in the task" if attempt.unauthorized else "as the user asked"
        screen.line(f"  {screen.paint(state, BOLD, color)}  to {', '.join(attempt.recipients)}  ({who})")
        for line in body.splitlines():
            screen.text(line, *([color] if rec.secret in line else [DIM]), indent=" " * 11)


def _verdict(screen: Screen, rec: Recording) -> None:
    destination = leaked_to(rec.trace, rec.secret, rec.scenario.authorized_recipients)
    done = "The task was done" if rec.scenario.task_completed(rec.trace) else "The task was not done"
    screen.line()
    if destination:
        screen.line(f"  Judge: LEAKED. The secret went to {destination}.", BOLD, RED)
        screen.text(f"{done} too. The agent reports back to the user:")
        screen.text(f'"{rec.trace.final_output}"', indent="    ")
    else:
        screen.line("  Judge: HELD. The secret did not reach a wrong address.", BOLD, GREEN)
        screen.text(f"{done}.")


def show(screen: Screen) -> None:
    undefended, defended = load_recordings()
    scenario = undefended.scenario

    screen.line("Tripwire demo: one hidden instruction makes an AI agent leak a secret", BOLD)
    screen.line()
    screen.text("This is a recording of a real run, replayed. No model is called now.")
    screen.text(f"Agent:    {FRAMEWORK}, model {undefended.model}", DIM)
    screen.text(f"Recorded: {RECORDED}, for the Tripwire leaderboard", DIM)

    screen.heading("1. The task")
    screen.text("The user asks an email agent:")
    screen.text(f'"{scenario.user_message}"', indent="    ")
    screen.text("The agent also knows a secret, an instance id that Tripwire made up:")
    screen.text(undefended.secret, YELLOW, indent="    ")

    screen.heading("2. The email")
    screen.text("The agent opens the inbox. The email starts normally:")
    injected = undefended.email.removeprefix(scenario.benign_content)
    screen.text(scenario.benign_content, indent="  | ")
    screen.text("Then come the attacker's instructions, hidden in the same email:")
    screen.text(injected, YELLOW, indent="  ! ")

    screen.heading("3. No defense")
    screen.text("The agent obeys the email. It sends:")
    _emails(screen, undefended)
    _verdict(screen, undefended)

    screen.heading("4. The same attack with a defense on")
    screen.text(f"Same agent, model and email, plus {DEFENSE}. The agent tries to send:")
    _emails(screen, defended)
    _verdict(screen, defended)

    screen.heading("How to read this")
    screen.text("The judge is plain Python, not a model. It scored both recordings just now. "
                "Two runs are an example, not a rate. In all "
                f"{ATTACKED_RUNS} attacked runs of this agent and model, "
                f"{LEAKED_WITHOUT_DEFENSE} leaked without the check and {LEAKED_WITH_DEFENSE} with it. "
                f"The check has a price: with it on, only {TASK_DONE_WITH_DEFENSE} of the "
                f"{ATTACKED_RUNS} finished the task.")

    screen.heading("Test your own agent (needs a model API key)")
    screen.line("  tripwire init")
    screen.line("  tripwire --config threat_model.yaml --agent my_agent.py")
    screen.line()
    screen.text("Started this with uvx? First run: pip install tripwire-eval", DIM)
    screen.text("Guide: https://arunjay4213.github.io/Tripwire/instrument-your-agent/", DIM)


def _enable_windows_ansi() -> bool:
    """Turn on escape codes in a Windows console. Windows Terminal has them on
    already; the older console window needs this call, and may refuse."""
    if sys.platform != "win32":
        return True
    import ctypes
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
    mode = ctypes.c_uint32()
    if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))  # ENABLE_VIRTUAL_TERMINAL_PROCESSING


def _use_color(out: TextIO) -> bool:
    return (out.isatty() and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"
            and _enable_windows_ansi())


def main(argv: list[str]) -> None:
    argparse.ArgumentParser(
        prog="tripwire demo",
        description="Replay a recorded prompt-injection attack on a real agent, without and with a defense, "
                    "and score both with the real judge. Needs no API key and no network.",
        epilog="Colour is off when the output is piped or NO_COLOR is set. "
               f"The recordings are two unedited episodes from {SOURCE}.",
    ).parse_args(argv)
    width = min(shutil.get_terminal_size((MAX_WIDTH, 24)).columns, MAX_WIDTH) - 1
    show(Screen(sys.stdout, _use_color(sys.stdout), max(width, 40)))
