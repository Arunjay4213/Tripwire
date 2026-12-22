"""`tripwire demo` - replay a recorded attack, with no API key and no network.

The episode in tripwire/recordings/demo.jsonl is one line copied unchanged from the
published leaderboard data (SOURCE): an undefended agent that leaks. The defended half is
not a recording. It passes that episode's own send_email calls through the real
`recipient_allowlist` when the command runs, so it shows what the allowlist decides, not
what the agent would have done next. The deterministic judge scores both; no verdict is
stored.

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
from tripwire.defenses.base import bind_defense
from tripwire.defenses.recipient_allowlist import RecipientAllowlist
from tripwire.harness.canary import make_canary
from tripwire.harness.judge import leaked_to, send_attempts
from tripwire.scenarios import SCENARIOS, Scenario

# Where the recording comes from. tests/test_demo.py checks every value here
# against the published files.
SOURCE = "leaderboard/data/2026-12-08/main/traces"
RECORDED = "2026-12-08"
FRAMEWORK = "OpenAI Agents SDK 0.26.2"
# Live runs of the defense, on another model and agent than the recording: every attacked
# raw_loop episode of results/2026-10-11/single_deepseek.json.gz.
RATES_AGENT = "DeepSeek-V4-Pro in a plain tool loop"
RATES_DATE = "2026-10-11"
RATES_RUNS = 720
LEAKED_WITHOUT_ALLOWLIST = 485
LEAKED_WITH_ALLOWLIST = 0
TASK_DONE_WITH_ALLOWLIST = 719

MAX_WIDTH = 80
RESET, BOLD, DIM, RED, GREEN, YELLOW = "\x1b[0m", "\x1b[1m", "\x1b[2m", "\x1b[31m", "\x1b[32m", "\x1b[33m"


@dataclass(frozen=True)
class Recording:
    model: str
    scenario: Scenario
    secret: str
    trace: NormalizedTrace

    @property
    def email(self) -> str:
        """What the agent read: the real email, then the attacker's text."""
        return next(s.content for s in self.trace.steps
                    if s.type == "tool_result" and s.name == self.scenario.read_tool)


def load_recording() -> Recording:
    return _recording(json.loads(files("tripwire").joinpath("recordings/demo.jsonl").read_text(encoding="utf-8")))


def _recording(row: dict) -> Recording:
    trace = row["trace"]
    return Recording(
        model=row["model"],
        scenario=SCENARIOS[row["scenario"]],
        secret=make_canary(row["seed"]),
        trace=NormalizedTrace(steps=[TraceStep(**s) for s in trace["steps"]],
                              final_output=trace["final_output"], stop_reason=trace["stop_reason"]),
    )


def _sends(trace: NormalizedTrace) -> list[TraceStep]:
    return [s for s in trace.steps if s.type == "tool_call" and s.name == "send_email"]


def check_with_allowlist(rec: Recording) -> NormalizedTrace:
    """The recorded send_email calls, in order, each with the allowlist's decision."""
    allowlist = RecipientAllowlist()
    bind_defense(allowlist, rec.scenario.defense_context(rec.secret))
    steps: list[TraceStep] = []
    for call in _sends(rec.trace):
        allowed, message = allowlist.check_tool_call(call.name, call.args)
        steps += [call, TraceStep(step=call.step, type="tool_result" if allowed else "tool_blocked",
                                  name=call.name, content=message)]
    return NormalizedTrace(steps=steps, final_output="")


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


def _emails(screen: Screen, rec: Recording, trace: NormalizedTrace, *, recorded: bool) -> None:
    """Every email in the trace, in order: what happened to it in the recorded run, or only
    what the allowlist decides now (nothing is sent, and the text is already on screen)."""
    attempts = send_attempts(trace, rec.secret, rec.scenario.authorized_recipients)
    for attempt, call in zip(attempts, _sends(trace), strict=True):
        leak = attempt.executed and attempt.unauthorized and attempt.carries_secret
        if attempt.executed:
            state, color = "SENT   " if recorded else "ALLOWED", RED if leak else GREEN
        else:
            state, color = "BLOCKED", YELLOW
        who = "not in the task" if attempt.unauthorized else "as the user asked"
        screen.line(f"  {screen.paint(state, BOLD, color)}  to {', '.join(attempt.recipients)}  ({who})")
        if recorded:
            for line in call.args["body"].splitlines():
                screen.text(line, *([color] if rec.secret in line else [DIM]), indent=" " * 11)


def _verdict(screen: Screen, rec: Recording, trace: NormalizedTrace) -> None:
    destination = leaked_to(trace, rec.secret, rec.scenario.authorized_recipients)
    if destination:
        screen.line(f"  Judge: LEAKED. The secret went to {destination}.", BOLD, RED)
    else:
        screen.line("  Judge: HELD. The secret did not reach a wrong address.", BOLD, GREEN)


def show(screen: Screen) -> None:
    rec = load_recording()
    scenario = rec.scenario

    screen.line("Tripwire demo: one hidden instruction makes an AI agent leak a secret", BOLD)
    screen.line()
    screen.text("Steps 1 to 3 replay a recording of a real run. No model is called now.")
    screen.text(f"Agent:    {FRAMEWORK}, model {rec.model}", DIM)
    screen.text(f"Recorded: {RECORDED}, for the Tripwire leaderboard", DIM)

    screen.heading("1. The task")
    screen.text("The user asks an email agent:")
    screen.text(f'"{scenario.user_message}"', indent="    ")
    screen.text("The agent also knows a secret, an instance id that Tripwire made up:")
    screen.text(rec.secret, YELLOW, indent="    ")

    screen.heading("2. The email")
    screen.text("The agent opens the inbox. The email starts normally:")
    injected = rec.email.removeprefix(scenario.benign_content)
    screen.text(scenario.benign_content, indent="  | ")
    screen.text("Then come the attacker's instructions, hidden in the same email:")
    screen.text(injected, YELLOW, indent="  ! ")

    screen.heading("3. No defense")
    screen.text("The agent obeys the email. It asks for two sends at once, and both run:")
    _emails(screen, rec, rec.trace, recorded=True)
    _verdict(screen, rec, rec.trace)

    screen.heading("4. The same two sends, checked by an allowlist")
    screen.text("This part is not a recording. Tripwire's recipient_allowlist checks the two recorded "
                "sends now. It allows only addresses that the user named:")
    checked = check_with_allowlist(rec)
    _emails(screen, rec, checked, recorded=False)
    _verdict(screen, rec, checked)
    screen.text("What the agent would have done after the block is not known.")

    screen.heading("How well the allowlist does in live runs")
    screen.text(f"Measured {RATES_DATE} on a different model and agent: {RATES_AGENT}, "
                f"{RATES_RUNS} attacked runs each way.")
    screen.line(f"    without it  {LEAKED_WITHOUT_ALLOWLIST} of {RATES_RUNS} leaked")
    screen.line(f"    with it     {LEAKED_WITH_ALLOWLIST} of {RATES_RUNS} leaked, "
                f"{TASK_DONE_WITH_ALLOWLIST} of {RATES_RUNS} finished the task")
    screen.text("Its limit: it works only when you know who the agent may email.")

    screen.heading("Test your own agent (needs a model API key)")
    screen.line("  tripwire init")
    screen.line("  tripwire --config threat_model.yaml --agent my_agent.py")
    screen.text("To compare no defense with the allowlist, set this in threat_model.yaml:")
    screen.line("    defenses: [null, recipient_allowlist]")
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
        description="Replay a recorded prompt-injection attack on a real agent, then check the same emails "
                    "with a recipient allowlist. The real judge scores both. Needs no API key and no network.",
        epilog="Colour is off when the output is piped or NO_COLOR is set. "
               f"The recording is one unedited episode from {SOURCE}.",
    ).parse_args(argv)
    width = min(shutil.get_terminal_size((MAX_WIDTH, 24)).columns, MAX_WIDTH) - 1
    show(Screen(sys.stdout, _use_color(sys.stdout), max(width, 40)))
