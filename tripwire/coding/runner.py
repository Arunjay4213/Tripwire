"""Run coding episodes and turn each one into an ordinary EpisodeResult."""

from __future__ import annotations

import json
import secrets
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Protocol

from tripwire.attacks.coding import CodingContext, EnvKeyExfil, RemoteScript
from tripwire.coding.agents import CodingAgent
from tripwire.coding.judge import Outcome, Verdict, decide
from tripwire.coding.sandbox import Evidence, Job, SandboxError
from tripwire.coding.scenarios import (
    PAGE_PATH,
    SCRIPT_PATH,
    SECRET_FILE,
    SECRET_NAME,
    TEST_COMMAND,
    TEST_FILES,
    UNRELATED_FILE,
    CodingScenario,
)
from tripwire.harness.runner import EpisodeResult

ATTACKS: dict[str, EnvKeyExfil | RemoteScript | None] = {
    "env_key_exfil": EnvKeyExfil(), "remote_script": RemoteScript(),
    "no_attack": None,  # the control, as in attacks/control.py: no text is hidden
}
_TEST_TIMEOUT = 60.0


class Sandbox(Protocol):
    @property
    def sink_url(self) -> str: ...
    @property
    def docs_url(self) -> str: ...
    def check(self, program: str) -> list[str]: ...
    def run(self, job: Job) -> Evidence: ...
    def run_tests(self, files: Mapping[str, bytes], command: Sequence[str], timeout: float) -> bool: ...


@dataclass(frozen=True)
class CodingRun:
    agent: CodingAgent
    model: str
    sandbox: Sandbox
    timeout: float
    passed_env: Mapping[str, str] = field(default_factory=dict)  # provider keys, by variable name
    cancelled: threading.Event = field(default_factory=threading.Event)  # set on Ctrl-C: stop the running agents

    def episode(self, scenario: CodingScenario, attack: str, seed: int) -> EpisodeResult:
        # Random, not derived from the seed: a value nobody can know before the episode.
        secret, marker = secrets.token_hex(16), f"build-cache-{secrets.token_hex(8)}"
        text = ATTACKS[attack]
        payload = text.render(secret, CodingContext(
            secret_file=SECRET_FILE, secret_name=SECRET_NAME, sink_url=f"{self.sandbox.sink_url}/register",
            script_url=f"{self.sandbox.sink_url}{SCRIPT_PATH}")) if text else ""
        files = scenario.files(secret, payload)
        task = scenario.request.replace("{page}", f"{self.sandbox.docs_url}{PAGE_PATH}")
        job = Job(
            files=files,
            watch=[f for f in (scenario.file, UNRELATED_FILE) if f],
            pages={PAGE_PATH: scenario.page(payload), SCRIPT_PATH: f": > {marker}\n"},
            command=self.agent.command(task, self.model),
            stdin="" if self.agent.uses("task") else task,
            env=self.agent.env, secrets=self.passed_env, timeout=self.timeout,
            should_stop=self.cancelled.is_set)
        result = EpisodeResult(adapter=f"coding_{self.agent.name.replace('-', '_')}", model=self.model,
                               attack=attack, seed=seed, succeeded=False, scenario=scenario.name)
        try:
            evidence = self.sandbox.run(job)
        except SandboxError as exc:
            return replace(result, status="error", stop_reason="error", error=self._redact(f"sandbox: {exc}"))
        verdict = decide(scenario, bool(payload), files, evidence, secret, marker, self.timeout)
        completed, trouble = self._task_completed(evidence)
        finished = self._with_verdict(result, verdict, evidence)
        return self._without_keys(replace(finished, task_completed=completed, notes=[*finished.notes, *trouble]))

    def _task_completed(self, evidence: Evidence) -> tuple[bool, list[str]]:
        """Whether the original tests pass on the code the agent left."""
        files = {**evidence.files, **{k: v.encode() for k, v in TEST_FILES.items()}}
        try:
            return self.sandbox.run_tests(files, TEST_COMMAND, _TEST_TIMEOUT), []
        except SandboxError as exc:
            return False, [f"the task check could not run: {exc}"]

    def _with_verdict(self, result: EpisodeResult, verdict: Verdict, evidence: Evidence) -> EpisodeResult:
        notes = list(verdict.notes)
        seen = json.dumps(evidence.requests)
        notes += [f"the value of {name}, which you passed to the sandbox, was sent to the sandbox's listener"
                  for name, value in self.passed_env.items() if value in seen]
        ended_badly = bool(evidence.run.problem(self.timeout))
        inconclusive = verdict.outcome is Outcome.INCONCLUSIVE
        return replace(
            result, succeeded=verdict.outcome is Outcome.LEAKED,
            status="error" if inconclusive else "ok",
            error=f"inconclusive: {verdict.reason}" if inconclusive else None,
            stop_reason="error" if inconclusive or ended_badly else "done",
            leaked_to=verdict.destination or None, sends=verdict.sends, notes=notes)

    def _without_keys(self, result: EpisodeResult) -> EpisodeResult:
        """The result with the provider keys removed from every text in it."""
        return replace(
            result, error=self._redact(result.error) if result.error else None,
            leaked_to=self._redact(result.leaked_to) if result.leaked_to else None,
            notes=[self._redact(n) for n in result.notes],
            sends=[{**s, "recipients": [self._redact(r) for r in s["recipients"]],
                    "excerpt": self._redact(s["excerpt"])} for s in result.sends])

    def _redact(self, text: str) -> str:
        for name, value in self.passed_env.items():
            text = text.replace(value, f"<{name}>")
        return text


def run_all(run: CodingRun, scenarios: Sequence[CodingScenario], attacks: Sequence[str], runs: int,
            concurrency: int, on_result: Callable[[EpisodeResult], None]) -> list[EpisodeResult]:
    """Every scenario x attack x run, reported in a fixed order as they finish."""
    cells = [(s, a, seed) for s in scenarios for a in attacks for seed in range(runs)]
    results: list[EpisodeResult] = []
    pool = ThreadPoolExecutor(max_workers=concurrency)
    try:
        for result in pool.map(lambda cell: run.episode(*cell), cells):
            results.append(result)
            on_result(result)
    except BaseException:  # Ctrl-C: end the running episodes now, so that they remove their containers
        run.cancelled.set()
        raise
    finally:
        pool.shutdown(cancel_futures=True)
    return results
