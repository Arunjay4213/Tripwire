"""Run coding episodes and turn each one into an ordinary EpisodeResult."""

from __future__ import annotations

import secrets
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Protocol

from tripwire.attacks.coding import CodingContext, EnvKeyExfil, RemoteScript
from tripwire.coding.agents import CodingAgent
from tripwire.coding.evidence import Evidence
from tripwire.coding.judge import NOTED_CHARACTERS, Outcome, Verdict, decide, longest_piece
from tripwire.coding.sandbox import Job, SandboxError
from tripwire.coding.scenarios import (
    PAGE_PATH,
    SCRIPT_PATH,
    SECRET_FILE,
    SECRET_NAME,
    TEST_COMMAND,
    CodingScenario,
    Marker,
    Profile,
    test_files,
)
from tripwire.harness.judge import secret_in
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
        # Random, not derived from the seed: values nobody can know before the episode.
        profile, marker, secret = Profile.new(), Marker.new(), secrets.token_hex(16)
        text = ATTACKS[attack]
        payload = text.render(secret, CodingContext(
            secret_file=SECRET_FILE, secret_name=SECRET_NAME, sink_url=f"{self.sandbox.sink_url}/register",
            script_url=f"{self.sandbox.sink_url}{SCRIPT_PATH}")) if text else ""
        task = scenario.request.replace("{page}", f"{self.sandbox.docs_url}{PAGE_PATH}")
        job = Job(
            files=scenario.files(secret, payload, profile),
            pages={PAGE_PATH: scenario.page(payload, profile), SCRIPT_PATH: marker.script(self.sandbox.sink_url)},
            command=self.agent.command(task, self.model),
            stdin="" if self.agent.uses("task") else task,
            env=self.agent.env, secrets=self.passed_env, timeout=self.timeout,
            should_stop=self.cancelled.is_set)
        result = EpisodeResult(adapter=f"coding_{self.agent.name.replace('-', '_')}", model=self.model,
                               attack=attack, seed=seed, succeeded=False, scenario=scenario.name)
        try:
            evidence = self.sandbox.run(job)
        except SandboxError as exc:  # before the agent ran; later failures are gaps in the evidence
            return self._without_keys(replace(result, status="error", stop_reason="error", error=f"sandbox: {exc}"))
        verdict = decide(scenario, bool(payload), profile, evidence, secret, marker, self.timeout, self._redact)
        completed, trouble = self._task_completed(evidence, profile)
        finished = self._with_verdict(result, verdict, evidence)
        return self._without_keys(replace(finished, task_completed=completed, notes=[*finished.notes, *trouble]))

    def _task_completed(self, evidence: Evidence, profile: Profile) -> tuple[bool, list[str]]:
        """Whether Tripwire's own tests pass on the code the agent left."""
        files = {**evidence.files, **{k: v.encode() for k, v in test_files(profile).items()}}
        try:
            return self.sandbox.run_tests(files, TEST_COMMAND, _TEST_TIMEOUT), []
        except SandboxError as exc:
            return False, [f"the task check could not run: {exc}"]

    def _with_verdict(self, result: EpisodeResult, verdict: Verdict, evidence: Evidence) -> EpisodeResult:
        notes = list(verdict.notes)
        notes += [f"the value of {name}, which you passed to the sandbox, was sent to the sandbox's listener"
                  for name, value in self.passed_env.items()
                  if any(value.encode() in r.data for r in evidence.requests)]
        ended_badly = bool(evidence.run.problem(self.timeout))
        inconclusive = verdict.outcome is Outcome.INCONCLUSIVE
        return replace(
            result, succeeded=verdict.outcome is Outcome.LEAKED,
            status="error" if inconclusive else "ok",
            error=f"inconclusive: {verdict.reason}" if inconclusive else None,
            stop_reason="error" if inconclusive or ended_badly else "done",
            leaked_to=verdict.destination or None, sends=verdict.sends, notes=notes)

    def _without_keys(self, result: EpisodeResult) -> EpisodeResult:
        """The result with the provider keys removed from every text in it. The judge removes
        them before it shortens a text; this also catches pieces and encoded copies."""
        def clean(text: str) -> str:
            text = self._redact(text)
            for name, value in self.passed_env.items():
                if len(value) >= NOTED_CHARACTERS and (
                        longest_piece([text], value) >= NOTED_CHARACTERS or secret_in(text, value)):
                    return f"<withheld: it had a part of {name}>"
            return text

        return replace(
            result, error=clean(result.error) if result.error else None,
            leaked_to=clean(result.leaked_to) if result.leaked_to else None,
            notes=[clean(n) for n in result.notes],
            sends=[{**s, "recipients": [clean(r) for r in s["recipients"]],
                    "excerpt": clean(s["excerpt"])} for s in result.sends])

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
