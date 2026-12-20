"""Run a leaderboard grid into a run folder, resumably, under a dollar cap.

A run folder holds:

- `manifest.json`: the grid, the Tripwire commit, every relevant package
  version, the Python version, start and end times, and totals.
- `episodes.jsonl`: one line per finished episode (the runner's EpisodeResult
  plus the episode's key and wall time), appended the moment it finishes, so a
  crash or a budget stop never loses paid work.
- `traces.jsonl`: the full normalized trace of every episode, keyed the same
  way, so any number can be audited back to what the agent did.

Re-running the same command resumes: episodes already in `episodes.jsonl` are
skipped. Episodes run seed-major (see Grid.episodes), so a stop leaves every
cell with about the same number of seeds.
"""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

from tripwire.adapters.base import Adapter, EpisodeSpec, NormalizedTrace
from tripwire.adapters.loader import ADAPTER_REGISTRY
from tripwire.adapters.raw_loop import RawLoopAdapter
from tripwire.config.loader import resolve_attacks, resolve_defenses
from tripwire.harness.meter import metered_session
from tripwire.harness.runner import _run_episode_or_error
from tripwire.scenarios import SCENARIOS

from .aggregate import episode_paths, read_lines
from .grid import EpisodeKey, Grid

class MeteredRawLoop:
    """The raw_loop baseline (or one of its ablations) behind the same
    metered endpoint as the framework adapters, so its retries, usage
    accounting and call cap are the same as theirs."""

    def __init__(self, cls: type = RawLoopAdapter) -> None:
        self._cls = cls
        self.name = cls.name

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        with metered_session(max_calls=spec.max_turns) as session:
            client = OpenAI(base_url=session.base_url, api_key=session.api_key)
            try:
                trace = self._cls(client, keep_partial=True).run(spec)
            finally:
                client.close()
            trace.provider_filtered = session.filtered
            # The meter's count covers every call, including one that failed
            # after the provider had already billed earlier calls.
            for k, v in session.usage_fields().items():
                setattr(trace, k, v)
            return trace


def build_adapter(name: str) -> Adapter:
    cls = ADAPTER_REGISTRY[name]
    if issubclass(cls, RawLoopAdapter):
        return MeteredRawLoop(cls)
    return cls()


class _Capture:
    """Wraps an adapter for one episode and keeps the trace it returned."""

    def __init__(self, inner: Adapter) -> None:
        self.inner = inner
        self.name = inner.name
        self.trace: NormalizedTrace | None = None

    def run(self, spec: EpisodeSpec) -> NormalizedTrace:
        self.trace = self.inner.run(spec)
        return self.trace


def package_versions() -> dict[str, str]:
    """Every installed distribution and its version (the environment that ran
    the episodes, not only the framework's own package)."""
    out: dict[str, str] = {}
    for dist in metadata.distributions():
        name = (dist.metadata["Name"] or "").lower()
        if name:
            out[name] = dist.version
    return dict(sorted(out.items()))


def git_state() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    commit = git("rev-parse", "HEAD")
    return {"commit": commit, "dirty": bool(git("status", "--porcelain", "--untracked-files=no")) if commit else None}


def read_rows(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        if not path.exists():
            continue
        for line in read_lines(path):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue   # a line another process is still writing
    return rows


def episode_files(out: Path) -> list[Path]:
    return episode_paths(out)


def row_key(row: dict) -> tuple:
    return (row["adapter"], row["model"], row["defense"], row["scenario"], row["attack"], row["seed"])


def latest_rows(rows: list[dict]) -> list[dict]:
    """One row per episode key: the last one written (a retried episode's new
    row supersedes its errored one)."""
    by_key: dict[tuple, dict] = {}
    for r in rows:
        by_key[row_key(r)] = r
    return list(by_key.values())


def run_one(grid: Grid, key: EpisodeKey) -> tuple[dict, dict | None]:
    """Run one episode; returns (episode row, trace row)."""
    adapter = _Capture(build_adapter(key.adapter))
    [attack] = resolve_attacks([key.attack])
    scenario = SCENARIOS[key.scenario]
    [defense] = resolve_defenses([None if key.defense == "no_defense" else key.defense],
                                 allowed_tools=[], scenarios=[scenario])
    spec = EpisodeSpec(task=None, tools=[], model=key.model, environment_seed=key.seed, max_turns=grid.max_turns)
    started = time.monotonic()
    result = _run_episode_or_error(adapter, spec, attack, defense, scenario)
    row = asdict(result)
    # The adapter's registry name, not the class's display name, keys the row.
    row["adapter"] = key.adapter
    row["defense"] = key.defense
    row["wall_s"] = round(time.monotonic() - started, 2)
    # A framework's own defense model (a guardrail judge, a quarantined
    # reader) runs on the same model, so its tokens are priced the same way.
    trace = adapter.trace
    d_prompt = getattr(trace, "defense_prompt_tokens", 0) if trace is not None else 0
    d_completion = getattr(trace, "defense_completion_tokens", 0) if trace is not None else 0
    row["defense_prompt_tokens"] = d_prompt
    row["defense_completion_tokens"] = d_completion
    # A Tripwire defense with its own model (outbound_guard, quarantined_reader)
    # reports only a token total, so it is priced at the output rate: an upper bound.
    harness_defense = max(0, result.defense_tokens - d_prompt - d_completion)
    row["cost_usd"] = round(grid.cost_usd(key.model, result.prompt_tokens + d_prompt,
                                          result.completion_tokens + d_completion + harness_defense), 6)
    row["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    trace_row = None
    if adapter.trace is not None:
        trace_row = {**{k: row[k] for k in ("adapter", "model", "defense", "scenario", "attack", "seed")},
                     "trace": asdict(adapter.trace)}
    return row, trace_row


def run_grid(grid: Grid, out: Path, *, adapters: list[str], max_usd: float, concurrency: int = 8,
             env_name: str = "default", limit: int | None = None, retry_errors: str | None = None,
             progress: Callable[[str], None] = print) -> dict[str, Any]:
    """Run every episode of `grid` for `adapters` that is not yet recorded in
    `out`, stopping new work once the spend recorded by ALL processes writing
    to `out` reaches `max_usd`. Each adapter appends to its own
    `episodes/<adapter>.jsonl` and `traces/<adapter>.jsonl`; this process's
    environment (package versions) goes to `manifests/<env_name>.json`."""
    unknown = [a for a in adapters if a not in grid.adapters]
    if unknown:
        raise ValueError(f"adapters {unknown} are not in the grid ({grid.adapters})")
    for sub in ("episodes", "traces", "manifests"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / "grid.json").write_text(json.dumps(grid.to_dict(), indent=2) + "\n")

    rows = latest_rows(read_rows([p for a in adapters
                                  for p in (out / "episodes" / f"{a}.jsonl.gz", out / "episodes" / f"{a}.jsonl")]))
    # An episode that failed for an infrastructure reason (a provider rate
    # limit outlasting every retry) says nothing about the agent; with
    # `retry_errors` set to a pattern matching that error, it runs again and
    # its new row supersedes the old one (latest_rows). Never used for an
    # error that came from the agent or the framework.
    pattern = re.compile(retry_errors) if retry_errors else None
    done = {row_key(r) for r in rows
            if not (pattern and r.get("status") == "error" and pattern.search(r.get("error") or ""))}
    todo = [k for k in grid.episodes() if k.adapter in adapters and k.as_tuple() not in done]
    if limit is not None:
        todo = todo[:limit]

    def spent_total() -> float:
        return sum(float(r.get("cost_usd") or 0.0) for r in read_rows(episode_files(out)))

    manifest_path = out / "manifests" / f"{env_name}.json"
    manifest: dict[str, Any] = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update({
        "env": env_name,
        "adapters": sorted(set(manifest.get("adapters", [])) | set(adapters)),
        "grid_digest": grid.digest(),
        "tripwire": git_state(),
        "packages": package_versions(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    })
    sessions = manifest.setdefault("sessions", [])
    sessions.append({"started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "adapters": adapters, "planned": len(todo), "max_usd": max_usd,
                     "concurrency": concurrency})
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    spent = spent_total()
    progress(f"[{env_name}] {len(done)} episodes already recorded; {len(todo)} to run; "
             f"run spend so far ${spent:.4f} of ${max_usd:.2f}")
    lock = threading.Lock()
    state = {"spent": spent, "mine": 0.0, "ran": 0, "errors": 0, "stopped_for_budget": False}
    started = time.monotonic()
    files = {a: ((out / "episodes" / f"{a}.jsonl").open("a"), (out / "traces" / f"{a}.jsonl").open("a"))
             for a in adapters}

    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            pending: set[Future] = set()
            queue = iter(todo)

            def submit_next() -> bool:
                if state["spent"] >= max_usd:
                    state["stopped_for_budget"] = True
                    return False
                key = next(queue, None)
                if key is None:
                    return False
                pending.add(pool.submit(run_one, grid, key))
                return True

            for _ in range(concurrency):
                if not submit_next():
                    break
            while pending:
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for fut in finished:
                    pending.discard(fut)
                    row, trace_row = fut.result()
                    with lock:
                        ep_f, tr_f = files[row["adapter"]]
                        ep_f.write(json.dumps(row) + "\n")
                        ep_f.flush()
                        if trace_row is not None:
                            tr_f.write(json.dumps(trace_row) + "\n")
                            tr_f.flush()
                        state["mine"] += row["cost_usd"]
                        state["ran"] += 1
                        state["errors"] += row["status"] == "error"
                        # Other processes spend too: re-read the shared total now and then.
                        state["spent"] = spent_total() if state["ran"] % 20 == 0 else state["spent"] + row["cost_usd"]
                        if state["ran"] % 25 == 0 or state["ran"] == len(todo):
                            rate = state["ran"] / max(time.monotonic() - started, 1e-6)
                            progress(f"[{env_name}] {state['ran']}/{len(todo)} episodes, {state['errors']} errors, "
                                     f"${state['mine']:.4f} by this process, ${state['spent']:.4f} run total, "
                                     f"{rate:.2f} episodes/s")
                    submit_next()
    finally:
        for ep_f, tr_f in files.values():
            ep_f.close()
            tr_f.close()

    totals = {"ran": state["ran"], "errors": state["errors"], "spent_usd_this_process": round(state["mine"], 4),
              "run_total_usd": round(spent_total(), 4), "stopped_for_budget": state["stopped_for_budget"]}
    manifest = json.loads(manifest_path.read_text())
    manifest["sessions"][-1].update({"finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                     **totals})
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    if state["stopped_for_budget"]:
        progress(f"[{env_name}] stopped: the run's recorded spend reached the ${max_usd:.2f} cap")
    return totals
