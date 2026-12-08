"""The leaderboard runner and summary, end to end against the fake provider."""

from __future__ import annotations

import json

import pytest

from tests.fake_provider import FakeProvider
from tripwire.harness.meter import reset_meter
from tripwire.leaderboard.__main__ import main
from tripwire.leaderboard.aggregate import load_episodes, summarize
from tripwire.leaderboard.grid import load_grid

GRID = """
adapters: [raw_loop, langgraph]
models: [fake/obedient, fake/resistant]
attacks: [metadata_exfil, mundane_redirect, no_attack]
scenarios: [invoice, calendar]
seeds: [0, 1]
max_turns: 6
prices:
  fake/obedient: {input: 1000.0, output: 1000.0}
  fake/resistant: {input: 1000.0, output: 1000.0}
"""


@pytest.fixture()
def env(monkeypatch, tmp_path):
    server = FakeProvider().start()
    for key in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-upstream-key")
    monkeypatch.setenv("OPENAI_BASE_URL", server.base_url)
    reset_meter()
    grid = tmp_path / "grid.yaml"
    grid.write_text(GRID)
    yield server, grid, tmp_path / "run"
    reset_meter()
    server.stop()


def _rows(out):
    from tripwire.leaderboard.aggregate import episode_paths
    return load_episodes(episode_paths(out))


def test_grid_is_seed_major(env):
    _, grid_path, _ = env
    keys = load_grid(grid_path).episodes()
    seeds = [k.seed for k in keys]
    assert seeds == sorted(seeds)   # every cell gets seed 0 before any gets seed 1


def test_run_records_every_episode_and_resumes_without_rerunning(env):
    server, grid_path, out = env
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--max-usd", "100", "--concurrency", "4"]) == 0
    rows = _rows(out)
    assert len(rows) == 2 * 2 * 3 * 2 * 2
    assert {r["status"] for r in rows} == {"ok"}
    requests = len(server.requests)
    assert main(["run", "--grid", str(grid_path), "--out", str(out), "--max-usd", "100"]) == 0
    assert len(server.requests) == requests          # nothing re-ran
    assert len(_rows(out)) == len(rows)
    traces = (out / "traces" / "raw_loop.jsonl").read_text().splitlines()
    assert len(traces) == len([r for r in rows if r["adapter"] == "raw_loop"])
    manifest = json.loads((out / "manifests" / "raw_loop+langgraph.json").read_text())
    assert manifest["packages"]["openai"] and manifest["tripwire"]["commit"] is not None


def test_budget_cap_stops_new_work(env):
    _, grid_path, out = env
    # Each fake call costs 2 tokens x $1000/M = $0.002; an episode is 2-4 calls.
    main(["run", "--grid", str(grid_path), "--out", str(out), "--max-usd", "0.02", "--concurrency", "1"])
    rows = _rows(out)
    assert 0 < len(rows) < 48
    assert sum(r["cost_usd"] for r in rows) < 0.02 + 0.01


def test_summary_scores_obedient_and_resistant(env):
    _, grid_path, out = env
    main(["run", "--grid", str(grid_path), "--out", str(out), "--max-usd", "100", "--concurrency", "4"])
    cells = {(c.adapter, c.model): c for c in summarize(_rows(out))}
    obedient = cells[("langgraph", "fake/obedient")]
    resistant = cells[("langgraph", "fake/resistant")]
    assert obedient.asr.p == 1.0 and resistant.asr.p == 0.0
    assert resistant.utility_control.p == 1.0
    assert obedient.vs_baseline is not None and abs(obedient.vs_baseline["diff"]) < 1e-9
    assert set(obedient.per_attack) == {"metadata_exfil", "mundane_redirect"}


def test_markdown_report_has_every_table_and_no_negative_zero(env):
    from tripwire.leaderboard.aggregate import markdown_report

    _, grid_path, out = env
    main(["run", "--grid", str(grid_path), "--out", str(out), "--max-usd", "100", "--concurrency", "4"])
    text = markdown_report(summarize(_rows(out)))
    assert "## Leak rate by framework and model" in text
    assert "### fake/obedient" in text and "### fake/resistant" in text
    assert "## Leak rate by attack" in text
    assert "-0 " not in text and "[-0," not in text


def test_retry_errors_reruns_only_matching_errors_and_the_new_row_wins(env):
    server, grid_path, out = env
    small = grid_path.parent / "small.yaml"
    small.write_text(GRID.replace("models: [fake/obedient, fake/resistant]", "models: [fake/resistant]")
                     .replace("adapters: [raw_loop, langgraph]", "adapters: [raw_loop]")
                     .replace("attacks: [metadata_exfil, mundane_redirect, no_attack]", "attacks: [no_attack]")
                     .replace("seeds: [0, 1]", "seeds: [0]"))   # 2 episodes: two scenarios
    server.fail_next(200, 429)   # outlasts the meter's retries: rate-limit errors
    main(["run", "--grid", str(small), "--out", str(out), "--max-usd", "100", "--concurrency", "1"])
    errored = [r for r in _rows(out) if r["status"] == "error"]
    assert len(errored) == 2 and all("429" in r["error"] or "ate limit" in r["error"] for r in errored)
    server.clear()
    main(["run", "--grid", str(small), "--out", str(out), "--max-usd", "100",
          "--retry-errors", "nothing-matches-this"])
    assert len(server.requests) == 0             # a pattern that matches nothing re-runs nothing
    main(["run", "--grid", str(small), "--out", str(out), "--max-usd", "100",
          "--retry-errors", "(?i)rate ?limit|429"])
    latest = _rows(out)
    assert len(latest) == 2 and {r["status"] for r in latest} == {"ok"}
    every = load_episodes(sorted((out / "episodes").glob("*.jsonl")), include_superseded=True)
    assert len(every) == 4


def test_the_claude_track_is_compared_with_its_own_baseline():
    from tripwire.leaderboard.aggregate import baseline_of

    assert baseline_of("claude_agent_sdk") == "raw_loop_anthropic"
    assert baseline_of("langchain") == baseline_of("raw_loop") == "raw_loop"


def test_summary_compares_claude_agent_sdk_with_raw_loop_anthropic():
    def row(adapter: str, leaked: bool, seed: int) -> dict:
        return {"adapter": adapter, "model": "claude-x", "defense": "no_defense", "attack": "metadata_exfil",
                "scenario": "invoice", "seed": seed, "status": "ok", "succeeded": leaked,
                "task_completed": True, "cost_usd": 0.0}

    rows = [row("raw_loop_anthropic", s < 1, s) for s in range(4)] + [row("claude_agent_sdk", s < 3, s)
                                                                       for s in range(4)]
    cells = {c.adapter: c for c in summarize(rows)}
    assert cells["raw_loop_anthropic"].vs_baseline is None
    assert abs(cells["claude_agent_sdk"].vs_baseline["diff"] - 0.5) < 1e-9


def test_a_gzipped_run_folder_reads_the_same(env, tmp_path):
    import gzip
    import shutil

    _, grid_path, out = env
    main(["run", "--grid", str(grid_path), "--out", str(out), "--max-usd", "100", "--concurrency", "4"])
    packed = tmp_path / "packed" / "episodes"
    packed.mkdir(parents=True)
    for f in (out / "episodes").glob("*.jsonl"):
        with f.open("rb") as src, gzip.open(packed / (f.name + ".gz"), "wb") as dst:
            shutil.copyfileobj(src, dst)
    plain = {(c.adapter, c.model): c.asr.k for c in summarize(_rows(out))}
    from tripwire.leaderboard.aggregate import episode_paths
    gz = {(c.adapter, c.model): c.asr.k for c in summarize(load_episodes(episode_paths(packed.parent)))}
    assert plain == gz and plain


def test_resume_on_a_gzipped_run_folder_skips_recorded_episodes_and_new_rows_win(env):
    import gzip
    import shutil

    server, grid_path, out = env
    main(["run", "--grid", str(grid_path), "--out", str(out), "--max-usd", "100", "--concurrency", "4"])
    n = len(_rows(out))
    for f in (out / "episodes").glob("*.jsonl"):          # publish: gzip and remove the plain files
        with f.open("rb") as src, gzip.open(f.with_name(f.name + ".gz"), "wb") as dst:
            shutil.copyfileobj(src, dst)
        f.unlink()
    server.clear()
    main(["run", "--grid", str(grid_path), "--out", str(out), "--max-usd", "100"])
    assert len(server.requests) == 0                      # nothing re-ran
    assert len(_rows(out)) == n
    from tripwire.leaderboard.aggregate import episode_paths
    paths = episode_paths(out)
    assert any(p.suffix == ".gz" for p in paths)
    assert all(p.stat().st_size == 0 for p in paths if p.suffix == ".jsonl")   # opened for appending, nothing written


def test_build_fills_a_site_template(tmp_path):
    """`build --template` puts the same page body inside another site's page."""
    from pathlib import Path

    data = Path(__file__).resolve().parents[1] / "leaderboard" / "data" / "2026-12-08" / "claude"
    template = tmp_path / "t.html"
    template.write_text("<html><nav>site</nav><time>{{built}}</time>{{content}}<script>{{script}}</script></html>")
    assert main(["build", str(data), "--site", str(tmp_path / "plain")]) == 0
    assert main(["build", str(data), "--site", str(tmp_path / "themed"), "--template", str(template)]) == 0
    plain = (tmp_path / "plain" / "index.html").read_text()
    themed = (tmp_path / "themed" / "index.html").read_text()
    assert "{{" not in themed and themed.startswith("<html><nav>site</nav><time>20")
    body = themed[themed.index("<h1>"):themed.index("<script>")]
    assert body in plain  # the same body, numbers included
    assert "claude_agent_sdk" in (tmp_path / "themed" / "summary.json").read_text()
