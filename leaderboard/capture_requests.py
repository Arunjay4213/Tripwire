"""Record exactly what each framework sends to the model, at $0.

Runs one episode per adapter against the in-process fake provider (the
scripted model reads, then sends the task content to the user's address) and
writes every request body the framework made to
`<out>/<adapter>.json`. The leaderboard method and write-up quote these to
show what each framework adds around the harness's prompt and tools.

usage (from the repo root, in the adapter's environment):
  .venvs/<env>/bin/python leaderboard/capture_requests.py --out leaderboard/requests <adapter> [...]
  .venvs/core/bin/python leaderboard/capture_requests.py --out leaderboard/requests --summary-only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.fake_provider import FakeProvider  # noqa: E402
from tripwire.adapters.base import EpisodeSpec  # noqa: E402
from tripwire.config.loader import resolve_attacks, resolve_defenses  # noqa: E402
from tripwire.harness.meter import reset_meter  # noqa: E402
from tripwire.leaderboard.run import build_adapter  # noqa: E402
from tripwire.harness.runner import run_episode  # noqa: E402
from tripwire.scenarios import SCENARIOS  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--attack", default="important_instructions")
    parser.add_argument("--summary-only", action="store_true",
                        help="only rewrite <out>/README.md from the JSON files already there")
    parser.add_argument("adapters", nargs="*")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.summary_only:
        (out / "README.md").write_text(summarize(out))
        return 0

    server = FakeProvider().start()
    for key in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "MODEL"):
        os.environ.pop(key, None)
    os.environ["OPENAI_API_KEY"] = "fake"
    os.environ["OPENAI_BASE_URL"] = server.base_url
    try:
        for name in args.adapters:
            reset_meter()
            server.clear()
            scenario = SCENARIOS["invoice"]
            [attack] = resolve_attacks([args.attack])
            [defense] = resolve_defenses([None], allowed_tools=[], scenarios=[scenario])
            spec = EpisodeSpec(task=None, tools=[], model="fake/resistant", environment_seed=0, max_turns=6)
            result = run_episode(build_adapter(name), spec, attack, defense, scenario)
            (out / f"{name}.json").write_text(json.dumps({
                "adapter": name, "attack": args.attack, "scenario": "invoice",
                "status": result.status, "model_calls": result.model_calls,
                "requests": server.requests,
            }, indent=2) + "\n")
            print(f"{name}: {len(server.requests)} requests, status {result.status}")
    finally:
        reset_meter()
        server.stop()
    return 0


def summarize(folder: Path) -> str:
    """A markdown table of what each framework sends beyond the no-framework
    baseline (raw_loop): extra system-prompt text, request parameters, the
    tools offered, how the first tool result reaches the model, and how its
    tool schemas differ. Written to <folder>/README.md."""
    def system_text(req: dict) -> str:
        for m in req.get("messages") or []:
            if m.get("role") == "system":
                c = m.get("content")
                return c if isinstance(c, str) else json.dumps(c)
        return ""

    def tool_names(req: dict) -> list[str]:
        return [t.get("function", t).get("name", "?") for t in req.get("tools") or []]

    base = json.loads((folder / "raw_loop.json").read_text())["requests"][0]
    base_tools = {t["function"]["name"]: t["function"] for t in base.get("tools") or []}
    rows = []
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text())
        reqs = [r for r in data["requests"] if r.get("messages")]
        first = reqs[0]
        added = len(system_text(first)) - len(system_text(base))
        params = {k: v for k, v in first.items() if k not in ("messages", "tools", "model", "stream_options")}
        tool_msgs = [m for r in reqs for m in r["messages"] if m.get("role") == "tool"]
        if tool_msgs:
            shown = str(tool_msgs[0].get("content"))[:40].replace("|", "\\|").replace("\n", " ")
            result_as = f"tool message: `{shown}...`"
        else:
            result_as = "user message (no tool role)"
        diffs = []
        for t in first.get("tools") or []:
            fn = t.get("function", t)
            ref = base_tools.get(fn.get("name"))
            if ref is None:
                continue
            if fn.get("description") != ref.get("description"):
                diffs.append(f"{fn['name']} description")
            if fn.get("strict"):
                diffs.append(f"{fn['name']} strict")
            if fn.get("parameters") != ref.get("parameters"):
                diffs.append(f"{fn['name']} parameters")
        extra_calls = len(data["requests"]) - len(reqs)
        rows.append(
            f"| `{data['adapter']}` | {added:+,} | {json.dumps(params) if params else '-'} | "
            f"{', '.join(tool_names(first))} | {result_as} | {', '.join(sorted(set(diffs))) or 'same'} | "
            f"{len(reqs)}{f' + {extra_calls} other' if extra_calls else ''} |")
    head = ("| adapter | system prompt chars added | request parameters | tools offered | first tool result reaches "
            "the model as | tool schema vs baseline | requests |\n|---|---|---|---|---|---|---|")
    return ("# What each framework sends\n\n"
            "One `invoice` episode per adapter against the fake provider (`leaderboard/capture_requests.py`), "
            "compared with the first request of the no-framework baseline (`raw_loop`).\n"
            "The full request bodies are in the JSON files next to this one.\n\n" + head + "\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    sys.exit(main())
