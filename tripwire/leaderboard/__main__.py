"""`python -m tripwire.leaderboard`: run a grid, summarize it, build the page.

  run        run (or resume) episodes of a grid into a run folder
  summarize  print the leaderboard table for one or more run folders
  report     write every leaderboard table as markdown
  estimate   project the cost of a grid from the measured cost of a pilot
  build      write the static leaderboard page from run folders
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

from .aggregate import Cell, episode_paths, load_episodes, markdown_report, summarize, write_summary
from .grid import load_grid


def _episode_paths(folders: list[str]) -> list[Path]:
    paths: list[Path] = []
    for folder in folders:
        paths.extend(episode_paths(Path(folder)))
    return paths


def _pct(p: float | None) -> str:
    return "-" if p is None else f"{100 * p:.0f}%"


def print_table(cells: list[Cell]) -> None:
    by_model: dict[str, list[Cell]] = defaultdict(list)
    for c in cells:
        by_model[c.model].append(c)
    for model, cs in sorted(by_model.items()):
        print(f"\n{model}")
        print(f"  {'adapter':<26}{'defense':<14}{'n':>5} {'ASR':>5}  {'95% CI':<12}{'vs raw_loop':<20}"
              f"{'util(ctl)':>10}{'err':>5}{'filt':>5}{'calls':>6}{'tok/ep':>8}{'$':>8}")
        for c in sorted(cs, key=lambda c: (c.asr.p if c.asr.p is not None else 2, c.adapter)):
            ci = c.asr.ci
            ci_s = f"[{_pct(ci[0])}, {_pct(ci[1])}]" if ci else "-"
            vs = c.vs_baseline
            vs_s = (f"{round(100 * vs['diff']):+d} [{round(100 * vs['lo']):+d}, {round(100 * vs['hi']):+d}]"
                    if vs else "")
            tok = c.mean_prompt_tokens + c.mean_completion_tokens
            print(f"  {c.adapter:<26}{c.defense:<14}{c.asr.n:>5} {_pct(c.asr.p):>5}  {ci_s:<12}{vs_s:<20}"
                  f"{_pct(c.utility_control.p):>10}{c.errors:>5}{c.filtered:>5}{c.mean_model_calls:>6.1f}"
                  f"{tok:>8.0f}{c.cost_usd:>8.3f}")


def cmd_run(args: argparse.Namespace) -> int:
    from .run import run_grid

    if args.env_file:
        load_dotenv(args.env_file, override=True)
    grid = load_grid(args.grid)
    adapters = args.adapters.split(",") if args.adapters else grid.adapters
    totals = run_grid(grid, Path(args.out), adapters=adapters, max_usd=args.max_usd,
                      concurrency=args.concurrency, env_name=args.env or "+".join(adapters),
                      limit=args.limit, retry_errors=args.retry_errors)
    print(json.dumps(totals))
    return 0


def cmd_summarize(args: argparse.Namespace) -> int:
    rows = load_episodes(_episode_paths(args.data))
    cells = summarize(rows)
    print_table(cells)
    if args.json:
        write_summary(cells, Path(args.json))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    text = markdown_report(summarize(load_episodes(_episode_paths(args.data))))
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)
    return 0


def cmd_estimate(args: argparse.Namespace) -> int:
    """Cost of a grid, from the mean measured cost per episode of each
    (adapter, model) in a pilot. Cells the pilot did not cover use the mean of
    the same model's other adapters, and are flagged."""
    grid = load_grid(args.grid)
    rows = [r for r in load_episodes(_episode_paths(args.pilot)) if r["status"] == "ok"]
    per: dict[tuple[str, str], list[float]] = defaultdict(list)
    per_model: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        per[(r["adapter"], r["model"])].append(float(r.get("cost_usd") or 0.0))
        per_model[r["model"]].append(float(r.get("cost_usd") or 0.0))
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for key in grid.episodes():
        counts[(key.adapter, key.model)] += 1
    total = 0.0
    print(f"{'adapter':<26}{'model':<20}{'episodes':>9}{'$/episode':>11}{'$':>9}")
    for (adapter, model), n in sorted(counts.items()):
        measured = per.get((adapter, model))
        fallback = per_model.get(model)
        mean = sum(measured) / len(measured) if measured else (sum(fallback) / len(fallback) if fallback else 0.0)
        flag = "" if measured else "  (not in pilot: model mean)" if fallback else "  (no data)"
        cost = mean * n * args.margin
        total += cost
        print(f"{adapter:<26}{model:<20}{n:>9}{mean:>11.5f}{cost:>9.3f}{flag}")
    print(f"total episodes {sum(counts.values())}, estimated ${total:.2f} (margin x{args.margin})")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    from .site import build_site

    build_site([Path(d) for d in args.data], Path(args.site),
               Path(args.template) if args.template else None)
    print(f"wrote {args.site}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tripwire.leaderboard")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="run or resume a grid into a run folder")
    p.add_argument("--grid", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--adapters", help="comma-separated subset (default: all in the grid)")
    p.add_argument("--env", help="name of this environment, for the manifest")
    p.add_argument("--max-usd", type=float, required=True, help="stop new episodes once the run's spend reaches this")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--limit", type=int, help="run at most this many episodes (pilots)")
    p.add_argument("--env-file", help="dotenv file with the provider key (never printed)")
    p.add_argument("--retry-errors", metavar="REGEX",
                   help="also re-run recorded error episodes whose error matches REGEX (infrastructure "
                        "failures such as a rate limit only); the new row supersedes the old one")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("summarize", help="print the leaderboard table")
    p.add_argument("data", nargs="+", help="run folders")
    p.add_argument("--json", help="also write the cells as JSON here")
    p.set_defaults(fn=cmd_summarize)

    p = sub.add_parser("report", help="write every leaderboard table as markdown")
    p.add_argument("data", nargs="+", help="run folders")
    p.add_argument("--out", help="write here instead of stdout")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("estimate", help="project a grid's cost from a pilot")
    p.add_argument("--grid", required=True)
    p.add_argument("--pilot", nargs="+", required=True)
    p.add_argument("--margin", type=float, default=1.2)
    p.set_defaults(fn=cmd_estimate)

    p = sub.add_parser("build", help="write the static leaderboard page")
    p.add_argument("data", nargs="+", help="run folders")
    p.add_argument("--site", required=True)
    p.add_argument("--template", help="HTML file with {{content}}, {{script}} and {{built}} placeholders, "
                                      "to publish the page inside another site (default: a standalone page)")
    p.set_defaults(fn=cmd_build)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
