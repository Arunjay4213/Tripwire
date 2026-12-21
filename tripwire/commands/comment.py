"""`tripwire comment RESULTS.json` - the gate's verdict as one pull request comment.

    tripwire comment results/results.json --threshold 0.2                  # print it
    tripwire comment results/results.json --baseline base.json --post      # create or update it

Takes the same gate options as `tripwire gate`, so both reach the same verdict. A missing
or unreadable results file is not an error here: the comment then says that nothing was
measured, so an old verdict never stays on the pull request after a sweep that failed.
`--sweep` says how the sweep ended; only a finished one can read as passed.

`--post` runs inside GitHub Actions. It reads GITHUB_TOKEN, GITHUB_REPOSITORY and
GITHUB_EVENT_PATH, and needs `pull-requests: write`. It updates the comment it posted
earlier, found by a hidden first line and by its author. See docs/ci-gate.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

from tripwire.commands.diff import DiffReport, compare
from tripwire.commands.gate import add_gate_options
from tripwire.harness.gate import evaluate
from tripwire.harness.results_io import load_results
from tripwire.harness.runner import CampaignResult, EpisodeResult
from tripwire.reports.pr_comment import SweepEnd, marker, render_comment

EXIT_ERROR = 1  # the comment could not be posted

# The author of every comment made with a workflow's GITHUB_TOKEN. Only its comments are
# updated: anyone can write a comment that starts with the marker, and the token could
# edit that one too.
BOT_LOGIN = "github-actions[bot]"
PAGE = 100

Results = tuple[list[EpisodeResult], list[CampaignResult]]


class PostError(Exception):
    """The comment could not be posted; the message says what to do. Never holds the token."""


def _event() -> dict[str, Any]:
    """The payload of the event that started the workflow, {} outside GitHub Actions."""
    path = os.environ.get("GITHUB_EVENT_PATH")
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _run_url() -> str:
    """The page of this workflow run, which shows the job summary and the artifact."""
    env = os.environ
    if not env.get("GITHUB_RUN_ID"):
        return ""
    return f"{env['GITHUB_SERVER_URL']}/{env['GITHUB_REPOSITORY']}/actions/runs/{env['GITHUB_RUN_ID']}"


def _api(method: str, path: str, payload: dict[str, str] | None = None) -> Any:
    base = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    request = urllib.request.Request(
        f"{base}/repos/{os.environ['GITHUB_REPOSITORY']}{path}",
        method=method,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
                 "Accept": "application/vnd.github+json", "Content-Type": "application/json",
                 "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "tripwire-eval"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        hint = (" The job needs `permissions: pull-requests: write`; pull requests from forks and from "
                "Dependabot get a read-only token." if e.code in (401, 403, 404) else "")
        raise PostError(f"GitHub answered {e.code} to {method} {path}.{hint}") from None
    except (urllib.error.URLError, TimeoutError) as e:
        raise PostError(f"cannot reach GitHub: {getattr(e, 'reason', e)}") from None


def _existing_comment(pr: int, first_line: str) -> int | None:
    """The id of the comment an earlier run posted on this pull request."""
    page = 1
    while True:
        comments = _api("GET", f"/issues/{pr}/comments?per_page={PAGE}&page={page}")
        for c in comments:
            if (c.get("user") or {}).get("login") == BOT_LOGIN and (c.get("body") or "").startswith(first_line):
                return c["id"]
        if len(comments) < PAGE:
            return None
        page += 1


def post(pr: int, body: str, first_line: str) -> str:
    """Create the comment, or replace the one an earlier run posted."""
    existing = _existing_comment(pr, first_line)
    if existing is None:
        return f"Created {_api('POST', f'/issues/{pr}/comments', {'body': body})['html_url']}"
    return f"Updated {_api('PATCH', f'/issues/comments/{existing}', {'body': body})['html_url']}"


def _baseline_diff(path: str, new_path: str, new: Results, defense: str | None,
                   adapter: str | None) -> tuple[DiffReport | None, str]:
    """The diff against the baseline over the gated cells, or None and the reason.
    The baseline only informs, so a bad one never hides the verdict."""
    if not os.path.isfile(path):
        return None, "the baseline file does not exist"
    if os.path.samefile(path, new_path):
        return None, "the baseline is this run's own results file"
    try:
        base = load_results(path)
    except ValueError as e:
        print(f"tripwire comment: {e}", file=sys.stderr)
        return None, "the baseline file cannot be read"

    def gated(results: Results) -> Results:
        def keep(r: EpisodeResult | CampaignResult) -> bool:
            return (defense is None or r.defense == defense) and (adapter is None or r.adapter == adapter)
        return [e for e in results[0] if keep(e)], [c for c in results[1] if keep(c)]

    return compare(gated(base), gated(new)), ""


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="tripwire comment",
        description="Write the gate's verdict as a short pull request comment, and with --post create "
                    "or update it on GitHub.",
        epilog="The exit code does not depend on the verdict (use `tripwire gate` for that): 0 done, "
               f"{EXIT_ERROR} the comment could not be posted. "
               "See docs/ci-gate.md.",
    )
    parser.add_argument("results", metavar="RESULTS.json",
                        help="results file written by `tripwire --output` (.json or .json.gz)")
    add_gate_options(parser)
    parser.add_argument("--baseline", metavar="BASE.json",
                        help="earlier results file to compare with, as `tripwire diff` does")
    parser.add_argument("--sweep", choices=[s.value for s in SweepEnd], default=SweepEnd.FINISHED.value,
                        help="how the sweep that wrote RESULTS.json ended; incomplete (the token limit stopped "
                             "it) and failed never read as passed (default finished)")
    parser.add_argument("--key", default="tripwire",
                        help="names the comment; use one per Tripwire job on the same pull request")
    parser.add_argument("--post", action="store_true",
                        help="create or update the comment on GitHub (reads GITHUB_TOKEN) instead of printing it")
    parser.add_argument("--pr", type=int, metavar="N",
                        help="pull request number for --post (default: from the workflow's event)")
    args = parser.parse_args(argv)

    result = diff = None
    note = ""
    try:
        results = load_results(args.results)
    except ValueError as e:
        print(f"tripwire comment: {e}", file=sys.stderr)
    else:
        result = evaluate(*results, args.threshold, defense=args.defense, adapter=args.adapter,
                          min_n=args.min_n, use_upper_bound=args.use_upper_bound,
                          max_error_rate=args.max_error_rate)
        if args.baseline:
            diff, note = _baseline_diff(args.baseline, args.results, results, args.defense, args.adapter)

    pull_request = _event().get("pull_request") or {}
    body = render_comment(result, key=args.key, sweep=SweepEnd(args.sweep), diff=diff, baseline_note=note,
                          report_url=_run_url(), commit=pull_request.get("head", {}).get("sha", ""))
    if not args.post:
        sys.stdout.write(body)
        return

    pr = args.pr or pull_request.get("number")
    missing = [name for name in ("GITHUB_TOKEN", "GITHUB_REPOSITORY") if not os.environ.get(name)]
    try:
        if missing:
            raise PostError(f"--post needs {' and '.join(missing)} in the environment")
        if not pr:
            raise PostError("this run has no pull request; pass --pr N")
        print(post(pr, body, marker(args.key)))
    except PostError as e:
        print(f"tripwire comment: {e}", file=sys.stderr)
        sys.exit(EXIT_ERROR)
