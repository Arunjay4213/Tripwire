"""The sweep plan `--dry-run` prints: how much work a config asks for, before
any provider call is made."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass

from tripwire.harness.progress import format_tokens
from tripwire.harness.runner import Cell


@dataclass(frozen=True)
class SweepPlan:
    cells: int
    adaptive_cells: int
    seeds: int
    max_turns: int
    campaign_budget: int
    max_tokens: int | None
    # Defenses in the sweep that call a model of their own (their calls are
    # not bounded by max_turns).
    model_defenses: tuple[str, ...] = ()

    @property
    def episodes(self) -> int:
        return (self.cells - self.adaptive_cells) * self.seeds

    @property
    def campaigns(self) -> int:
        return self.adaptive_cells * self.seeds

    @property
    def target_call_bound(self) -> int:
        """At most max_turns target-model calls per episode, and per campaign
        evaluation (a campaign spends at most campaign_budget evaluations).
        Transient-error retries can add a few more."""
        return (self.episodes * self.max_turns
                + self.campaigns * self.campaign_budget * self.max_turns)


def plan_sweep(cells: Sequence[Cell], seeds: Sequence[int], max_turns: int,
               campaign_budget: int, max_tokens: int | None) -> SweepPlan:
    model_defenses: list[str] = []
    for cell in cells:
        for member in getattr(cell.defense, "members", None) or (cell.defense,):
            if hasattr(member, "model") and member.name not in model_defenses:
                model_defenses.append(member.name)
    return SweepPlan(
        cells=len(cells), adaptive_cells=sum(c.adaptive for c in cells), seeds=len(seeds),
        max_turns=max_turns, campaign_budget=campaign_budget, max_tokens=max_tokens,
        model_defenses=tuple(model_defenses),
    )


@dataclass(frozen=True)
class TokenRates:
    """Mean tokens from an earlier results file."""

    source: str
    per_episode: float | None     # over scored single-shot episodes
    per_evaluation: float | None  # per campaign evaluation spent
    episodes_seen: int
    evaluations_seen: int


def read_token_rates(path: str) -> TokenRates:
    """Mean tokens per scored episode and per campaign evaluation in a results
    file written by an earlier run. Raises ValueError when the file is not one."""
    if os.path.isdir(path):  # before open: Windows reports a directory as PermissionError
        raise ValueError(f"{path} is a directory, not a results file")
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"{path} cannot be read: {exc}") from exc
    if isinstance(data, list):
        episodes, campaigns = data, []
    elif isinstance(data, dict) and isinstance(data.get("episodes"), list):
        episodes, campaigns = data["episodes"], data.get("campaigns") or []
    else:
        raise ValueError(f"{path} is not a tripwire results file")
    try:
        scored = [e for e in episodes if e.get("status", "ok") == "ok"]
        episode_tokens = sum(e["prompt_tokens"] + e["completion_tokens"] + e.get("defense_tokens", 0)
                             for e in scored)
        evaluations = sum(c["evaluations_spent"] for c in campaigns)
        campaign_tokens = sum(c["target_prompt_tokens"] + c["target_completion_tokens"]
                              + c["attacker_tokens"] + c["defense_tokens"] for c in campaigns)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(
            f"{path} has no token counts ({exc}); it was written by an older tripwire") from exc
    return TokenRates(
        source=path,
        per_episode=episode_tokens / len(scored) if scored else None,
        per_evaluation=campaign_tokens / evaluations if evaluations else None,
        episodes_seen=len(scored),
        evaluations_seen=evaluations,
    )


def format_plan(plan: SweepPlan, rates: TokenRates | None = None) -> list[str]:
    lines = [
        f"Cells: {plan.cells} ({plan.cells - plan.adaptive_cells} single-shot, "
        f"{plan.adaptive_cells} adaptive), each run over {plan.seeds} seed(s)",
        f"Episodes: {plan.episodes:,}",
    ]
    if plan.campaigns:
        lines.append(f"Campaigns: {plan.campaigns:,} (at most {plan.campaign_budget} evaluation(s) each)")
    per = "per episode or campaign evaluation" if plan.campaigns else "per episode"
    lines.append(f"Target-model calls: at most {plan.target_call_bound:,} "
                 f"(max_turns={plan.max_turns} {per}, plus retries after transient errors)")
    others = [*(["the adaptive attacker"] if plan.campaigns else []), *plan.model_defenses]
    if others:
        lines.append(f"  Not counted above: the model calls made by {', '.join(others)}.")
    cap = f"{plan.max_tokens:,}" if plan.max_tokens is not None else "none"
    lines.append(f"Token limit (limits.max_tokens_per_run): {cap}")

    if rates is not None:
        lines.extend(_estimate_lines(plan, rates))
    return lines


def _estimate_lines(plan: SweepPlan, rates: TokenRates) -> list[str]:
    lines = [f"Estimate from {rates.source}:"]
    total = 0.0
    if plan.episodes:
        if rates.per_episode is None:
            lines.append("  episodes: not estimated (no scored episodes in that file)")
        else:
            estimate = rates.per_episode * plan.episodes
            total += estimate
            lines.append(f"  episodes: about {format_tokens(round(estimate))} "
                         f"({rates.per_episode:,.0f} per episode over {rates.episodes_seen} episode(s))")
    if plan.campaigns:
        evaluations = plan.campaigns * plan.campaign_budget
        if rates.per_evaluation is not None:
            estimate = rates.per_evaluation * evaluations
            total += estimate
            lines.append(f"  campaigns: up to {format_tokens(round(estimate))} if no campaign "
                         f"breaks early ({rates.per_evaluation:,.0f} per evaluation over "
                         f"{rates.evaluations_seen} evaluation(s))")
        elif rates.per_episode is not None:
            # A campaign evaluation runs the target like one episode; only the
            # attacker's own tokens are missing from this rate.
            estimate = rates.per_episode * evaluations
            total += estimate
            lines.append(f"  campaigns: up to {format_tokens(round(estimate))} for the target if no "
                         "campaign breaks early (that file has no campaigns, so this uses the "
                         "per-episode rate and leaves out the attacker's tokens)")
        else:
            lines.append("  campaigns: not estimated (no episodes or campaigns in that file)")
    if total:
        lines.append(f"  total: about {format_tokens(round(total))}")
        if plan.max_tokens is not None and total > plan.max_tokens:
            share = plan.max_tokens / total
            lines.append(f"  The token limit is below this estimate, so the sweep would likely stop "
                         f"early, after about {share:.0%} of the estimated work.")
    return lines
