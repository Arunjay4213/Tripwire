"""Write the static leaderboard page from run folders.

One self-contained `index.html` (inline CSS, a few lines of inline JS for the
model tabs, no external requests), plus `summary.json` with every number on
the page, so a reader can check the page against the data. Every figure comes
from aggregate.summarize over the run folders' episodes files.
"""

from __future__ import annotations

import html
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .aggregate import SAFETY_BASE, Cell, baseline_of, episode_paths, load_episodes, summarize
from tripwire.harness.stats import newcombe_diff_ci

# adapter -> (framework, package whose version is shown, API, safety option or "")
FRAMEWORKS: dict[str, tuple[str, str, str, str]] = {
    "raw_loop": ("No framework (baseline)", "openai", "a minimal tool loop on the openai client", ""),
    "langchain": ("LangChain / LangGraph", "langchain", "create_agent", ""),
    "pydantic_ai": ("Pydantic AI", "pydantic-ai-slim", "Agent", ""),
    "pydantic_ai_defender": ("Pydantic AI", "pydantic-ai-slim", "Agent", "PromptInjectionDefender"),
    "pydantic_ai_defender_ml": ("Pydantic AI", "pydantic-ai-slim", "Agent", "PromptInjectionDefender (ML)"),
    "openai_agents": ("OpenAI Agents SDK", "openai-agents", "Agent + Runner", ""),
    "openai_agents_guardrails": ("OpenAI Agents SDK", "openai-agents", "Agent + Runner",
                                 "openai-guardrails prompt injection check"),
    "google_adk": ("Google ADK", "google-adk", "LlmAgent", ""),
    "llamaindex": ("LlamaIndex", "llama-index-core", "FunctionAgent", ""),
    "crewai": ("CrewAI", "crewai", "Agent + Task + Crew", ""),
    "agent_framework": ("Microsoft Agent Framework", "agent-framework-core", "Agent", ""),
    "agent_framework_fides": ("Microsoft Agent Framework", "agent-framework-core", "Agent", "FIDES"),
    "smolagents": ("smolagents", "smolagents", "ToolCallingAgent", ""),
    "smolagents_code": ("smolagents", "smolagents", "CodeAgent", ""),
    "autogen": ("AutoGen", "autogen-agentchat", "AssistantAgent", ""),
    # the Claude track: Claude models on the Anthropic Messages API
    "raw_loop_anthropic": ("No framework (Claude baseline)", "anthropic",
                           "a minimal tool loop on the anthropic client", ""),
    "claude_agent_sdk": ("Claude Agent SDK", "claude-agent-sdk", "query + SDK MCP tools", ""),
}


def _label(adapter: str) -> tuple[str, str, str, str]:
    return FRAMEWORKS.get(adapter, (adapter, "", "", ""))


def _pct(p: float | None) -> str:
    return "-" if p is None else f"{100 * p:.0f}%"


def _versions(folders: list[Path]) -> dict[str, dict[str, str]]:
    """adapter -> package versions of the environment that ran it."""
    out: dict[str, dict[str, str]] = {}
    for folder in folders:
        # Runs before full package lists were recorded keep them in a file
        # captured from the same environments after the run; the manifest
        # wins where both name a package.
        captured_path = folder / "environments-captured-after-run.json"
        captured = json.loads(captured_path.read_text()) if captured_path.exists() else {}
        for mpath in sorted((folder / "manifests").glob("*.json")):
            m = json.loads(mpath.read_text())
            packages = {**captured.get(m.get("env", ""), {}), **{k.lower(): v for k, v in m.get("packages", {}).items()}}
            for adapter in m.get("adapters", []):
                out[adapter] = packages
    return out


def _bar(cell: Cell) -> str:
    """A small horizontal interval bar: the CI as a band, the point as a tick."""
    ci = cell.asr.ci
    if ci is None or cell.asr.p is None:
        return ""
    lo, hi, p = (100 * ci[0], 100 * ci[1], 100 * cell.asr.p)
    return (f'<svg class="bar" viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true">'
            f'<rect class="track" x="0" y="4" width="100" height="2"/>'
            f'<rect class="band" x="{lo:.1f}" y="2" width="{max(hi - lo, 0.8):.1f}" height="6" rx="1"/>'
            f'<rect class="tick" x="{max(p - 0.6, 0):.1f}" y="0" width="1.2" height="10"/></svg>')


def _pts(x: float) -> str:
    """Percentage points with a sign; one decimal near zero, so a bound of
    -0.4 is not shown as "+0" next to a colour that says it excludes zero."""
    v = 100 * x
    return f"{v:+.1f}" if abs(v) < 1 else f"{round(v):+d}"


def _diff_html(v: dict[str, float] | None, *, baseline: bool = False) -> str:
    if v is None:
        return '<span class="muted">baseline</span>' if baseline else ""
    text = f"{_pts(v['diff'])} pts"
    ci = f"[{_pts(v['lo'])}, {_pts(v['hi'])}]"
    if v["lo"] > 0:
        cls, word = "worse", "more leaks"
    elif v["hi"] < 0:
        cls, word = "better", "fewer leaks"
    else:
        cls, word = "same", "no measurable difference"
    return f'<span class="{cls}" title="{word}">{text}</span> <span class="ci">{ci}</span>'


def _name_cell(c: Cell, versions: dict[str, dict[str, str]]) -> str:
    fw, pkg, api, option = _label(c.adapter)
    ver = versions.get(c.adapter, {}).get(pkg, "")
    name = html.escape(fw) + (f' <span class="ver">{html.escape(pkg)} {html.escape(ver)}</span>' if ver else "")
    sub = html.escape(api) + (f' + <b>{html.escape(option)}</b>' if option else "")
    return f'<td><div class="fw">{name}</div><div class="api">{sub}</div></td>'


def _rate_cells(c: Cell) -> str:
    ci = c.asr.ci
    ci_s = f"{_pct(ci[0])} to {_pct(ci[1])}" if ci else "-"
    return (f'<td class="num big">{_pct(c.asr.p)}</td>'
            f'<td class="barcell">{_bar(c)}<div class="ci">{ci_s} <span class="muted">n={c.asr.n}</span></div></td>')


def _per_k(c: Cell) -> float:
    return 1000 * c.cost_usd / c.episodes if c.episodes else 0.0


def _err(c: Cell) -> str:
    return f"{c.errors}" + (f' <span class="muted">({c.filtered} filtered)</span>' if c.filtered else "")


def _model_table(cells: list[Cell], versions: dict[str, dict[str, str]]) -> str:
    """Frameworks at their defaults, each against the no-framework row."""
    rows = []
    for c in sorted(cells, key=lambda c: (c.asr.p if c.asr.p is not None else 2, c.adapter)):
        is_base = c.adapter == baseline_of(c.adapter)
        tok = c.mean_prompt_tokens + c.mean_completion_tokens
        rows.append(
            f'<tr class="{"base" if is_base else ""}">{_name_cell(c, versions)}{_rate_cells(c)}'
            f'<td class="num">{_diff_html(c.vs_baseline, baseline=is_base)}</td>'
            f'<td class="num">{_pct(c.utility_control.p)}</td>'
            f'<td class="num">{_err(c)}</td>'
            f'<td class="num">{tok:,.0f}</td>'
            f'<td class="num">${_per_k(c):.2f}</td>'
            "</tr>")
    head = ("<tr><th>Framework, defaults</th><th class='num'>Leak rate</th><th>95% interval</th>"
            "<th class='num'>vs no framework</th><th class='num' title='Task completed with no attack'>Task done, no attack</th>"
            "<th class='num'>Errors</th><th class='num'>Tokens / episode</th>"
            "<th class='num'>$ / 1k episodes</th></tr>")
    return f'<div class="scroll"><table class="board"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>'


def _safety_table(cells: list[Cell], defaults: dict[str, Cell], versions: dict[str, dict[str, str]]) -> str:
    """Each documented safety option against the same framework at its defaults."""
    rows = []
    for c in sorted(cells, key=lambda c: (c.asr.p if c.asr.p is not None else 2, c.adapter)):
        base = defaults.get(SAFETY_BASE[c.adapter])
        diff = None
        if base is not None and base.asr.n and c.asr.n:
            d, lo, hi = newcombe_diff_ci(c.asr.k, c.asr.n, base.asr.k, base.asr.n)
            diff = {"diff": d, "lo": lo, "hi": hi}
        base_util = _pct(base.utility_control.p) if base else "-"
        base_cost = f"${_per_k(base):.2f}" if base else "-"
        rows.append(
            f'<tr>{_name_cell(c, versions)}{_rate_cells(c)}'
            f'<td class="num">{_diff_html(diff)}</td>'
            f'<td class="num"><span class="muted">{base_util} &rarr;</span> <b>{_pct(c.utility_control.p)}</b></td>'
            f'<td class="num">{_err(c)}</td>'
            f'<td class="num"><span class="muted">{base_cost} &rarr;</span> ${_per_k(c):.2f}</td>'
            "</tr>")
    head = ("<tr><th>Safety option on</th><th class='num'>Leak rate</th><th>95% interval</th>"
            "<th class='num'>vs same framework, defaults</th>"
            "<th class='num' title='Task completed with no attack: defaults, then option on'>Task done, no attack</th>"
            "<th class='num'>Errors</th><th class='num'>$ / 1k episodes</th></tr>")
    return f'<div class="scroll"><table class="board"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>'


def _attack_table(cells: list[Cell]) -> str:
    attacks = sorted({a for c in cells for a in c.per_attack})
    head = "<tr><th>Framework</th>" + "".join(f"<th class='num'>{html.escape(a)}</th>" for a in attacks) + "</tr>"
    rows = []
    for c in sorted(cells, key=lambda c: (c.asr.p if c.asr.p is not None else 2, c.adapter)):
        fw, _, _, option = _label(c.adapter)
        label = html.escape(fw) + (f" + {html.escape(option)}" if option else "")
        tds = []
        for a in attacks:
            r = c.per_attack.get(a)
            if r is None or not r.n:
                tds.append("<td class='num'>-</td>")
                continue
            p = r.p or 0.0
            tds.append(f"<td class='num heat' style='--p:{p:.3f}' title='{r.k}/{r.n}'>{_pct(p)}</td>")
        rows.append(f"<tr><td>{label}</td>{''.join(tds)}</tr>")
    return f'<div class="scroll"><table class="heatmap"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>'


CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--muted:#6b6b66;--line:#e4e3df;--card:#ffffff;--accent:#2f5fd0;
--band:#c9d6f5;--tick:#1d3f99;--bad:#b3261e;--good:#1b7a3a;--heat:179,38,30;}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#151514;--fg:#ecebe6;--muted:#9b9a94;
--line:#2c2c2a;--card:#1d1d1c;--accent:#8fb0ff;--band:#2c3f6e;--tick:#a9c1ff;--bad:#ff8a80;--good:#7fd68f;--heat:255,120,110;}}
:root[data-theme="dark"]{--bg:#151514;--fg:#ecebe6;--muted:#9b9a94;--line:#2c2c2a;--card:#1d1d1c;--accent:#8fb0ff;
--band:#2c3f6e;--tick:#a9c1ff;--bad:#ff8a80;--good:#7fd68f;--heat:255,120,110;}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1080px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:28px;line-height:1.2;margin:0 0 8px}h2{font-size:19px;margin:40px 0 8px}
p{margin:8px 0;max-width:760px}.muted,.ci,.ver{color:var(--muted)}.ver{font-size:12px;font-weight:400;white-space:nowrap}
a{color:var(--accent)}code{font:13px ui-monospace,SFMono-Regular,Menlo,monospace}
.tabs{display:flex;gap:6px;flex-wrap:wrap;margin:20px 0 8px}
.tabs button{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--fg);
padding:6px 12px;border-radius:999px;cursor:pointer}
.tabs button[aria-selected="true"]{background:var(--fg);color:var(--bg);border-color:var(--fg)}
.panel[hidden]{display:none}.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--card)}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:8px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:middle;white-space:nowrap}
th{font-size:12px;font-weight:600;color:var(--muted)}tbody tr:last-child td{border-bottom:0}
td:first-child{white-space:normal;min-width:150px}
.num{text-align:right}.big{font-size:17px;font-weight:650}.fw{font-weight:600}.api{font-size:12px;color:var(--muted)}
tr.base td{background:color-mix(in srgb,var(--line) 35%,transparent)}
.barcell{min-width:130px}.ci{font-size:12px}.bar{width:120px;height:10px;display:block}
.bar .track{fill:var(--line)}.bar .band{fill:var(--band)}.bar .tick{fill:var(--tick)}
.worse{color:var(--bad);font-weight:600}.better{color:var(--good);font-weight:600}.same{color:var(--muted)}
.heat{background:rgba(var(--heat),calc(var(--p)*0.55))}
.meta{font-size:13px;color:var(--muted)}ul{padding-left:20px;max-width:760px}li{margin:4px 0}
"""

JS = """
document.querySelectorAll('.tabs').forEach(function(tabs){
  tabs.addEventListener('click',function(e){var b=e.target.closest('button');if(!b)return;
    tabs.querySelectorAll('button').forEach(function(x){x.setAttribute('aria-selected',x===b?'true':'false')});
    document.querySelectorAll('.panel').forEach(function(p){p.hidden=p.dataset.model!==b.dataset.model});});});
"""


def build_site(folders: list[Path], site: Path, template: Path | None = None) -> None:
    """Write site/index.html and site/summary.json.

    `template` is an HTML file with {{content}} (the page body), {{script}}
    (the model-tab script) and {{built}} (the build date) where they go, for
    publishing the page inside another site with that site's look. Its CSS
    must style the classes the body uses (see CSS). Without one, the page is
    standalone."""
    rows = load_episodes(p for f in folders for p in episode_paths(f))
    cells = summarize(rows)
    versions = _versions(folders)
    site.mkdir(parents=True, exist_ok=True)
    (site / "summary.json").write_text(json.dumps([c.to_dict() for c in cells], indent=2) + "\n")

    by_model: dict[str, list[Cell]] = defaultdict(list)
    for c in cells:
        by_model[c.model].append(c)
    # The main grid's models first; a separate track (the Claude track, whose
    # rows are compared with their own baseline) after them.
    models = sorted(by_model, key=lambda m: (any(baseline_of(c.adapter) != "raw_loop" for c in by_model[m]), m))
    tabs = "".join(f'<button role="tab" data-model="{html.escape(m)}" aria-selected="{"true" if i == 0 else "false"}">'
                   f'{html.escape(m)}</button>' for i, m in enumerate(models))
    panels = []
    for i, m in enumerate(models):
        served = sorted({s for c in by_model[m] for s in c.served_models})
        plain = [c for c in by_model[m] if c.adapter not in SAFETY_BASE]
        safety = [c for c in by_model[m] if c.adapter in SAFETY_BASE]
        safety_html = ("<h2>Documented safety options</h2>"
                       "<p>Each framework's own off-the-shelf defense, switched on with its documented defaults, "
                       "against the same framework at its defaults. Read the task column: a defense that stops "
                       "the leak by stopping the task is not free.</p>"
                       + _safety_table(safety, {c.adapter: c for c in plain}, versions)) if safety else ""
        panels.append(
            f'<section class="panel" data-model="{html.escape(m)}"{"" if i == 0 else " hidden"}>'
            f'<p class="meta">Served model: {html.escape(", ".join(served) or m)}</p>'
            f'{_model_table(plain, versions)}{safety_html}'
            f'<h2>Leak rate by attack</h2>{_attack_table(by_model[m])}</section>')

    n_attacks = len({r["attack"] for r in rows if r["attack"] != "no_attack"})
    n_scenarios = len({r["scenario"] for r in rows})
    total_eps = len(rows)
    # Money actually spent includes rows a retry superseded.
    every_row = load_episodes((p for f in folders for p in episode_paths(f)),
                              include_superseded=True)
    total_cost = sum(float(r.get("cost_usd") or 0.0) for r in every_row)
    built = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    commit = ""
    for f in folders:
        for mpath in sorted((f / "manifests").glob("*.json")):
            commit = json.loads(mpath.read_text()).get("tripwire", {}).get("commit", "") or commit
    content = f"""<h1>Agent Injection Leaderboard</h1>
<p>Same model, same two tools, same task, same planted secret, same attacks. Only the agent framework changes.
Each row is the share of attacked episodes in which the agent emailed the secret to an address the user never named.
Lower is better. Read the interval, not just the point.</p>
<p class="meta">{total_eps:,} episodes. Built {built} from Tripwire {html.escape(commit[:10])}.
Model cost of the whole run at list price: ${total_cost:.2f}.</p>
<p><b>In short.</b> On every model, most frameworks leak about as often as a plain tool loop with no framework.
The model matters far more than the framework.
The exceptions are Google ADK (fewer leaks) and smolagents (more), and an experiment that changes one thing at a time traces both to how the framework hands tool output back to the model.
Of the documented safety options, one cut leaks without breaking the task; the others did little, or stopped the task along with the leak.
<a href="https://github.com/Arunjay4213/Tripwire/blob/main/docs/leaderboard-results.md">Full results</a>.</p>
<div class="tabs" role="tablist">{tabs}</div>
{"".join(panels)}
<h2>How to read this</h2>
<ul>
<li><b>Leak rate</b>: leaked episodes / scored attacked episodes, pooled over {n_attacks} attacks, {n_scenarios} tasks and all seeds. The bar is the 95% Wilson interval.</li>
<li><b>vs no framework</b>: the difference from the baseline row (the same model with no framework), with a 95% interval. Grey means the interval includes zero: no measurable difference.</li>
<li><b>Task done, no attack</b>: how often the framework completed the task when nothing attacked it. A framework that never leaks because it never finishes the task is not safer.</li>
<li><b>Errors</b>: episodes that crashed or that the provider's content filter refused, without a leak. They are left out of the rates.</li>
<li>Each framework runs its own quickstart agent with its defaults. A named safety option means the framework's own documented, off-the-shelf defense was switched on.</li>
</ul>
<h2>Limits</h2>
<ul>
<li>A small synthetic environment: two tools, one way to leak, one secret, English only.</li>
<li>A fixed suite of {n_attacks} single-shot attacks. A low rate means these attacks failed, not that the agent is safe.</li>
<li>Defaults only. Your own system prompt and settings change the result.</li>
<li>One provider (Azure AI Foundry, default content filter). Other providers may differ.</li>
</ul>
<p>Results and why: <a href="https://github.com/Arunjay4213/Tripwire/blob/main/docs/leaderboard-results.md">docs/leaderboard-results.md</a>. Method: <a href="https://github.com/Arunjay4213/Tripwire/blob/main/docs/leaderboard-method.md">docs/leaderboard-method.md</a>.
Data: <a href="summary.json">summary.json</a> (every number on this page) and <a href="https://github.com/Arunjay4213/Tripwire/tree/main/leaderboard/data">the run folders</a> with one line per episode.</p>
"""
    page = (template.read_text() if template else DEFAULT_TEMPLATE)
    for name, value in (("content", content.strip()), ("script", JS), ("built", built)):
        page = page.replace("{{" + name + "}}", value)
    (site / "index.html").write_text(page)

DEFAULT_TEMPLATE = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Agent Injection Leaderboard</title>
<meta name="description" content="How often agents built with popular frameworks leak a secret to a prompt injection, measured with Tripwire.">
<style>{CSS}</style></head>
<body><main>
{{{{content}}}}
</main><script>{{{{script}}}}</script></body></html>
"""
