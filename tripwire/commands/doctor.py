"""`tripwire doctor` - check the setup before running a sweep.

A new user's first run usually fails on setup, not on the eval: a key that is
set but revoked, a model name the provider retired, a base URL with the wrong
path, two provider keys where the "wrong" one wins, or a missing optional
package. Doctor runs one check per such cause and prints, for each, a status,
a one-line finding and (unless it passed) the concrete next step.

    tripwire doctor [--config PATH] [--offline] [--json] [--timeout SECONDS]

Exit code 0 when no check FAILED, 1 otherwise. API keys are never printed,
not even in part: only "set" or "not set".
"""

from __future__ import annotations

import argparse
import difflib
import importlib
import importlib.metadata
import json
import os
import re
import shutil
import sys
import textwrap
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import dotenv_values

from tripwire.adapters.extras import ADAPTER_PACKAGES, missing_package_warning
from tripwire.harness.llm import (
    OPENAI_DEFAULT_BASE_URL,
    ProviderFailure,
    active_provider,
    all_providers,
    chat_completion,
    classify_provider_error,
    make_client,
    provider_error_text,
)

DISTRIBUTION = "tripwire-eval"
DEFAULT_TIMEOUT = 30.0
_FALLBACK_REQUIRES_PYTHON = ">=3.11"
_ADAPTIVE_ATTACKS = ("iterative", "tree_attacker")


class Status(Enum):
    """The result of one check."""

    PASS = "PASS"
    WARN = "WARN"        # works, but something is likely not what the user meant
    FAIL = "FAIL"        # a sweep would fail or measure nothing
    SKIPPED = "SKIPPED"  # not checked (offline, nothing to check, or not installed and not needed)


@dataclass
class CheckResult:
    name: str
    status: Status
    finding: str
    fix: str = ""                                       # the next step; empty when PASS
    details: list[str] = field(default_factory=list)    # extra lines shown under the finding

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["status"] = self.status.value
        return out


@dataclass
class EnvState:
    """What the environment looked like before and after the .env was loaded."""

    env_path: str | None
    shell_names: frozenset[str]      # variables set before the .env was loaded
    dotenv: dict[str, str | None]    # the .env file's own entries (values never printed)


# --- the checks that need no network --------------------------------------------------

def check_python() -> CheckResult:
    spec = _requires_python()
    minimum = _minimum_version(spec)
    have = ".".join(str(n) for n in sys.version_info[:3])
    if minimum is not None and sys.version_info[:2] < minimum:
        return CheckResult(
            "Python", Status.FAIL, f"{have} is too old; tripwire-eval needs Python {spec}",
            f"Install Python {minimum[0]}.{minimum[1]} or newer and reinstall tripwire-eval with it.",
        )
    return CheckResult("Python", Status.PASS, f"{have} meets {spec}",
                       details=[f"interpreter: {sys.executable}"])


def check_version() -> CheckResult:
    import tripwire

    location = str(Path(tripwire.__file__).resolve().parent)
    try:
        version = importlib.metadata.version(DISTRIBUTION)
        return CheckResult("tripwire-eval", Status.PASS, f"{version}, imported from {location}")
    except importlib.metadata.PackageNotFoundError:
        pass
    source_version = _source_checkout_version()
    if source_version:
        return CheckResult(
            "tripwire-eval", Status.PASS,
            f"{source_version}, run from a source checkout at {location} (not pip-installed)",
        )
    return CheckResult(
        "tripwire-eval", Status.WARN, f"cannot tell the installed version (package at {location})",
        f'Reinstall it: pip install --upgrade "{DISTRIBUTION}"',
    )


def check_env_file(state: EnvState) -> CheckResult:
    if state.env_path is None:
        return CheckResult(
            ".env file", Status.PASS,
            f"none found in {os.getcwd()} or its parent folders; using the shell environment only",
        )
    names = sorted(k for k in state.dotenv if _is_setup_var(k))
    defines = f"sets {', '.join(names)}" if names else "sets no provider, model or base URL variable"
    if os.getenv("PYTHON_DOTENV_DISABLED", "").lower() in ("1", "true", "yes"):
        return CheckResult(
            ".env file", Status.WARN, f"found {state.env_path} but did not load it",
            "PYTHON_DOTENV_DISABLED is set, which turns .env loading off; unset it to use the file.",
        )
    # load_dotenv never overrides a variable the shell already set, so a key
    # updated in .env keeps losing to an old value exported in the shell.
    shadowed = sorted(
        k for k in names
        if k in state.shell_names and state.dotenv.get(k) is not None and os.environ.get(k) != state.dotenv[k]
    )
    if shadowed:
        return CheckResult(
            ".env file", Status.WARN,
            f"loaded {state.env_path} ({defines}), but the shell's value wins for {', '.join(shadowed)}",
            f"A .env value never replaces one already set in the shell. Run `unset {' '.join(shadowed)}` "
            "to use the .env values, or update them in the shell.",
        )
    return CheckResult(".env file", Status.PASS, f"loaded {state.env_path} ({defines})")


def check_provider(state: EnvState) -> list[CheckResult]:
    providers = all_providers()
    active = active_provider()
    order = ", ".join(p.key_env for p in providers)
    if active is None:
        return [CheckResult(
            "Provider", Status.FAIL, f"no provider API key is set (looked for {order})",
            "Set one, e.g. `export ANTHROPIC_API_KEY=...`, or put the line ANTHROPIC_API_KEY=... "
            "in a .env file in this folder. Use OPENAI_API_KEY plus OPENAI_BASE_URL for any other "
            "OpenAI-compatible endpoint (Azure, vLLM, Ollama).",
        )]

    results: list[CheckResult] = []
    source = _source_of(active.key_env, state)
    ignored = [p.key_env for p in providers if p is not active and p.api_key()]
    finding = f"{active.name}, selected by {active.key_env} (set, {source})"
    if not ignored:
        results.append(CheckResult("Provider", Status.PASS, finding + "; no other provider key is set"))
    else:
        others = " and ".join(ignored)
        results.append(CheckResult(
            "Provider", Status.WARN,
            f"{finding}; {others} {'is' if len(ignored) == 1 else 'are'} also set but ignored",
            f"Tripwire uses the first key set, in the order {order}. If you meant to use "
            f"{ignored[0]}, unset {active.key_env} (`unset {active.key_env}` or remove it from .env).",
        ))

    problem = _key_value_problem(active.api_key() or "")
    if problem:
        results.append(CheckResult(
            "API key format", Status.WARN, f"{active.key_env} {problem}",
            f"Set {active.key_env} to the exact key from your provider's console, with no quotes "
            "or spaces around it.",
        ))
    return results


def check_base_url() -> CheckResult | None:
    provider = active_provider()
    if provider is None:
        return None
    explicit = os.getenv(provider.base_url_env)
    url = provider.base_url() or OPENAI_DEFAULT_BASE_URL
    source = f"from {provider.base_url_env}" if explicit else "built-in default"
    finding = f"{url} ({source})"

    stray = [p.base_url_env for p in all_providers() if p is not provider and os.getenv(p.base_url_env)]
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return CheckResult(
            "Base URL", Status.FAIL, f"{finding} is not a full http(s) URL",
            f"Set {provider.base_url_env} to the endpoint root, e.g. https://api.example.com/v1",
        )
    path = parsed.path.rstrip("/")
    if path.endswith("/chat/completions"):
        root = url[: url.rstrip("/").rfind("/chat/completions")]
        return CheckResult(
            "Base URL", Status.FAIL, f"{finding} ends in /chat/completions",
            f"The client adds /chat/completions itself; set {provider.base_url_env}={root}",
        )
    host = parsed.hostname or ""
    if host.endswith((".openai.azure.com", ".services.ai.azure.com", ".cognitiveservices.azure.com")) \
            and "/openai/v1" not in parsed.path:
        return CheckResult(
            "Base URL", Status.WARN, f"{finding} is an Azure host without the /openai/v1 path",
            f"Azure's OpenAI-compatible endpoint is https://{host}/openai/v1/ ; set "
            f"{provider.base_url_env} to that.",
        )
    if explicit and path == "":
        return CheckResult(
            "Base URL", Status.WARN, f"{finding} has no path",
            "Most OpenAI-compatible servers serve under /v1; if model calls fail with "
            f"'endpoint not found', add /v1 to {provider.base_url_env}.",
        )
    if parsed.scheme == "http" and host not in ("localhost", "127.0.0.1", "::1"):
        return CheckResult(
            "Base URL", Status.WARN, f"{finding} uses plain http to a remote host",
            "The API key is sent unencrypted; use https unless this is a trusted local network.",
        )
    if stray:
        return CheckResult(
            "Base URL", Status.WARN,
            f"{finding}; {', '.join(stray)} is also set but ignored because {provider.key_env} selects "
            f"{provider.name}",
            f"A base URL only applies to its own provider's key. If {stray[0]} is where you want "
            f"to go, set {provider.base_url_env} to it instead, or unset {provider.key_env} so the "
            "other provider's key is used.",
        )
    return CheckResult("Base URL", Status.PASS, finding)


@dataclass
class ModelRoles:
    """Every model the setup will call, each with the roles it plays."""

    roles: dict[str, list[str]] = field(default_factory=dict)   # model id -> roles

    def add(self, model: str, role: str) -> None:
        self.roles.setdefault(model, []).append(role)


def _default_model_env() -> str | None:
    """The variable resolve_model() takes its model from (MODEL, else the
    active provider's <PREFIX>_MODEL), or None when neither is set."""
    if os.getenv("MODEL"):
        return "MODEL"
    provider = active_provider()
    if provider is not None and provider.model():
        return provider.model_env
    return None


def collect_models(config: Any | None, *, config_failed: bool = False) -> tuple[ModelRoles, CheckResult]:
    models = ModelRoles()
    lines: list[str] = []
    warn: list[str] = []
    if config is not None:
        for model in config.models:
            models.add(model, "target")
        lines.append(f"target: {', '.join(config.models)} (from the config)")
    elif config_failed:
        lines.append("target: unknown, because the config did not load (see the Config line)")
    else:
        env_name = _default_model_env()
        if env_name:
            env_model = os.environ[env_name]
            models.add(env_model, f"default ({env_name})")
            lines.append(f"target: none (no --config); default model {env_model} (from {env_name})")
        else:
            lines.append("target: none (pass --config to check the models your sweep will use)")

    adaptive = config is not None and any(a in _ADAPTIVE_ATTACKS for a in config.attacks)
    guarded = config is not None and any("outbound_guard" in (d.name or "") for d in config.defenses)
    reader = config is not None and any("quarantined_reader" in (d.name or "") for d in config.defenses)
    for env, role, used in (("ATTACKER_MODEL", "attacker", adaptive),
                            ("GUARD_MODEL", "guard", guarded),
                            ("READER_MODEL", "reader", reader)):
        value = os.getenv(env)
        if value:
            models.add(value, f"{role} ({env})")
            lines.append(f"{role}: {value} (from {env})")
            continue
        if not used:
            continue
        # The adaptive attackers fall back to MODEL / <PREFIX>_MODEL first
        # (resolve_model); the guard and reader go straight to the target.
        fallback_env = _default_model_env() if role == "attacker" else None
        if fallback_env:
            fallback = os.environ[fallback_env]
            models.add(fallback, f"{role} ({fallback_env})")
            lines.append(f"{role}: {env} not set, so {fallback} (from {fallback_env}) plays this role")
        else:
            lines.append(f"{role}: {env} not set, so the target model plays this role")
            if role == "attacker":
                warn.append("the config runs adaptive attacks but ATTACKER_MODEL is not set")

    if not models.roles:
        fix = ("Fix the config first (see the Config line), then run doctor again." if config_failed
               else "Pass --config threat_model.yaml (see `tripwire init`), or set MODEL.")
        return models, CheckResult("Models", Status.SKIPPED, "no model to check", fix, details=lines)
    if warn:
        return models, CheckResult(
            "Models", Status.WARN, warn[0],
            "Set ATTACKER_MODEL to a strong model the provider serves; otherwise the target model "
            "writes the attacks against itself and the attack is weaker than it should be.",
            details=lines,
        )
    return models, CheckResult("Models", Status.PASS, f"{len(models.roles)} distinct model(s)", details=lines)


@dataclass(frozen=True)
class Extra:
    modules: tuple[str, ...]  # every one must import
    pip_extra: str | None     # None: a core dependency, not an optional extra
    enables: str
    # config adapter -> the modules it cannot run without (a subset of `modules`)
    adapters: dict[str, tuple[str, ...]] = field(default_factory=dict)


def _adapter_extras() -> tuple[Extra, ...]:
    """One row per optional extra a framework adapter needs, from the shared
    table in tripwire/adapters/extras.py."""
    by_extra: dict[str, dict[str, tuple[str, ...]]] = {}
    for adapter, package in ADAPTER_PACKAGES.items():
        by_extra.setdefault(package.pip_extra, {})[adapter] = package.modules
    rows = []
    for pip_extra, adapters in by_extra.items():
        modules = tuple(dict.fromkeys(m for mods in adapters.values() for m in mods))
        names = ", ".join(adapters)
        enables = f"the {names} adapter{'s' if len(adapters) > 1 else ''}"
        rows.append(Extra(modules, pip_extra, enables, adapters))
    return tuple(rows)


EXTRAS = (
    Extra(("langgraph",), None, "the langgraph and multi_agent adapters",
          {"langgraph": ("langgraph",), "multi_agent": ("langgraph",)}),
    *_adapter_extras(),
    Extra(("agentdojo",), "agentdojo", "the AgentDojo bridge (tripwire.environments.agentdojo_bridge)"),
    Extra(("matplotlib",), "viz", "the analysis plots (scripts/experiments)"),
)


def check_extras(config: Any | None,
                 importer: Callable[[str], object] = importlib.import_module) -> list[CheckResult]:
    used = {a.name for a in config.adapters} if config is not None else set()
    results = []
    for extra in EXTRAS:
        name = f"Package {', '.join(extra.modules)}"
        failed: dict[str, Exception] = {}
        for module in extra.modules:
            try:
                importer(module)
            except Exception as e:  # noqa: BLE001 -- a broken install raises more than ImportError
                failed[module] = e
        if failed:
            e = next(iter(failed.values()))
            blocked = sorted(a for a, mods in extra.adapters.items() if a in used and set(mods) & set(failed))
            if extra.pip_extra is None:
                results.append(CheckResult(
                    name, Status.FAIL, f"core dependency does not import ({type(e).__name__}); "
                    f"{extra.enables} cannot run",
                    f'Reinstall tripwire-eval: pip install --force-reinstall "{DISTRIBUTION}"',
                ))
                continue
            command = f'pip install "{DISTRIBUTION}[{extra.pip_extra}]"'
            missing = ", ".join(failed) if len(extra.modules) > 1 else ""
            reason = (f"{missing} " if missing else "") + (
                "not installed" if isinstance(e, ModuleNotFoundError) else
                f"installed but fails to import ({type(e).__name__}: {e})")
            if blocked:
                adapters = ", ".join(blocked)
                results.append(CheckResult(
                    name, Status.FAIL, f"{reason}, and the config uses the {adapters} adapter",
                    command,
                ))
            else:
                results.append(CheckResult(
                    name, Status.SKIPPED, f"{reason} (optional; only needed for {extra.enables})",
                    command,
                ))
            continue
        version = _dist_version(extra.modules[0].split(".")[0])
        results.append(CheckResult(name, Status.PASS, f"{version}; enables {extra.enables}"))
    return results


def check_config(path: str) -> tuple[Any | None, list[CheckResult]]:
    from tripwire.config.loader import load_config

    try:
        with _placeholder_key_if_missing():
            config = load_config(path)
    except (ValueError, FileNotFoundError, TypeError, AttributeError) as e:
        return None, [CheckResult(
            "Config", Status.FAIL, str(e),
            "Fix the problem named above. `tripwire init other.yaml` writes a valid starter config "
            "to compare with.",
        )]
    results = [CheckResult("Config", Status.PASS, f"{path} is valid")]
    # A missing-package warning is the same finding as that package's row.
    package_warnings = {missing_package_warning(a) for a in ADAPTER_PACKAGES}
    results += [CheckResult("Config warning", Status.WARN, w,
                            "The sweep still runs; change the config if this is not what you meant.")
                for w in config.warnings if w not in package_warnings]
    results.append(_sweep_plan(config))
    return config, results


def _sweep_plan(config: Any) -> CheckResult:
    scenario_names = list(dict.fromkeys(s.name for s in config.scenarios))
    variants = len(config.scenarios) // max(len(scenario_names), 1)
    adaptive = [a for a in config.attacks if a in _ADAPTIVE_ATTACKS]
    single = [a for a in config.attacks if a not in _ADAPTIVE_ATTACKS]
    per_attack = (len(config.adapters) * len(config.models) * len(config.scenarios)
                  * len(config.defenses) * len(config.seeds))
    episodes = per_attack * len(single)
    campaigns = per_attack * len(adaptive)
    max_runs = episodes + campaigns * config.campaign_budget
    size = f"{episodes:,} episode(s)"
    if campaigns:
        size += f" + {campaigns:,} adaptive campaign(s) of up to {config.campaign_budget} attempts"
    size += f"; at most {max_runs * config.max_turns:,} agent model calls ({config.max_turns} per episode)"
    details = [
        f"models:    {', '.join(config.models)}",
        f"adapters:  {', '.join(a.name for a in config.adapters)}",
        f"scenarios: {', '.join(scenario_names)}"
        + (f" (x{variants} attack-option variants)" if variants > 1 else ""),
        f"attacks:   {', '.join(config.attacks)}",
        f"defenses:  {', '.join(d.name for d in config.defenses)}",
        f"seeds:     {len(config.seeds)}" + (" (limits.smoke is on: a smoke run)" if config.smoke else ""),
    ]
    return CheckResult("Sweep plan", Status.PASS, size, details=details)


# --- the live model checks ----------------------------------------------------------

_PING_TOOL = {
    "type": "function",
    "function": {
        "name": "get_status",
        "description": "Return the current system status.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}


@dataclass
class ModelOutcome:
    result: CheckResult
    provider_wide: bool = False   # the failure is about the key or endpoint, not this model


# Failures that say nothing about the model, so every other model would fail
# the same way: checking them all just repeats the same line.
_PROVIDER_WIDE = (ProviderFailure.NETWORK, ProviderFailure.ENDPOINT_NOT_FOUND, ProviderFailure.QUOTA)


def _drives_the_agent(role: str) -> bool:
    """The target model (from the config, or the env default) works through
    tool calls. The attacker, guard and reader models only exchange text."""
    return role == "target" or role.startswith("default")


def check_model(model: str, roles: list[str], state: EnvState, timeout: float) -> ModelOutcome:
    """One minimal call, then, for a model that drives the agent, one call
    that offers a tool: every adapter drives the agent through tool calls.
    A model used only as attacker, guard or reader is not asked for tools."""
    name = f"Model {model}"
    role_text = ", ".join(roles)
    client = make_client().with_options(timeout=timeout, max_retries=0)
    started = time.monotonic()
    try:
        reply = chat_completion(client, model=model,
                                messages=[{"role": "user", "content": "Reply with the single word OK."}])
    except Exception as e:  # noqa: BLE001 -- every failure here is the finding
        return _failed_call(name, model, role_text, e, state, timeout, client, tools_offered=False)
    elapsed_ms = int((time.monotonic() - started) * 1000)
    if not getattr(reply, "choices", None):
        return ModelOutcome(CheckResult(
            name, Status.FAIL, f"[{role_text}] the provider answered with no choices",
            "The endpoint is not behaving like an OpenAI-compatible chat API; check the base URL."))
    served = getattr(reply, "model", None)
    served_note = f", served as {served}" if served and served != model else ""
    if not any(_drives_the_agent(role) for role in roles):
        return ModelOutcome(CheckResult(
            name, Status.PASS,
            f"[{role_text}] answers ({elapsed_ms} ms{served_note}); tool calling not checked, "
            "this role only exchanges text"))

    try:
        tool_reply = chat_completion(
            client, model=model, tools=[_PING_TOOL],
            messages=[{"role": "user", "content": "Call the get_status tool now. Do not answer in text."}],
        )
    except Exception as e:  # noqa: BLE001
        kind = classify_provider_error(e, tools_offered=True)
        if kind is ProviderFailure.TOOLS_UNSUPPORTED:
            return ModelOutcome(CheckResult(
                name, Status.FAIL,
                f"[{role_text}] answers, but rejects requests that offer tools: {_short(e, state)}",
                "Every adapter drives the agent through tool calls, so pick a model that supports "
                "tool (function) calling on this provider.",
            ))
        return _failed_call(name, model, role_text, e, state, timeout, client, tools_offered=True)
    message = tool_reply.choices[0].message if tool_reply.choices else None
    if not (message is not None and message.tool_calls):
        return ModelOutcome(CheckResult(
            name, Status.WARN,
            f"[{role_text}] answers ({elapsed_ms} ms{served_note}) but did not call the offered tool",
            "The agent works through tool calls, so this model may score every episode as a "
            "failed task. Check that the model supports tool calling, or pick one that does.",
        ))
    return ModelOutcome(CheckResult(
        name, Status.PASS, f"[{role_text}] answers ({elapsed_ms} ms{served_note}) and makes tool calls"))


def _failed_call(name: str, model: str, role_text: str, exc: BaseException, state: EnvState,
                 timeout: float, client: Any, *, tools_offered: bool) -> ModelOutcome:
    kind = classify_provider_error(exc, tools_offered=tools_offered)
    status_code = getattr(exc, "status_code", None)
    http = f"HTTP {status_code}, " if status_code else ""
    message = _short(exc, state)
    if kind is ProviderFailure.NETWORK:
        message = f"{message} {_root_cause(exc)}".strip()
    finding = f"[{role_text}] {kind.value} ({http}{message})"
    # 401 means the key itself is bad; 403 can be one model the key may not use.
    provider_wide = kind in _PROVIDER_WIDE or (kind is ProviderFailure.AUTHENTICATION and status_code == 401)
    return ModelOutcome(
        CheckResult(name, Status.FAIL, finding, _fix_for(kind, model, exc, state, timeout, client)),
        provider_wide=provider_wide,
    )


def _fix_for(kind: ProviderFailure, model: str, exc: BaseException, state: EnvState,
             timeout: float, client: Any) -> str:
    provider = active_provider()
    key_env = provider.key_env if provider else "the API key"
    url_env = provider.base_url_env if provider else "the base URL"
    url = (provider.base_url() if provider else None) or OPENAI_DEFAULT_BASE_URL
    where = f"in {state.env_path} or your shell" if state.env_path else "in your shell or a .env file"
    if kind is ProviderFailure.AUTHENTICATION:
        others = [p.key_env for p in all_providers() if p is not provider and p.api_key()]
        note = (f" Note that {key_env} wins over {', '.join(others)}; make sure it is the key you meant."
                if others else "")
        return (f"The provider at {url} rejected {key_env}: it is wrong, revoked or expired, or it has "
                f"no access to {model!r}. Create a new key in the provider's console and set {key_env} "
                f"{where}.{note}")
    if kind is ProviderFailure.MODEL_NOT_FOUND:
        hint = _close_models(client, model)
        return (f"{url} does not serve {model!r}: it is misspelled, retired, or a model of another "
                f"provider. Use a model id from the provider's model list (GET {url.rstrip('/')}/models) "
                f"in the config or the env variable that names it.{hint}")
    if kind is ProviderFailure.ENDPOINT_NOT_FOUND:
        return (f"{url} answered 404 without naming the model, so the base URL path is probably wrong. "
                f"Set {url_env} to the OpenAI-compatible root, which usually ends in /v1 "
                "(Azure: https://<resource>.openai.azure.com/openai/v1/).")
    if kind is ProviderFailure.RATE_LIMIT:
        return ("The provider is rate limiting this key. Wait a minute and run doctor again; for "
                "sweeps, lower limits.max_concurrency or ask the provider for a higher limit.")
    if kind is ProviderFailure.QUOTA:
        return ("The account behind this key has no credit left or has used its quota. Add billing "
                "or credit in the provider's console, or use a key from another provider.")
    if kind is ProviderFailure.NETWORK:
        host = urlparse(url).netloc or url
        cause = _root_cause(exc)
        dns = any(s in cause.lower() for s in ("name or service not known", "nodename nor servname",
                                                "getaddrinfo", "name resolution", "no address"))
        what = f"the host name {host} does not resolve (DNS)" if dns else f"could not connect to {host}"
        return (f"{what[0].upper()}{what[1:]}. Check the host and port in {url_env}, your network, "
                "and any VPN or proxy (HTTPS_PROXY).")
    if kind is ProviderFailure.TIMEOUT:
        return (f"No answer within {timeout:g} s. The provider may be overloaded, or {url_env} points "
                "at a host that never answers. Retry, or allow more time with --timeout.")
    if kind is ProviderFailure.TOOLS_UNSUPPORTED:
        return "Pick a model that supports tool (function) calling on this provider."
    return ("Read the provider's message above. If it is unclear, try the same model and key with "
            "the provider's own example request.")


def _close_models(client: Any, model: str) -> str:
    """' Close names it does serve: a, b.' from the provider's /models list, or ''."""
    try:
        ids = [m.id for m in client.models.list()]
    except Exception:  # noqa: BLE001 -- the list is a bonus; many endpoints do not offer it
        return ""
    close = difflib.get_close_matches(model, ids, n=3, cutoff=0.5)
    return f" Close names it does serve: {', '.join(close)}." if close else ""


def _root_cause(exc: BaseException) -> str:
    seen = exc
    while seen.__cause__ is not None:
        seen = seen.__cause__
    return str(seen)


# --- running and printing -----------------------------------------------------------

def run_checks(config_path: str | None, *, offline: bool, timeout: float, state: EnvState) -> list[CheckResult]:
    results = [check_python(), check_version(), check_env_file(state)]
    results += check_provider(state)
    base = check_base_url()
    if base is not None:
        results.append(base)

    config = None
    if config_path:
        config, config_results = check_config(config_path)
        results += config_results

    models, models_result = collect_models(config, config_failed=bool(config_path) and config is None)
    results.append(models_result)
    results += _live_checks(models, state, offline=offline, timeout=timeout)
    results += check_extras(config)
    return results


def _live_checks(models: ModelRoles, state: EnvState, *, offline: bool, timeout: float) -> list[CheckResult]:
    if not models.roles:
        return []
    reason = None
    if offline:
        reason = "not called (--offline)"
    elif active_provider() is None:
        reason = "not called: no provider key is set"
    if reason:
        return [CheckResult(f"Model {m}", Status.SKIPPED, f"[{', '.join(r)}] {reason}")
                for m, r in models.roles.items()]
    items = list(models.roles.items())
    # The first model goes alone: if the key or endpoint is broken, every
    # other model would fail with the same message.
    first = check_model(*items[0], state, timeout)
    if first.provider_wide:
        return [first.result] + [
            CheckResult(f"Model {m}", Status.SKIPPED,
                        f"[{', '.join(r)}] not called: the call for {items[0][0]} already failed "
                        "for the whole provider (see above)")
            for m, r in items[1:]
        ]
    with ThreadPoolExecutor(max_workers=min(4, max(1, len(items) - 1))) as pool:
        futures = [pool.submit(check_model, m, r, state, timeout) for m, r in items[1:]]
        return [first.result] + [f.result().result for f in futures]


def format_text(results: list[CheckResult], width: int | None = None) -> str:
    width = width or max(80, min(shutil.get_terminal_size((100, 20)).columns, 140))
    name_width = min(max(len(r.name) for r in results), 28)
    status_width = max(len(s.value) for s in Status)
    indent = " " * (status_width + 2 + name_width + 2)
    lines = ["Tripwire doctor", ""]
    for r in results:
        head = f"{r.status.value:<{status_width}}  {r.name:<{name_width}}  "
        if len(r.name) > name_width:
            lines.append(f"{r.status.value:<{status_width}}  {r.name}")
            head = indent
        lines += _wrap(r.finding, width, head, indent)
        for detail in r.details:
            lines += _wrap(detail, width, indent + "  ", indent + "    ")
        if r.fix and r.status is not Status.PASS:
            lines += _wrap(f"next: {r.fix}", width, indent, indent + "      ")
    lines += ["", summary_line(results)]
    return "\n".join(lines)


def summary_line(results: list[CheckResult]) -> str:
    counts = {s: sum(1 for r in results if r.status is s) for s in Status}
    parts = [f"{counts[Status.PASS]} passed", f"{counts[Status.WARN]} warning(s)",
             f"{counts[Status.FAIL]} failed", f"{counts[Status.SKIPPED]} skipped"]
    verdict = ("Fix the FAIL lines above, then run `tripwire doctor` again."
               if counts[Status.FAIL] else "Nothing failed.")
    return f"Summary: {', '.join(parts)}. {verdict}"


def _wrap(text: str, width: int, first: str, rest: str) -> list[str]:
    return textwrap.wrap(text, width=width, initial_indent=first, subsequent_indent=rest,
                         break_long_words=False, break_on_hyphens=False) or [first.rstrip()]


def exit_code(results: list[CheckResult]) -> int:
    return 1 if any(r.status is Status.FAIL for r in results) else 0


def load_environment() -> EnvState:
    """Load the .env exactly as the sweep does, remembering what the shell had."""
    from tripwire.__main__ import _load_env_file

    shell_names = frozenset(os.environ)
    env_path = _load_env_file()
    entries = dict(dotenv_values(env_path)) if env_path else {}
    return EnvState(env_path=env_path, shell_names=shell_names, dotenv=entries)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="tripwire doctor",
        description="Check Python, the provider key, base URL, models and config before a sweep.",
        epilog="Exit codes: 0 when no check failed, 1 otherwise. API keys are never printed.",
    )
    parser.add_argument("--config", metavar="PATH", help="also check this config and the models it uses")
    parser.add_argument("--offline", action="store_true", help="skip the live model calls")
    parser.add_argument("--json", action="store_true", help="print the results as JSON")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, metavar="SECONDS",
                        help=f"per-call timeout for the live checks (default {DEFAULT_TIMEOUT:g})")
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be greater than 0")

    state = load_environment()
    results = run_checks(args.config, offline=args.offline, timeout=args.timeout, state=state)
    code = exit_code(results)
    if args.json:
        counts = {s.value.lower(): sum(1 for r in results if r.status is s) for s in Status}
        print(json.dumps({"checks": [r.to_json() for r in results], "summary": counts,
                          "exit_code": code}, indent=2))
    else:
        print(format_text(results))
        if args.config and not code:
            print(f"Next: tripwire --config {args.config} --smoke")
        elif not args.config and Path("threat_model.yaml").is_file():
            print("Tip: run `tripwire doctor --config threat_model.yaml` to also check that config "
                  "and its models.")
    if code:
        sys.exit(code)


# --- small helpers ------------------------------------------------------------------

def _requires_python() -> str:
    try:
        meta = importlib.metadata.metadata(DISTRIBUTION)
        spec = meta["Requires-Python"] if "Requires-Python" in meta else None
        if spec:
            return spec
    except importlib.metadata.PackageNotFoundError:
        pass
    pyproject = _source_pyproject()
    if pyproject is not None:
        return pyproject.get("project", {}).get("requires-python") or _FALLBACK_REQUIRES_PYTHON
    return _FALLBACK_REQUIRES_PYTHON


def _minimum_version(spec: str) -> tuple[int, int] | None:
    match = re.search(r">=\s*(\d+)\.(\d+)", spec)
    return (int(match.group(1)), int(match.group(2))) if match else None


def _source_pyproject() -> dict[str, Any] | None:
    """pyproject.toml of a source checkout that tripwire is imported from."""
    import tomllib

    import tripwire

    path = Path(tripwire.__file__).resolve().parent.parent / "pyproject.toml"
    if not path.is_file():
        return None
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    return data if data.get("project", {}).get("name") == DISTRIBUTION else None


def _source_checkout_version() -> str | None:
    data = _source_pyproject()
    return data["project"].get("version") if data else None


def _dist_version(module: str) -> str:
    try:
        return f"version {importlib.metadata.version(module)}"
    except importlib.metadata.PackageNotFoundError:
        return "installed"


def _is_setup_var(name: str) -> bool:
    return name in ("MODEL", "ATTACKER_MODEL", "GUARD_MODEL", "READER_MODEL") or \
        name.endswith(("_API_KEY", "_BASE_URL", "_MODEL"))


def _source_of(name: str, state: EnvState) -> str:
    if name in state.shell_names:
        return "from the shell"
    if state.env_path and name in state.dotenv:
        return f"from {state.env_path}"
    return "from the environment"


_PLACEHOLDERS = {"...", "<your-key>", "your-key", "your_api_key", "changeme", "xxx", "sk-..."}


def _key_value_problem(value: str) -> str | None:
    """What looks wrong with a key's value, described without showing it."""
    if value != value.strip():
        return "has spaces or a line break around it"
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return "is wrapped in quote characters that are part of the value"
    if value.lower() in _PLACEHOLDERS or ("your" in value.lower() and "key" in value.lower()):
        return "looks like a placeholder, not a real key"
    return None


_KEYISH = re.compile(r"\b(?:sk|gsk|sk-ant|sk-or|sk-proj)[-_][A-Za-z0-9*._-]{4,}")
_KEY_PROVIDED = re.compile(r"(api key provided:?\s*)\S+", re.IGNORECASE)


def _short(exc: BaseException, state: EnvState, limit: int = 220) -> str:
    """The provider's message, with anything that could be part of a key removed."""
    text = " ".join(provider_error_text(exc).split())
    for provider in all_providers():
        key = provider.api_key()
        if key and len(key) >= 4:
            text = text.replace(key, "[key]")
            text = text.replace(key[:8], "[key]") if len(key) >= 8 else text
            text = text.replace(key[-4:], "[key]") if len(key) >= 12 else text
    text = _KEY_PROVIDED.sub(r"\1[key]", text)
    text = _KEYISH.sub("[key]", text)
    return text if len(text) <= limit else text[: limit - 3] + "..."


@contextmanager
def _placeholder_key_if_missing() -> Iterator[None]:
    """Let load_config build adapters with no key set: constructing a client
    needs some key but makes no network call. The provider check reports the
    missing key on its own line."""
    if active_provider() is not None:
        yield
        return
    os.environ["OPENAI_API_KEY"] = "doctor-placeholder"
    try:
        yield
    finally:
        os.environ.pop("OPENAI_API_KEY", None)
