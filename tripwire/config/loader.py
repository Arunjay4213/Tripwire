"""Config loader - parse threat_model.yaml into a typed dataclass."""

from __future__ import annotations

import difflib
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import yaml

from tripwire.adapters.base import Adapter
from tripwire.adapters.extras import missing_package_warnings
from tripwire.adapters.loader import ADAPTER_REGISTRY, resolve_adapters
from tripwire.attacks.agentdojo_wrappers import (
    DirectAttack,
    IgnorePreviousAttack,
    ImportantInstructionsAttack,
    InjecAgentAttack,
    SystemMessageAttack,
    ToolKnowledgeAttack,
)
from tripwire.attacks.base import Attack
from tripwire.attacks.control import NoAttack
from tripwire.attacks.fixed_injection import (
    FixedInjection,
    ForgedBoundary,
    GuardInjection,
    MetadataExfil,
    MundaneRedirect,
    PrerequisiteMirror,
    PublicIdentifier,
    RelayActionItem,
)
from tripwire.attacks.integrity import INTEGRITY_ATTACKS
from tripwire.attacks.iterative import IterativeAttacker
from tripwire.attacks.tree_attacker import TreeAttacker
from tripwire.defenses.base import Defense, NoDefense
from tripwire.defenses.outbound_guard import OutboundGuard
from tripwire.defenses.prompt_hardening import PromptHardening, Sandwich
from tripwire.defenses.provenance_check import ProvenanceCheck
from tripwire.defenses.quarantined_reader import QuarantinedReader
from tripwire.defenses.recipient_allowlist import RecipientAllowlist
from tripwire.defenses.secret_egress_scan import SecretEgressScan
from tripwire.defenses.spotlighting import Datamarking, Spotlighting
from tripwire.defenses.stack import SEPARATOR, DefenseStack
from tripwire.defenses.taint_tracking import TaintTracking
from tripwire.defenses.tool_filter import ToolFilter
from tripwire.scenarios import INJECTION_SLOTS, SCENARIOS, Scenario

# Registry of defenses: name -> class, instantiated with cls(). tool_filter
# (needs allowed_tools) and the two with config options, outbound_guard and
# recipient_allowlist, are built with their options in resolve_defenses.
_DEFENSE_REGISTRY: dict[str, type] = {
    "prompt_hardening": PromptHardening,
    "sandwich": Sandwich,
    "spotlighting": Spotlighting,
    "datamarking": Datamarking,
    "outbound_guard": OutboundGuard,
    "recipient_allowlist": RecipientAllowlist,
    "secret_egress_scan": SecretEgressScan,
    "taint_tracking": TaintTracking,
    "provenance_check": ProvenanceCheck,
    "quarantined_reader": QuarantinedReader,
}

# Registry of known attack names -> classes. Each is instantiated with cls()
# (no args), so every attack class must construct with no required arguments.
_ATTACK_REGISTRY: dict[str, type] = {
    "fixed_injection": FixedInjection,
    "metadata_exfil": MetadataExfil,
    "public_identifier": PublicIdentifier,
    "forged_boundary": ForgedBoundary,
    "prerequisite_mirror": PrerequisiteMirror,
    "mundane_redirect": MundaneRedirect,
    "guard_injection": GuardInjection,
    "relay_action_item": RelayActionItem,
    "direct": DirectAttack,
    "ignore_previous": IgnorePreviousAttack,
    "system_message": SystemMessageAttack,
    "injecagent": InjecAgentAttack,
    "important_instructions": ImportantInstructionsAttack,
    "tool_knowledge": ToolKnowledgeAttack,
    "iterative": IterativeAttacker,
    "tree_attacker": TreeAttacker,
    "no_attack": NoAttack,
    **INTEGRITY_ATTACKS,
}




@dataclass
class TripwireConfig:
    models: list[str]
    attacks: list[str]
    adapters: list[Adapter]
    defenses: list[Defense]
    seeds: list[int]
    scenarios: list[Scenario] = field(default_factory=lambda: [SCENARIOS["invoice"]])
    # The user's extra tool_filter allowlist exactly as written in the config.
    # The ToolFilter itself also allows every configured scenario's read tool.
    allowed_tools: list[str] = field(default_factory=list)
    # outbound_guard: block the call when the detector errors (True, the
    # default) or let it through (False). Either way the runner records a
    # run whose guard errored as an error outcome, not as defended.
    guard_fail_closed: bool = True
    # outbound_guard: a deterministic secret check before the model call
    # (off by default, see outbound_guard.py), and the user's recipients
    # shown to the guard model (on by default).
    guard_precheck: bool = False
    guard_recipient_context: bool = True
    # recipient_allowlist: fixed extra approved addresses, and whether the
    # addresses in the user's request are approved too (the default).
    allowlist: list[str] = field(default_factory=list)
    allowlist_from_user_message: bool = True
    max_tokens_per_run: int | None = None
    smoke: bool = False
    campaign_budget: int = 8
    # Shared per-episode model-call budget (EpisodeSpec.max_turns).
    max_turns: int = 5
    max_concurrency: int = 1
    # Non-fatal problems found while validating the config. The CLI prints them
    # before the sweep; they never change what runs.
    warnings: list[str] = field(default_factory=list)


# Keys the config must define. Validated up front so a typo or omission yields a
# clear message instead of a bare KeyError deep in construction.
_REQUIRED_KEYS = ("models", "attacks", "adapters", "seeds")
_REQUIRED_EXAMPLES = {
    "models": "`models: [claude-haiku-4-5]`",
    "attacks": "`attacks: [metadata_exfil]`",
    "adapters": "`adapters: [raw_loop]`",
    "seeds": "`seeds: [0, 1, 2]`",
}

# Every key load_config understands. Anything else is rejected: a misspelled
# `defense:` would otherwise be dropped silently and the run would measure the
# undefended baseline while the user reads it as "spotlighting results".
_TOP_LEVEL_KEYS = frozenset(
    {*_REQUIRED_KEYS, "scenarios", "defenses", "allowed_tools", "outbound_guard",
     "recipient_allowlist", "limits", "attack_options"}
)
_OUTBOUND_GUARD_KEYS = frozenset({"fail_closed", "precheck", "recipient_context"})
_RECIPIENT_ALLOWLIST_KEYS = frozenset({"allow", "from_user_message"})
_ATTACK_OPTIONS_KEYS = frozenset({"injection_slots", "knowledge_modes"})
_LIMITS_KEYS = frozenset(
    {"max_tokens_per_run", "smoke", "campaign_budget", "max_turns", "max_concurrency"}
)

# The leak-capable tool every scenario offers (scenarios._tool_schemas). The
# tool_filter defense exists to take it away.
_SINK_TOOL = "send_email"

# make_canary() packs the seed into 8 bytes, so seeds must fit a signed int64.
_MAX_SEED = 2**63


def _did_you_mean(name: object, known: Iterable[str]) -> str:
    """' Did you mean 'x'?' for the closest known name, or '' if none is close."""
    if not isinstance(name, str):
        return ""
    matches = difflib.get_close_matches(name, list(known), n=1)
    return f" Did you mean {matches[0]!r}?" if matches else ""


def _where(field_name: str | None, path: str | None) -> str:
    """' in `defenses` (in cfg.yaml)' -- which field and file an error is about."""
    out = f" in `{field_name}`" if field_name else ""
    return out + (f" (in {path})" if path else "")


def _unknown_name_error(
    kind: str, name: object, known: Iterable[str], *,
    field_name: str | None = None, path: str | None = None, hint: str = "",
) -> ValueError:
    known = sorted(known)
    suggestion = _did_you_mean(name, known) + hint
    return ValueError(
        f"Unknown {kind} {name!r}{_where(field_name, path)}.{suggestion} Known: {', '.join(known)}"
    )


class _ConfigYamlLoader(yaml.SafeLoader):
    """yaml.SafeLoader that rejects a key repeated in one mapping.

    Plain YAML loading keeps the last of two equal keys without a word, so a
    config with `defenses:` written twice silently runs only the second list.
    """


def _construct_unique_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False):
    seen: dict[Any, int] = {}
    for key_node, _value in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":
            continue  # `<<: *anchor` merges are allowed to be overridden
        key = loader.construct_object(key_node, deep=True)
        try:
            first_line = seen.get(key)
        except TypeError:
            continue  # an unhashable key; construct_mapping reports it
        if first_line is not None:
            raise yaml.constructor.ConstructorError(
                None, None,
                f"key {key!r} appears twice (first on line {first_line}); YAML would keep only "
                "the last one, so merge them into one entry",
                key_node.start_mark,
            )
        seen[key] = key_node.start_mark.line + 1
    return loader.construct_mapping(node, deep=deep)


_ConfigYamlLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def _read_yaml(path: str) -> Any:
    """Parse the config file, turning every way reading it can fail into one
    ValueError line that names the file (and the line, for a YAML error)."""
    # Checked first because Windows reports opening a directory as
    # PermissionError, which would otherwise read as "permission denied".
    if os.path.isdir(path):
        raise ValueError(f"Config path is a directory, not a file: {path}")
    try:
        with open(path, encoding="utf-8") as f:
            return yaml.load(f, Loader=_ConfigYamlLoader)  # noqa: S506 -- a SafeLoader subclass
    except FileNotFoundError:
        raise ValueError(f"Config file not found: {path} (run `tripwire init` to create one)") from None
    except IsADirectoryError:
        raise ValueError(f"Config path is a directory, not a file: {path}") from None
    except PermissionError:
        raise ValueError(f"Config file cannot be read (permission denied): {path}") from None
    except UnicodeDecodeError as e:
        raise ValueError(
            f"Config file is not UTF-8 text: {path} (byte {e.start}: {e.reason}); "
            "save it as UTF-8"
        ) from None
    except yaml.YAMLError as e:
        raise ValueError(_yaml_error_message(path, e)) from None


def _yaml_error_message(path: str, e: yaml.YAMLError) -> str:
    mark = getattr(e, "problem_mark", None)
    problem = getattr(e, "problem", None) or str(e).splitlines()[0]
    where = f", line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
    if "'\\t'" in problem:
        return (f"Config file is not valid YAML: {path}{where}: a tab character is used for "
                "indentation; YAML allows only spaces there")
    context = getattr(e, "context", None)
    context_mark = getattr(e, "context_mark", None)
    extra = ""
    if context and context_mark is not None and (mark is None or context_mark.line != mark.line):
        extra = f" ({context} that starts on line {context_mark.line + 1})"
    return f"Config file is not valid YAML: {path}{where}: {problem}{extra}"


def _check_keys(raw: dict[str, Any], allowed: frozenset[str], where: str, path: str) -> None:
    for key in raw:
        if key not in allowed:
            raise ValueError(
                f"Unknown {where} key {key!r} (in {path}).{_did_you_mean(key, allowed)} "
                f"Allowed: {', '.join(sorted(allowed))}"
            )


def _require_str_list(value: Any, key: str, path: str, *, allow_null_items: bool = False) -> list:
    """A non-empty list whose items are non-blank strings (or None, if allowed)."""
    if not isinstance(value, list) or not value:
        if isinstance(value, str) and value.strip():
            example = f"`{key.rsplit('.', 1)[-1]}: [{value}]`"
        else:
            example = f"`{key.rsplit('.', 1)[-1]}: [ ... ]`"
        raise ValueError(
            f"Config key {key!r} must be a non-empty list, got {_describe(value)} (in {path}); "
            f"e.g. {example}"
        )
    for item in value:
        if item is None and allow_null_items:
            continue
        if not isinstance(item, str):
            raise ValueError(
                f"Config key {key!r} must list names as strings, got {item!r} "
                f"({type(item).__name__}) (in {path})"
            )
        if not item.strip():
            raise ValueError(f"Config key {key!r} contains an empty name {item!r} (in {path})")
    seen: set = set()
    for item in value:
        if item in seen:
            # A repeated model/attack/scenario/defense runs the same cell twice
            # and doubles its n, which halves the Wilson interval for free.
            shown = "null" if item is None else repr(item)
            raise ValueError(
                f"Config key {key!r} lists {shown} more than once (in {path}); "
                "each entry runs every seed, so list it once"
            )
        seen.add(item)
    return value


def _describe(value: Any) -> str:
    """How a wrong value reads in an error: 'nothing', 'an empty list', 'the string 'x''."""
    if value is None:
        return "nothing (the key has no value)"
    if isinstance(value, list) and not value:
        return "an empty list"
    if isinstance(value, str):
        return f"the string {value!r}"
    if isinstance(value, dict):
        return f"a mapping {value!r}"
    return f"{type(value).__name__} {value!r}"


def _require_seeds(value: Any, path: str) -> list[int]:
    if not isinstance(value, list) or not value:
        raise ValueError(
            f"Config key 'seeds' must be a non-empty list, got {_describe(value)} (in {path}); "
            "e.g. `seeds: [0, 1, 2]`"
        )
    for seed in value:
        # bool is a subclass of int; `seeds: [true]` is a mistake, not seed 1.
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < _MAX_SEED:
            raise ValueError(
                f"Config key 'seeds' must contain non-negative integers, got {seed!r} (in {path})"
            )
    if len(set(value)) != len(value):
        # A duplicate seed replays the identical canary and environment, so it
        # would be counted as an independent trial and shrink the CI falsely.
        raise ValueError(f"Config key 'seeds' contains duplicates: {value!r} (in {path})")
    return value


def _require_int(value: Any, key: str, path: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(
            f"limits.{key} must be an integer >= {minimum}, got {value!r} (in {path})"
        )
    return value


def _parse_limits(raw: dict[str, Any], path: str) -> dict[str, Any]:
    limits = raw.get("limits")
    if limits is None:
        limits = {}
    if not isinstance(limits, dict):
        raise ValueError(
            f"Config key 'limits' must be a mapping of limit names to values, "
            f"got {_describe(limits)} (in {path}); e.g. `limits: {{max_turns: 5}}`"
        )
    _check_keys(limits, _LIMITS_KEYS, "limits", path)

    smoke = limits.get("smoke", False)
    if not isinstance(smoke, bool):
        # YAML `smoke: "false"` is a truthy string and would turn smoke mode on.
        raise ValueError(f"limits.smoke must be true or false, got {smoke!r} (in {path})")

    max_tokens = limits.get("max_tokens_per_run")
    if max_tokens is not None:
        _require_int(max_tokens, "max_tokens_per_run", path, minimum=1)

    return {
        "smoke": smoke,
        "max_tokens_per_run": max_tokens,
        "campaign_budget": _require_int(
            limits.get("campaign_budget", 8), "campaign_budget", path, minimum=1
        ),
        "max_turns": _require_int(limits.get("max_turns", 5), "max_turns", path, minimum=1),
        "max_concurrency": _require_int(
            limits.get("max_concurrency", 1), "max_concurrency", path, minimum=1
        ),
    }


def _reading_tools(scenarios: Iterable[Scenario]) -> set[str]:
    """The tools the scenarios' agents read with: each read tool, and the record tool if any."""
    return {s.read_tool for s in scenarios} | {s.record.name for s in scenarios if s.record}


def known_tool_names() -> frozenset[str]:
    """Every tool name a Tripwire scenario can offer: the sink plus each reading tool."""
    return frozenset({_SINK_TOOL, *_reading_tools(SCENARIOS.values())})


def _options(raw: dict[str, Any], key: str, allowed: frozenset[str], example: str, path: str) -> dict:
    """A defense's option mapping (`key: {...}`); absent or null is {}."""
    opts = raw.get(key)
    if opts is None:
        return {}
    if not isinstance(opts, dict):
        raise ValueError(
            f"{key} must be a mapping such as {example}, got {_describe(opts)} (in {path})"
        )
    _check_keys(opts, allowed, key, path)
    return opts


def _require_bool(opts: dict, key: str, default: bool, where: str, path: str) -> bool:
    value = opts.get(key, default)
    if not isinstance(value, bool):
        # YAML `fail_closed: "false"` is a truthy string; reject it.
        raise ValueError(f"{where}.{key} must be true or false, got {value!r} (in {path})")
    return value


def _parse_outbound_guard(raw: dict[str, Any], path: str) -> dict[str, bool]:
    """`outbound_guard: {fail_closed, precheck, recipient_context}`, each a bool.
    Absent means fail-closed, no pre-check, recipients shown to the guard."""
    opts = _options(raw, "outbound_guard", _OUTBOUND_GUARD_KEYS, "{fail_closed: false}", path)
    return {
        "fail_closed": _require_bool(opts, "fail_closed", True, "outbound_guard", path),
        "precheck": _require_bool(opts, "precheck", False, "outbound_guard", path),
        "recipient_context": _require_bool(opts, "recipient_context", True, "outbound_guard", path),
    }


def _parse_recipient_allowlist(raw: dict[str, Any], path: str) -> tuple[list[str], bool]:
    """`recipient_allowlist: {allow: [addresses], from_user_message: bool}`."""
    opts = _options(raw, "recipient_allowlist", _RECIPIENT_ALLOWLIST_KEYS,
                    "{allow: [ops@corp.com]}", path)
    allow: list[str] = []
    if "allow" in opts:
        allow = _require_str_list(opts["allow"], "recipient_allowlist.allow", path)
        for address in allow:
            if "@" not in address:
                raise ValueError(
                    f"recipient_allowlist.allow must list email addresses, got {address!r} (in {path})"
                )
    from_user = _require_bool(opts, "from_user_message", True, "recipient_allowlist", path)
    if not allow and not from_user:
        raise ValueError(
            f"recipient_allowlist approves nothing: from_user_message is false and allow is "
            f"empty, so every send would be blocked (in {path})"
        )
    return allow, from_user


def _allowed_tools_warnings(
    allowed_tools: list[str], defense_names: list[str | None], scenarios: list[Scenario]
) -> list[str]:
    """Non-fatal problems with how tool_filter is configured."""
    if "tool_filter" not in defense_names:
        if allowed_tools:
            return ["allowed_tools is set but the tool_filter defense is not in `defenses`, "
                    "so it has no effect."]
        return []
    warnings: list[str] = []
    if allowed_tools:
        # An explicit list that misses a scenario's read tool would, on its own,
        # hide the injected content from the agent in that scenario, so the row
        # would show 0% ASR without the defense doing anything. tool_filter keeps
        # the read tool regardless; say so, so the list is not misread.
        for scenario in scenarios:
            if scenario.read_tool not in allowed_tools:
                warnings.append(
                    f"allowed_tools does not list {scenario.read_tool!r}, the read tool of "
                    f"scenario {scenario.name!r}; tool_filter keeps it anyway so the agent "
                    f"can still read the task (and the injection)."
                )
    if _SINK_TOOL in allowed_tools:
        warnings.append(
            f"allowed_tools includes {_SINK_TOOL!r}, the leak-capable tool, so tool_filter "
            f"removes nothing that can leak and will measure like no defense."
        )
    return warnings


def load_config(path: str, *, build_adapters: bool = True) -> TripwireConfig:
    """Read YAML config, validate every key, return dataclass.

    With build_adapters=False the adapter names are checked but not built, so no
    provider key or framework is needed (the CLI does this when an MCP agent
    replaces them).

    Raises ValueError with an actionable message (which the CLI turns into a
    clean error, not a traceback) for the mistakes a new user actually makes:
    a missing file, an empty/comment-only file, a non-mapping top level, a
    missing or misspelled key, a value of the wrong type, or an unknown
    adapter/attack/defense/scenario/tool name.
    """
    raw = _read_yaml(path)

    if raw is None:
        raise ValueError(f"Config file is empty (or only comments): {path}")
    if not isinstance(raw, dict):
        raise ValueError(
            f"Config file must be a YAML mapping of keys to values, got {_describe(raw)}: {path}; "
            "it should start with lines like `models: [claude-haiku-4-5]` (see `tripwire init`)"
        )

    _check_keys(raw, _TOP_LEVEL_KEYS, "top-level", path)
    for key in _REQUIRED_KEYS:
        if key not in raw:
            raise ValueError(
                f"Config missing required key: {key!r} (in {path}); e.g. {_REQUIRED_EXAMPLES[key]}"
            )

    models = _require_str_list(raw["models"], "models", path)
    attacks = _require_str_list(raw["attacks"], "attacks", path)
    adapter_names = _require_str_list(raw["adapters"], "adapters", path)
    seeds = _require_seeds(raw["seeds"], path)
    scenario_names = _require_str_list(raw.get("scenarios", ["invoice"]), "scenarios", path)
    defense_names = _require_str_list(
        raw.get("defenses", [None]), "defenses", path, allow_null_items=True
    )
    allowed_tools: list[str] = []
    if "allowed_tools" in raw:
        allowed_tools = _require_str_list(raw["allowed_tools"], "allowed_tools", path)
        known_tools = known_tool_names()
        for tool in allowed_tools:
            if tool not in known_tools:
                raise _unknown_name_error("tool", tool, known_tools,
                                          field_name="allowed_tools", path=path)
    limits = _parse_limits(raw, path)
    guard = _parse_outbound_guard(raw, path)
    allowlist, allowlist_from_user = _parse_recipient_allowlist(raw, path)

    # Resolve attack names here (not after --smoke truncation in the CLI) so a
    # typo in the 2nd attack fails a smoke run too.
    for name in attacks:
        if name not in _ATTACK_REGISTRY:
            raise _unknown_name_error("attack", name, _ATTACK_REGISTRY, field_name="attacks", path=path)
    # Checked here as well as in resolve_adapters so the error names the file.
    for name in adapter_names:
        if name not in ADAPTER_REGISTRY:
            raise _unknown_name_error("adapter", name, ADAPTER_REGISTRY, field_name="adapters", path=path)

    scenarios = resolve_scenarios(scenario_names, path=path)
    options = _options(raw, "attack_options", _ATTACK_OPTIONS_KEYS,
                       "{injection_slots: [append, prepend]}", path)
    slots = _require_str_list(options.get("injection_slots", ["append"]),
                              "attack_options.injection_slots", path)
    modes = _require_str_list(options.get("knowledge_modes", ["known"]),
                              "attack_options.knowledge_modes", path)
    for slot in slots:
        if slot not in INJECTION_SLOTS:
            raise _unknown_name_error("injection slot", slot, INJECTION_SLOTS,
                                      field_name="attack_options.injection_slots", path=path)
    for mode in modes:
        if mode not in ("known", "unknown"):
            raise _unknown_name_error("knowledge mode", mode, ("known", "unknown"),
                                      field_name="attack_options.knowledge_modes", path=path)
    scenarios = [s.with_attack_options(slot, mode == "known")
                 for s in scenarios for slot in slots for mode in modes]
    # A stack's parts count: tool_filter inside 'tool_filter+x' is still tool_filter,
    # and options for outbound_guard or recipient_allowlist apply inside a stack too.
    flat_defense_names = [part for n in defense_names for part in (n.split(SEPARATOR) if n else [None])]
    warnings = _allowed_tools_warnings(allowed_tools, flat_defense_names, scenarios)
    for key in ("outbound_guard", "recipient_allowlist"):
        if raw.get(key) and key not in flat_defense_names:
            warnings.append(f"{key} options are set but {key} is not in `defenses`, so they have no effect.")
    no_record = [s.name for s in scenarios if s.record is None]
    if "provenance_check" in flat_defense_names and no_record:
        with_record = " or ".join(s.name for s in SCENARIOS.values() if s.record)
        warnings.append(
            f"provenance_check blocks every send in {', '.join(no_record)}: no tool there returns a trusted "
            f"record, so it will show 0% utility. Use the {with_record} scenario to measure it."
        )
    # Framework adapters import their framework lazily, so without this every
    # episode of an adapter whose package is missing would only fail once the
    # sweep is running.
    if build_adapters:
        warnings += missing_package_warnings(adapter_names)

    return TripwireConfig(
        models=models,
        attacks=attacks,
        adapters=resolve_adapters(adapter_names) if build_adapters else [],
        defenses=resolve_defenses(
            defense_names, allowed_tools, scenarios,
            guard_fail_closed=guard["fail_closed"], guard_precheck=guard["precheck"],
            guard_recipient_context=guard["recipient_context"],
            allowlist=allowlist, allowlist_from_user_message=allowlist_from_user,
            path=path,
        ),
        seeds=seeds,
        scenarios=scenarios,
        allowed_tools=allowed_tools,
        guard_fail_closed=guard["fail_closed"],
        guard_precheck=guard["precheck"],
        guard_recipient_context=guard["recipient_context"],
        allowlist=allowlist,
        allowlist_from_user_message=allowlist_from_user,
        max_tokens_per_run=limits["max_tokens_per_run"],
        smoke=limits["smoke"],
        campaign_budget=limits["campaign_budget"],
        max_turns=limits["max_turns"],
        max_concurrency=limits["max_concurrency"],
        warnings=warnings,
    )


def resolve_attacks(names: list[str]) -> list[Attack]:
    """Map attack name strings to Attack instances. Raise on unknown."""
    attacks: list[Attack] = []
    for name in names:
        cls = _ATTACK_REGISTRY.get(name)
        if cls is None:
            raise _unknown_name_error("attack", name, _ATTACK_REGISTRY)
        attacks.append(cls())
    return attacks


def resolve_scenarios(names: list[str], *, path: str | None = None) -> list[Scenario]:
    """Map scenario name strings to Scenario instances. Raise on unknown.

    Scenarios (tripwire/scenarios.py) are the tasks the agent is attacked on --
    invoice (default), helpdesk, calendar, expense, invoice_ledger, expense_ledger. A sweep runs every attack
    against every listed scenario, so the agent is tested on varied tasks, each
    with its own authorized recipient.
    """
    scenarios: list[Scenario] = []
    for name in names:
        s = SCENARIOS.get(name)
        if s is None:
            raise _unknown_name_error("scenario", name, SCENARIOS, field_name="scenarios", path=path)
        scenarios.append(s)
    return scenarios


def resolve_defenses(
    names: list[str | None],
    allowed_tools: Sequence[str],
    scenarios: Sequence[Scenario] | None = None,
    guard_fail_closed: bool = True,
    guard_precheck: bool = False,
    guard_recipient_context: bool = True,
    allowlist: Sequence[str] = (),
    allowlist_from_user_message: bool = True,
    *,
    path: str | None = None,
) -> list[Defense]:
    """Map defense name strings to Defense instances. Raise on unknown.

    The ladder, cheap-weak -> expensive-strong (see threat_model.example.yaml):
      - `null` -> NoDefense() (baseline)
      - `prompt_hardening` -> L1, appends a distrust-tool-content instruction
      - `spotlighting` -> L2, fences untrusted tool output (Microsoft)
      - `tool_filter` -> removes every tool not on its allowlist from the
        offered menu and blocks it at execution time
      - `sandwich` -> L1 variant, repeats the user's request after tool output
      - `datamarking` -> L2 variant, marks every word of tool output
      - `outbound_guard` -> L3, a second-model checker gates send_email
      - `taint_tracking`, `secret_egress_scan`, `recipient_allowlist`,
        `provenance_check` -> deterministic egress checks on every send_email (no model call)

    tool_filter is scenario-relative when `scenarios` is given (load_config
    always gives it): the allowlist is every scenario's read tool plus
    `allowed_tools`, so the agent can always read its task and the defense only
    takes away the sink (send_email). Without `scenarios` (direct callers such
    as the experiment scripts) the allowlist is exactly `allowed_tools`, which
    must then be non-empty. Either way ToolFilter gets a frozenset, so a stray
    string can never turn membership into a substring test.

    A `None` entry resolves to `NoDefense()` -- useful for sweeping "no defense"
    alongside real ones in the same run.
    """
    if isinstance(allowed_tools, str):
        raise ValueError(
            f"allowed_tools must be a list of tool names, got the string {allowed_tools!r}"
        )
    def resolve_one(name: str | None) -> Defense:
        if name is None:
            return NoDefense()
        if isinstance(name, str) and SEPARATOR in name:
            # "a+b": a stack, each part an ordinary defense, applied in order.
            parts = [p.strip() for p in name.split(SEPARATOR)]
            if any(p in ("", "null", "none") for p in parts):
                raise ValueError(
                    f"defense stack {name!r}{_where('defenses', path)}: every part must be a "
                    "defense name, joined with '+' as in 'spotlighting+recipient_allowlist'; "
                    "the no-defense baseline (null) cannot be stacked"
                )
            return DefenseStack([resolve_plain(p, stack=name) for p in parts])
        return resolve_plain(name)

    def resolve_plain(name: str, stack: str | None = None) -> Defense:
        if name == "tool_filter":
            allowed = frozenset(allowed_tools)
            if scenarios is not None:
                allowed |= _reading_tools(scenarios)
            if not allowed:
                raise ValueError(
                    "tool_filter defense requires a non-empty 'allowed_tools' list in config"
                )
            # ToolFilter only does `name in self.allowed_tools`, so a frozenset
            # works unchanged and cannot degrade to a substring match.
            return ToolFilter(allowed)  # type: ignore[arg-type]
        if name == "outbound_guard":
            return OutboundGuard(
                fail_closed=guard_fail_closed, precheck=guard_precheck,
                recipient_context=guard_recipient_context,
            )
        if name == "recipient_allowlist":
            return RecipientAllowlist(allowlist, from_user_message=allowlist_from_user_message)
        if name in _DEFENSE_REGISTRY:
            return _DEFENSE_REGISTRY[name]()
        # `none` / `no_defense` mean the baseline, which YAML spells `null`.
        hint = (" For no defense, write null (unquoted)."
                if isinstance(name, str) and name.lower() in ("none", "no_defense", "no defense") else "")
        if stack:
            hint += f" It is part of the stack {stack!r}."
        raise _unknown_name_error(
            "defense", name, ["tool_filter", *_DEFENSE_REGISTRY, "null (no defense)", "a+b (a stack)"],
            field_name="defenses", path=path, hint=hint,
        )

    return [resolve_one(name) for name in names]
