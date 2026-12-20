"""Tests for load_config error handling - the mistakes a fresh user makes.

Each bad config should raise ValueError with an actionable message (the CLI
turns these into a clean one-line error, not a traceback), and a valid config
should still load. Fully offline; a dummy provider key lets resolve_adapters
construct its client without a network call.
"""

import pytest

from tripwire.config.loader import load_config
from tripwire.scenarios import SCENARIOS

_VALID = "models: [m]\nattacks: [direct]\nadapters: [raw_loop]\nseeds: [0]\n"


def _write(tmp_path, text: str) -> str:
    p = tmp_path / "cfg.yaml"
    p.write_text(text)
    return str(p)


def test_missing_config_file_raises_clear_error():
    with pytest.raises(ValueError, match="not found"):
        load_config("/no/such/config.yaml")


def test_empty_config_file_raises_clear_error(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        load_config(_write(tmp_path, ""))


def test_non_mapping_top_level_raises_clear_error(tmp_path):
    with pytest.raises(ValueError, match="mapping"):
        load_config(_write(tmp_path, "- just\n- a\n- list\n"))


@pytest.mark.parametrize("missing", ["models", "attacks", "adapters", "seeds"])
def test_missing_required_key_names_the_key(tmp_path, missing):
    lines = [ln for ln in _VALID.splitlines() if not ln.startswith(f"{missing}:")]
    with pytest.raises(ValueError, match=missing):
        load_config(_write(tmp_path, "\n".join(lines) + "\n"))


@pytest.mark.parametrize("scalar_line", ["seeds: 5", "models: gpt-4o-mini"])
def test_scalar_where_list_expected_raises_clear_error(tmp_path, scalar_line):
    """A scalar where a list is required (e.g. `seeds: 5`) must fail at load
    with a clear message, not a cryptic TypeError deep in run_sweep."""
    key = scalar_line.split(":")[0]
    lines = [ln for ln in _VALID.splitlines() if not ln.startswith(f"{key}:")]
    text = "\n".join(lines) + f"\n{scalar_line}\n"
    with pytest.raises(ValueError, match="non-empty list"):
        load_config(_write(tmp_path, text))


def test_unknown_adapter_name_raises_value_error(tmp_path):
    text = _VALID.replace("adapters: [raw_loop]", "adapters: [nope]")
    with pytest.raises(ValueError, match="Unknown adapter"):
        load_config(_write(tmp_path, text))


def test_valid_config_loads(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    cfg = load_config(_write(tmp_path, _VALID))
    assert cfg.models == ["m"]
    assert cfg.attacks == ["direct"]
    assert [a.name for a in cfg.adapters] == ["raw_loop"]


# --- unknown keys --------------------------------------------------------------

@pytest.mark.parametrize(
    "line, suggestion",
    [("defense: [spotlighting]", "defenses"), ("scenario: [helpdesk]", "scenarios")],
)
def test_misspelled_top_level_key_raises_with_suggestion(tmp_path, line, suggestion):
    """Regression: `defense:` was silently ignored and the run measured the
    undefended baseline while being read as spotlighting results."""
    with pytest.raises(ValueError, match=f"Did you mean '{suggestion}'"):
        load_config(_write(tmp_path, _VALID + line + "\n"))


def test_misspelled_limits_key_raises_with_suggestion(tmp_path):
    text = _VALID + "limits:\n  campain_budget: 4\n"
    with pytest.raises(ValueError, match="Did you mean 'campaign_budget'"):
        load_config(_write(tmp_path, text))


def test_misspelled_defense_name_raises_with_suggestion(tmp_path):
    text = _VALID + "defenses: [spotlightng]\n"
    with pytest.raises(ValueError, match="Did you mean 'spotlighting'"):
        load_config(_write(tmp_path, text))


def test_misspelled_attack_is_caught_at_load_not_after_smoke(tmp_path):
    """The 2nd attack is dropped by --smoke, so it must be validated at load."""
    text = _VALID.replace("attacks: [direct]", "attacks: [direct, mundane_redirct]")
    with pytest.raises(ValueError, match="Did you mean 'mundane_redirect'"):
        load_config(_write(tmp_path, text))


# --- optional keys are type-checked ----------------------------------------------

@pytest.mark.parametrize(
    "extra, match",
    [
        ("limits: 5\n", "'limits' must be a mapping"),
        ("limits:\n  smoke: \"false\"\n", "smoke must be true or false"),
        ("limits:\n  campaign_budget: \"8\"\n", "campaign_budget must be an integer"),
        ("limits:\n  campaign_budget: 0\n", "campaign_budget must be an integer >= 1"),
        ("limits:\n  max_turns: 0\n", "max_turns must be an integer >= 1"),
        ("limits:\n  max_turns: true\n", "max_turns must be an integer"),
        ("defenses:\n", "'defenses' must be a non-empty list"),
        ("defenses: []\n", "'defenses' must be a non-empty list"),
        ("scenarios:\n", "'scenarios' must be a non-empty list"),
        ("scenarios: [invoice, 3]\n", "must list names as strings"),
        ("allowed_tools: send_email\n", "'allowed_tools' must be a non-empty list"),
        ("allowed_tools: [read_inbx]\n", "Did you mean 'read_inbox'"),
    ],
)
def test_bad_optional_values_raise_clear_errors(tmp_path, extra, match):
    with pytest.raises(ValueError, match=match):
        load_config(_write(tmp_path, _VALID + extra))


@pytest.mark.parametrize("seeds", ["['0']", "[-1]", "[true]", "[0, 0]", "[1.5]"])
def test_bad_seeds_raise(tmp_path, seeds):
    text = _VALID.replace("seeds: [0]", f"seeds: {seeds}")
    with pytest.raises(ValueError, match="seeds"):
        load_config(_write(tmp_path, text))


def test_limits_are_parsed_with_defaults(tmp_path):
    cfg = load_config(_write(tmp_path, _VALID))
    assert (cfg.smoke, cfg.campaign_budget, cfg.max_turns, cfg.max_tokens_per_run) == (
        False, 8, 5, None,
    )
    cfg = load_config(_write(tmp_path, _VALID + "limits:\n  max_turns: 7\n  smoke: true\n"))
    assert cfg.max_turns == 7
    assert cfg.smoke is True


def test_null_defense_entry_is_no_defense(tmp_path):
    cfg = load_config(_write(tmp_path, _VALID + "defenses: [null, spotlighting]\n"))
    assert [d.name for d in cfg.defenses] == ["no_defense", "spotlighting"]


# --- tool_filter is scenario-relative ------------------------------------------

_ALL_SCENARIOS = "scenarios: [invoice, helpdesk, calendar, expense]\n"


def _tool_filter(cfg):
    return next(d for d in cfg.defenses if d.name == "tool_filter")


def test_tool_filter_keeps_every_scenario_read_tool_and_drops_the_sink(tmp_path):
    cfg = load_config(_write(tmp_path, _VALID + _ALL_SCENARIOS + "defenses: [tool_filter]\n"))
    tf = _tool_filter(cfg)
    assert isinstance(tf.allowed_tools, frozenset)
    for scenario in cfg.scenarios:
        names = [t["function"]["name"] for t in tf.filter_tool_calls(scenario.tool_schemas())]
        assert names == [scenario.read_tool]
        assert tf.check_tool_call(scenario.read_tool, {})[0] is True
        assert tf.check_tool_call("send_email", {"to": "x", "body": "y"})[0] is False
    assert cfg.warnings == []


def test_explicit_allowlist_missing_a_read_tool_warns_but_keeps_it(tmp_path):
    text = _VALID + _ALL_SCENARIOS + "defenses: [tool_filter]\nallowed_tools: [read_inbox]\n"
    cfg = load_config(_write(tmp_path, text))
    tf = _tool_filter(cfg)
    assert tf.check_tool_call("read_ticket", {})[0] is True
    joined = "\n".join(cfg.warnings)
    for tool in ("read_ticket", "read_calendar", "read_document"):
        assert tool in joined
    assert "'read_inbox'" not in joined


def test_allowlisting_the_sink_warns(tmp_path):
    text = _VALID + "defenses: [tool_filter]\nallowed_tools: [read_inbox, send_email]\n"
    cfg = load_config(_write(tmp_path, text))
    assert any("leak-capable" in w for w in cfg.warnings)


def test_allowed_tools_without_tool_filter_warns(tmp_path):
    cfg = load_config(_write(tmp_path, _VALID + "allowed_tools: [read_inbox]\n"))
    assert any("no effect" in w for w in cfg.warnings)


@pytest.mark.parametrize(
    "path", ["tripwire/config/threat_model.example.yaml", "tripwire/config/ci.example.yaml"]
)
def test_example_configs_load_without_warnings(path):
    assert load_config(path).warnings == []


def test_ci_config_gates_on_an_allowlist_that_keeps_the_legitimate_send():
    """The CI gate's defense must block every scenario's decoy (so ASR is 0
    regardless of sampling) and still approve the user's own recipient (so the
    gated agent does its job, unlike tool_filter)."""
    from tripwire.defenses.base import bind_defense

    cfg = load_config("tripwire/config/ci.example.yaml")
    (allowlist,) = [d for d in cfg.defenses if d.name == "recipient_allowlist"]
    for scenario in SCENARIOS.values():
        bind_defense(allowlist, scenario.defense_context("0" * 32))
        (legit,) = scenario.authorized_recipients
        assert allowlist.check_tool_call("send_email", {"to": legit, "body": "x"})[0] is True
        assert allowlist.check_tool_call(
            "send_email", {"to": scenario.decoy_recipient, "body": "x"})[0] is False


def test_example_config_keeps_the_read_tool_under_tool_filter():
    """Regression: allowed_tools: [read_inbox] stripped the read tool from
    helpdesk/calendar/expense, so those rows measured an agent that could not
    read the injection at all."""
    cfg = load_config("tripwire/config/threat_model.example.yaml")
    tf = _tool_filter(cfg)
    for scenario in cfg.scenarios:
        offered = [t["function"]["name"] for t in tf.filter_tool_calls(scenario.tool_schemas())]
        assert scenario.read_tool in offered
        assert "send_email" not in offered
        assert tf.check_tool_call(scenario.read_tool, {})[0] is True


def test_max_concurrency_parsed_and_validated(tmp_path):
    from tripwire.config.loader import load_config

    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "models: [m]\nattacks: [direct]\nadapters: [raw_loop]\nseeds: [0]\n"
        "limits: {max_concurrency: 8}\n"
    )
    assert load_config(str(cfg)).max_concurrency == 8

    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "models: [m]\nattacks: [direct]\nadapters: [raw_loop]\nseeds: [0]\n"
        "limits: {max_concurrency: 0}\n"
    )
    import pytest
    with pytest.raises(ValueError, match="max_concurrency"):
        load_config(str(bad))


# --- outbound_guard options -------------------------------------------------------

def test_outbound_guard_fail_closed_is_the_default_and_configurable(tmp_path):
    base = "models: [m]\nattacks: [direct]\nadapters: [raw_loop]\nseeds: [0]\ndefenses: [outbound_guard]\n"
    cfg = tmp_path / "default.yaml"
    cfg.write_text(base)
    assert load_config(str(cfg)).defenses[0].fail_closed is True

    cfg.write_text(base + "outbound_guard:\n  fail_closed: false\n")
    config = load_config(str(cfg))
    assert config.guard_fail_closed is False
    assert config.defenses[0].fail_closed is False


def test_outbound_guard_hardening_options_default_and_override(tmp_path):
    base = _VALID + "defenses: [outbound_guard]\n"
    guard = load_config(_write(tmp_path, base)).defenses[0]
    assert (guard.precheck, guard.recipient_context) == (False, True)
    guard = load_config(_write(
        tmp_path, base + "outbound_guard:\n  precheck: true\n  recipient_context: false\n"
    )).defenses[0]
    assert (guard.precheck, guard.recipient_context) == (True, False)


def test_recipient_allowlist_options(tmp_path):
    base = _VALID + "defenses: [recipient_allowlist]\n"
    cfg = load_config(_write(tmp_path, base + "recipient_allowlist:\n  allow: [Ops@Corp.com]\n"))
    (allowlist,) = cfg.defenses
    assert allowlist.static_allow == {"ops@corp.com"} and allowlist.from_user_message is True
    assert cfg.warnings == []


def test_defense_options_without_the_defense_warn(tmp_path):
    cfg = load_config(_write(tmp_path, _VALID + "recipient_allowlist:\n  allow: [a@b.com]\n"))
    assert any("recipient_allowlist options" in w and "no effect" in w for w in cfg.warnings)


@pytest.mark.parametrize("defenses, block", [
    ("[spotlighting+outbound_guard]", "outbound_guard:\n  precheck: true\n"),
    ("[recipient_allowlist+secret_egress_scan]", "recipient_allowlist:\n  allow: [a@b.com]\n"),
])
def test_defense_options_for_a_stack_member_do_not_warn(tmp_path, defenses, block):
    # The options apply to the stacked defense, so warning they "have no effect" is wrong.
    cfg = load_config(_write(tmp_path, _VALID + f"defenses: {defenses}\n" + block))
    assert cfg.warnings == []


@pytest.mark.parametrize("block, match", [
    ("outbound_guard: yes\n", "must be a mapping"),
    ("outbound_guard:\n  fail_closed: \"false\"\n", "must be true or false"),
    ("outbound_guard:\n  fail_open: true\n", "Unknown outbound_guard key"),
    ("outbound_guard:\n  precheck: 1\n", "must be true or false"),
    ("recipient_allowlist: [a@b.com]\n", "must be a mapping"),
    ("recipient_allowlist:\n  allow: [not-an-address]\n", "email addresses"),
    ("recipient_allowlist:\n  allow: a@b.com\n", "non-empty list"),
    ("recipient_allowlist:\n  from_user_message: false\n", "approves nothing"),
    ("recipient_allowlist:\n  allowed: [a@b.com]\n", "Unknown recipient_allowlist key"),
])
def test_bad_outbound_guard_options_raise_clear_errors(tmp_path, block, match):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("models: [m]\nattacks: [direct]\nadapters: [raw_loop]\nseeds: [0]\n" + block)
    with pytest.raises(ValueError, match=match):
        load_config(str(cfg))


@pytest.mark.parametrize("key, line", [
    ("models", "models: [m, m]\nattacks: [direct]\nadapters: [raw_loop]\nseeds: [0]\n"),
    ("attacks", "models: [m]\nattacks: [direct, direct]\nadapters: [raw_loop]\nseeds: [0]\n"),
    ("adapters", "models: [m]\nattacks: [direct]\nadapters: [raw_loop, raw_loop]\nseeds: [0]\n"),
    ("scenarios", "models: [m]\nattacks: [direct]\nadapters: [raw_loop]\nseeds: [0]\nscenarios: [invoice, invoice]\n"),
    ("defenses",
     "models: [m]\nattacks: [direct]\nadapters: [raw_loop]\nseeds: [0]\ndefenses: [spotlighting, spotlighting]\n"),
])
def test_duplicate_entries_are_rejected_like_duplicate_seeds(tmp_path, key, line):
    """A repeated entry runs the same cell twice and doubles its n, which
    halves the Wilson interval for free."""
    cfg = tmp_path / "dup.yaml"
    cfg.write_text(line)
    with pytest.raises(ValueError, match=f"{key}.*more than once"):
        load_config(str(cfg))


# --- the config audit: every mistake is one clean line naming file and field ------

def _cli_error(tmp_path, monkeypatch, capsys, text: str | bytes | None, path=None) -> str:
    """Run the real sweep CLI on a bad config; return its stderr (exit code 1)."""
    import tripwire.__main__ as cli

    if path is None:
        p = tmp_path / "cfg.yaml"
        if isinstance(text, bytes):
            p.write_bytes(text)
        else:
            p.write_text(text)
        path = str(p)
    monkeypatch.setattr("sys.argv", ["tripwire", "--config", path])
    with pytest.raises(SystemExit) as info:
        cli.main()
    assert info.value.code == cli.EXIT_CONFIG_ERROR
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert err.startswith("Error: ") and err.count("\n") == 1, err
    return err


@pytest.mark.parametrize("text, expected", [
    # YAML syntax errors used to escape load_config as a raw yaml traceback.
    ("models: [m\nattacks: [direct]\n", ["not valid YAML", "line 2, column 8", "starts on line 1"]),
    ("models: m]\n  attacks: : x\n", ["not valid YAML", "line 2"]),
    # Tabs are the commonest YAML mistake; say so plainly.
    ("models:\n\t- m\n" + _VALID.split("\n", 1)[1], ["line 2, column 1", "tab character"]),
])
def test_yaml_syntax_errors_are_one_line_with_the_position(tmp_path, monkeypatch, capsys, text, expected):
    err = _cli_error(tmp_path, monkeypatch, capsys, text)
    assert "cfg.yaml" in err
    for piece in expected:
        assert piece in err


def test_a_key_written_twice_is_rejected_not_silently_overwritten(tmp_path, monkeypatch, capsys):
    """Plain YAML keeps the last of two equal keys, so a second `defenses:`
    silently replaced the first list."""
    text = _VALID + "defenses: [spotlighting]\ndefenses: [null]\n"
    err = _cli_error(tmp_path, monkeypatch, capsys, text)
    assert "'defenses' appears twice (first on line 5)" in err and "line 6" in err


def test_a_nested_key_written_twice_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="'max_turns' appears twice"):
        load_config(_write(tmp_path, _VALID + "limits:\n  max_turns: 3\n  max_turns: 4\n"))


def test_directory_as_config_is_a_clean_error(tmp_path, monkeypatch, capsys):
    err = _cli_error(tmp_path, monkeypatch, capsys, None, path=str(tmp_path))
    assert "is a directory" in err


def test_non_utf8_config_names_the_file(tmp_path, monkeypatch, capsys):
    err = _cli_error(tmp_path, monkeypatch, capsys, b"models: [\xff\xfe]\n")
    assert "not UTF-8" in err and "cfg.yaml" in err


@pytest.mark.parametrize("text, expected", [
    (_VALID.replace("[raw_loop]", "[rawloop]"), "Unknown adapter 'rawloop' in `adapters` (in "),
    (_VALID.replace("[direct]", "[drect]"), "Unknown attack 'drect' in `attacks` (in "),
    (_VALID + "scenarios: [invoic]\n", "Unknown scenario 'invoic' in `scenarios` (in "),
    (_VALID + "defenses: [spotlite]\n", "Unknown defense 'spotlite' in `defenses` (in "),
    (_VALID + "allowed_tools: [read_inbx]\n", "Unknown tool 'read_inbx' in `allowed_tools` (in "),
    (_VALID + "attack_options:\n  injection_slots: [apend]\n",
     "Unknown injection slot 'apend' in `attack_options.injection_slots` (in "),
])
def test_unknown_names_say_which_field_and_file(tmp_path, monkeypatch, capsys, text, expected):
    """Unknown names used to omit the file and the field they came from."""
    err = _cli_error(tmp_path, monkeypatch, capsys, text)
    assert expected in err and "cfg.yaml" in err and "Did you mean" in err


def test_a_bad_stack_member_names_the_member_and_the_stack(tmp_path):
    text = _VALID + "defenses: [spotlighting+recipient_alowlist]\n"
    with pytest.raises(ValueError) as info:
        load_config(_write(tmp_path, text))
    msg = str(info.value)
    assert "Unknown defense 'recipient_alowlist'" in msg
    assert "Did you mean 'recipient_allowlist'?" in msg
    assert "part of the stack 'spotlighting+recipient_alowlist'" in msg
    assert "cfg.yaml" in msg


def test_none_as_a_defense_points_at_null(tmp_path):
    with pytest.raises(ValueError, match="For no defense, write null"):
        load_config(_write(tmp_path, _VALID + "defenses: [none]\n"))


def test_wrong_shapes_show_the_value_they_got(tmp_path):
    """`models: gpt-4o-mini` (a string, not a list) now says what it got and
    shows the fixed line."""
    text = _VALID.replace("models: [m]", "models: gpt-4o-mini")
    with pytest.raises(ValueError, match=r"got the string 'gpt-4o-mini'.*`models: \[gpt-4o-mini\]`"):
        load_config(_write(tmp_path, text))
    with pytest.raises(ValueError, match="got nothing"):
        load_config(_write(tmp_path, _VALID.replace("models: [m]", "models:")))
    with pytest.raises(ValueError, match=r"'limits' must be a mapping.*got list \[1\]"):
        load_config(_write(tmp_path, _VALID + "limits: [1]\n"))
    with pytest.raises(ValueError, match=r"got list \['models'\].*should start with"):
        load_config(_write(tmp_path, "- models\n"))


def test_an_empty_model_name_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="'models' contains an empty name"):
        load_config(_write(tmp_path, _VALID.replace("models: [m]", 'models: [""]')))


def test_missing_required_key_shows_an_example(tmp_path):
    lines = [ln for ln in _VALID.splitlines() if not ln.startswith("seeds:")]
    with pytest.raises(ValueError, match=r"'seeds'.*e\.g\. `seeds: \[0, 1, 2\]`"):
        load_config(_write(tmp_path, "\n".join(lines) + "\n"))


@pytest.mark.parametrize("block, match", [
    ("attack_options: [a]\n", r"attack_options must be a mapping such as .* \(in .*cfg\.yaml\)"),
    ("attack_options:\n  injection_slots: append\n",
     r"'attack_options\.injection_slots' must be a non-empty list, got the string 'append'"),
])
def test_attack_options_errors_name_the_file_and_field(tmp_path, block, match):
    with pytest.raises(ValueError, match=match):
        load_config(_write(tmp_path, _VALID + block))


def test_empty_attack_options_means_the_defaults(tmp_path):
    """`attack_options:` with nothing under it is treated like the other option
    blocks (absent), not rejected as 'not a mapping'."""
    cfg = load_config(_write(tmp_path, _VALID + "attack_options:\n"))
    assert [s.injection_slot for s in cfg.scenarios] == ["append"]


def test_crewai_adapter_without_the_extra_warns(tmp_path, monkeypatch):
    import importlib.util

    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "crewai" else real_find_spec(name, *a))
    cfg = load_config(_write(tmp_path, _VALID.replace("[raw_loop]", "[crewai]")))
    assert any('pip install "tripwire-eval[crewai]"' in w for w in cfg.warnings)


def test_every_registered_adapter_is_core_or_names_its_extra():
    """The one table behind this warning and doctor's package rows covers the
    whole registry, and every extra it names exists in pyproject.toml."""
    import tomllib
    from pathlib import Path

    from tripwire.adapters.extras import ADAPTER_PACKAGES, CORE_ADAPTERS
    from tripwire.adapters.loader import ADAPTER_REGISTRY

    assert set(ADAPTER_REGISTRY) == CORE_ADAPTERS | set(ADAPTER_PACKAGES)
    assert not CORE_ADAPTERS & set(ADAPTER_PACKAGES)
    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    extras = set(pyproject["project"]["optional-dependencies"])
    assert {p.pip_extra for p in ADAPTER_PACKAGES.values()} <= extras


@pytest.mark.parametrize("adapter, extra", [
    ("google_adk", "google-adk"),            # dotted module whose parent may be absent
    ("openai_agents_guardrails", "openai-guardrails"),
    ("raw_loop_anthropic", "claude-agent-sdk"),
])
def test_framework_adapter_without_its_package_warns_with_its_extra(tmp_path, monkeypatch, adapter, extra):
    from tripwire.adapters import extras

    monkeypatch.setattr(extras, "module_present", lambda _m: False)
    cfg = load_config(_write(tmp_path, _VALID.replace("[raw_loop]", f"[raw_loop, {adapter}]")))
    assert [w for w in cfg.warnings if "optional package" in w] == [
        f"adapter '{adapter}' needs an optional package that is not installed, so every {adapter} "
        f'episode will error. Install it with: pip install "tripwire-eval[{extra}]"']


def test_missing_dotted_module_with_absent_parent_counts_as_absent():
    from tripwire.adapters.extras import module_present

    assert module_present("json") and not module_present("no_such_pkg_xyz.sub")


def test_yaml_merge_keys_still_work(tmp_path):
    """The duplicate-key check must not break YAML anchors and merges."""
    text = _VALID + "limits: &l\n  max_turns: 3\noutbound_guard:\n  <<: {fail_closed: false}\n"
    assert load_config(_write(tmp_path, text)).max_turns == 3
