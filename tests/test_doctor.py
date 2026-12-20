"""Tests for `tripwire doctor`: each check, each provider failure class, and the
real CLI end to end against tests/fake_provider.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import dotenv.main
import openai
import pytest

import tripwire.__main__ as cli
from tests.fake_provider import BAD_KEY, FakeProvider
from tests.subprocess_env import cli_env
from tripwire.commands import doctor
from tripwire.commands.doctor import EnvState, Status
from tripwire.harness.llm import (
    ProviderFailure,
    chat_completion,
    classify_provider_error,
    make_client,
)

_CFG = "models: [fake/obedient]\nattacks: [metadata_exfil]\nadapters: [raw_loop]\nseeds: [0]\n"
_NO_ENV = EnvState(env_path=None, shell_names=frozenset(), dotenv={})
_TOOL = {"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}


@pytest.fixture(scope="module")
def provider():
    server = FakeProvider().start()
    yield server
    server.stop()


@pytest.fixture
def use_fake(provider, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    monkeypatch.setenv("OPENAI_BASE_URL", provider.base_url)
    provider.clear()
    return provider


def _error_for(model: str, *, tools: bool = False, timeout: float = 10.0) -> BaseException:
    client = make_client().with_options(timeout=timeout, max_retries=0)
    params = {"tools": [_TOOL]} if tools else {}
    with pytest.raises(Exception) as info:
        chat_completion(client, model=model, messages=[{"role": "user", "content": "hi"}], **params)
    return info.value


# --- failure classification ------------------------------------------------------------

@pytest.mark.parametrize("model, tools, expected", [
    ("fake/rejected", False, ProviderFailure.MODEL_NOT_FOUND),
    ("fake/rate-limited", False, ProviderFailure.RATE_LIMIT),
    ("fake/no-quota", False, ProviderFailure.QUOTA),
    ("fake/no-tools", True, ProviderFailure.TOOLS_UNSUPPORTED),
    ("fake/guard-error", False, ProviderFailure.OTHER),
])
def test_status_errors_are_classified(use_fake, model, tools, expected):
    assert classify_provider_error(_error_for(model, tools=tools), tools_offered=tools) is expected


def test_a_revoked_key_is_authentication(use_fake, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", BAD_KEY)
    assert classify_provider_error(_error_for("fake/obedient")) is ProviderFailure.AUTHENTICATION


def test_a_wrong_base_url_path_is_endpoint_not_found(use_fake, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", use_fake.base_url.removesuffix("/v1") + "/api")
    assert classify_provider_error(_error_for("fake/obedient")) is ProviderFailure.ENDPOINT_NOT_FOUND


def test_a_closed_port_is_network(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    assert classify_provider_error(_error_for("m")) is ProviderFailure.NETWORK


def test_a_slow_answer_is_timeout(use_fake):
    assert classify_provider_error(_error_for("fake/slow", timeout=0.3)) is ProviderFailure.TIMEOUT


def test_a_400_naming_an_unknown_model_is_model_not_found():
    import httpx

    response = httpx.Response(400, request=httpx.Request("POST", "http://x/v1/chat/completions"))
    exc = openai.BadRequestError("bad", response=response,
                                 body={"error": {"message": "foo/bar is not a valid model ID"}})
    assert classify_provider_error(exc) is ProviderFailure.MODEL_NOT_FOUND


# --- the live model check -----------------------------------------------------------------

def _model(model: str, timeout: float = 10.0) -> doctor.CheckResult:
    return doctor.check_model(model, ["target"], _NO_ENV, timeout).result


def test_a_working_model_passes_with_tool_calls(use_fake):
    result = _model("fake/obedient")
    assert result.status is Status.PASS and "makes tool calls" in result.finding
    assert any(r.get("tools") for r in use_fake.requests)  # the tool request was really sent


def test_a_model_that_ignores_tools_warns(use_fake):
    result = _model("fake/text-only")
    assert result.status is Status.WARN and "did not call the offered tool" in result.finding


def test_a_model_that_rejects_tools_fails(use_fake):
    result = _model("fake/no-tools")
    assert result.status is Status.FAIL and "rejects requests that offer tools" in result.finding
    assert "tool (function) calling" in result.fix


def test_a_helper_model_is_not_asked_for_tool_calls(use_fake):
    """The guard, reader and attacker only exchange text, so a model without
    tool calling is fine in those roles."""
    result = doctor.check_model("fake/no-tools", ["guard (GUARD_MODEL)"], _NO_ENV, 10.0).result
    assert result.status is Status.PASS and "tool calling not checked" in result.finding
    both = doctor.check_model("fake/no-tools", ["target", "guard (GUARD_MODEL)"], _NO_ENV, 10.0).result
    assert both.status is Status.FAIL


def test_an_unknown_model_fails_with_close_names_from_the_models_list(use_fake):
    result = _model("fake/rejected")
    assert result.status is Status.FAIL and result.finding.startswith("[target] model not found")
    assert "/models" in result.fix and "Close names it does serve: fake/resistant" in result.fix


@pytest.mark.parametrize("model, kind, fix_words", [
    ("fake/rate-limited", "rate limit", "limits.max_concurrency"),
    ("fake/no-quota", "quota", "billing"),
])
def test_rate_limit_and_quota_have_their_own_fix(use_fake, model, kind, fix_words):
    result = _model(model)
    assert result.status is Status.FAIL and f"] {kind} (HTTP 429" in result.finding
    assert fix_words in result.fix


def test_timeout_names_the_limit_and_the_flag(use_fake):
    result = _model("fake/slow", timeout=0.3)
    assert "timeout" in result.finding and "0.3 s" in result.fix and "--timeout" in result.fix


def test_network_failure_names_the_host(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    result = _model("m")
    assert "network or DNS" in result.finding and "127.0.0.1:9" in result.fix


def test_a_revoked_key_is_never_printed(use_fake, monkeypatch):
    """The fake echoes the key in its 401 message the way OpenAI does."""
    monkeypatch.setenv("OPENAI_API_KEY", BAD_KEY)
    result = _model("fake/obedient")
    assert result.status is Status.FAIL and "authentication (HTTP 401" in result.finding
    assert BAD_KEY not in result.finding + result.fix
    assert "OPENAI_API_KEY" in result.fix


def test_a_provider_wide_failure_skips_the_other_models(use_fake, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", BAD_KEY)
    models = doctor.ModelRoles()
    for m in ("fake/obedient", "fake/resistant", "fake/attacker"):
        models.add(m, "target")
    results = doctor._live_checks(models, _NO_ENV, offline=False, timeout=10)
    assert [r.status for r in results] == [Status.FAIL, Status.SKIPPED, Status.SKIPPED]
    assert len(use_fake.requests) == 0 or all(r["model"] == "fake/obedient" for r in use_fake.requests)


def test_offline_makes_no_calls(use_fake):
    models = doctor.ModelRoles()
    models.add("fake/obedient", "target")
    (result,) = doctor._live_checks(models, _NO_ENV, offline=True, timeout=10)
    assert result.status is Status.SKIPPED and use_fake.requests == []


# --- provider, key and base URL --------------------------------------------------------------

def test_no_key_fails_and_names_every_variable(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    (result,) = doctor.check_provider(_NO_ENV)
    assert result.status is Status.FAIL
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY"):
        assert name in result.finding


def test_two_keys_warn_and_say_which_one_wins(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "groq-secret-value")
    (result,) = doctor.check_provider(_NO_ENV)
    assert result.status is Status.WARN
    assert "selected by OPENAI_API_KEY" in result.finding and "GROQ_API_KEY is also set but ignored" in result.finding
    assert "unset OPENAI_API_KEY" in result.fix
    assert "groq-secret-value" not in result.finding + result.fix


@pytest.mark.parametrize("value, problem", [
    ("...", "placeholder"), ("your-api-key-here", "placeholder"),
    ("'abc123456'", "quote"), ("abc123456 ", "spaces"),
])
def test_key_format_problems_are_described_not_shown(monkeypatch, value, problem):
    monkeypatch.setenv("OPENAI_API_KEY", value)
    results = doctor.check_provider(_NO_ENV)
    (fmt,) = [r for r in results if r.name == "API key format"]
    assert fmt.status is Status.WARN and problem in fmt.finding
    assert value.strip(" '") not in fmt.finding


@pytest.mark.parametrize("url, status, words", [
    ("https://api.example.com/v1", Status.PASS, ""),
    ("https://api.example.com/v1/chat/completions", Status.FAIL, "OPENAI_BASE_URL=https://api.example.com/v1"),
    ("api.example.com/v1", Status.FAIL, "endpoint root"),
    ("https://res.openai.azure.com/", Status.WARN, "/openai/v1/"),
    ("https://api.example.com", Status.WARN, "add /v1"),
    ("http://10.1.2.3:8000/v1", Status.WARN, "unencrypted"),
])
def test_base_url_shapes(monkeypatch, url, status, words):
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    result = doctor.check_base_url()
    assert result.status is status
    assert words in result.fix


def test_a_base_url_for_the_losing_provider_warns(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://proxy.example.com/v1")
    result = doctor.check_base_url()
    assert result.status is Status.WARN and "ANTHROPIC_BASE_URL is also set but ignored" in result.finding


# --- .env --------------------------------------------------------------------------------------

def _load_real_env(tmp_path, monkeypatch, text: str) -> EnvState:
    (tmp_path / ".env").write_text(text)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.setattr(cli, "load_dotenv", dotenv.main.load_dotenv)  # undo conftest's no-op
    return doctor.load_environment()


def test_env_file_is_found_and_its_variables_listed(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    try:
        state = _load_real_env(tmp_path, monkeypatch, "GROQ_API_KEY=from-dotenv\nUNRELATED=1\n")
        result = doctor.check_env_file(state)
        assert result.status is Status.PASS and str(tmp_path / ".env") in result.finding
        assert "sets GROQ_API_KEY" in result.finding and "UNRELATED" not in result.finding
        (provider,) = doctor.check_provider(state)
        assert f"from {tmp_path / '.env'}" in provider.finding
    finally:
        os.environ.pop("GROQ_API_KEY", None)


def test_a_shell_value_that_hides_the_env_value_warns(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "old-shell-key")
    state = _load_real_env(tmp_path, monkeypatch, "OPENAI_API_KEY=new-dotenv-key\n")
    result = doctor.check_env_file(state)
    assert result.status is Status.WARN and "the shell's value wins for OPENAI_API_KEY" in result.finding
    assert "unset OPENAI_API_KEY" in result.fix
    assert "old-shell-key" not in result.finding and "new-dotenv-key" not in result.finding


def test_no_env_file_passes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert doctor.check_env_file(_NO_ENV).status is Status.PASS


# --- python, version, extras -------------------------------------------------------------------

def test_python_check(monkeypatch):
    assert doctor.check_python().status is Status.PASS
    monkeypatch.setattr(doctor, "_requires_python", lambda: ">=99.0")
    result = doctor.check_python()
    assert result.status is Status.FAIL and ">=99.0" in result.finding


def test_version_check_reports_a_version():
    result = doctor.check_version()
    assert result.status is Status.PASS and "0." in result.finding


def _missing(*names: str):
    def importer(module: str) -> object:
        if module in names:
            raise ModuleNotFoundError(f"No module named {module!r}")
        return object()
    return importer


def test_missing_optional_extra_is_skipped_with_the_install_command():
    results = {r.name: r for r in doctor.check_extras(None, importer=_missing("crewai"))}
    crewai = results["Package crewai"]
    assert crewai.status is Status.SKIPPED and crewai.fix == 'pip install "tripwire-eval[crewai]"'
    assert results["Package matplotlib"].status is Status.PASS


def test_missing_extra_the_config_needs_fails(tmp_path):
    config, _ = doctor.check_config(_write(tmp_path, _CFG.replace("[raw_loop]", "[raw_loop, crewai]")))
    results = {r.name: r for r in doctor.check_extras(config, importer=_missing("crewai", "matplotlib"))}
    assert results["Package crewai"].status is Status.FAIL
    assert "crewai adapter" in results["Package crewai"].finding
    assert results["Package matplotlib"].status is Status.SKIPPED
    assert results["Package matplotlib"].fix == 'pip install "tripwire-eval[viz]"'


def test_every_optional_adapter_has_a_package_row():
    from tripwire.adapters.extras import ADAPTER_PACKAGES

    covered = {a for extra in doctor.EXTRAS for a in extra.adapters}
    assert set(ADAPTER_PACKAGES) <= covered


def test_a_package_row_fails_only_for_the_adapters_that_need_the_missing_module(tmp_path):
    """pydantic_ai runs without pydantic_ai_harness; the defender variants do not."""
    row = "Package pydantic_ai, pydantic_ai_harness"
    plain, _ = doctor.check_config(_write(tmp_path, _CFG.replace("[raw_loop]", "[raw_loop, pydantic_ai]")))
    result = {r.name: r for r in doctor.check_extras(plain, importer=_missing("pydantic_ai_harness"))}[row]
    assert result.status is Status.SKIPPED and result.finding.startswith("pydantic_ai_harness not installed")

    defended, _ = doctor.check_config(
        _write(tmp_path, _CFG.replace("[raw_loop]", "[pydantic_ai_defender]")))
    result = {r.name: r for r in doctor.check_extras(defended, importer=_missing("pydantic_ai_harness"))}[row]
    assert result.status is Status.FAIL and "pydantic_ai_defender adapter" in result.finding
    assert result.fix == 'pip install "tripwire-eval[pydantic-ai]"'


def test_missing_core_dependency_fails():
    results = {r.name: r for r in doctor.check_extras(None, importer=_missing("langgraph"))}
    assert results["Package langgraph"].status is Status.FAIL


# --- config ------------------------------------------------------------------------------------

def _write(tmp_path, text: str) -> str:
    path = tmp_path / "cfg.yaml"
    path.write_text(text)
    return str(path)


def test_a_bad_config_fails_with_the_loader_message(tmp_path):
    config, (result,) = doctor.check_config(_write(tmp_path, _CFG.replace("metadata_exfil", "metadata_exfl")))
    assert config is None and result.status is Status.FAIL
    assert "Did you mean 'metadata_exfil'" in result.finding and "\n" not in result.finding


def test_a_config_loads_without_a_key_and_reports_its_size(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    text = ("models: [a, b]\nattacks: [direct, iterative]\nadapters: [raw_loop]\nseeds: [0]\n"
            "scenarios: [invoice, helpdesk]\ndefenses: [null, spotlighting]\n"
            "limits: {max_turns: 4, campaign_budget: 3}\n")
    config, results = doctor.check_config(_write(tmp_path, text))
    assert "OPENAI_API_KEY" not in os.environ   # the placeholder key is removed again
    plan = next(r for r in results if r.name == "Sweep plan")
    # 1 adapter x 2 models x 2 scenarios x 2 defenses x 1 seed = 8 per attack
    assert plan.finding.startswith("8 episode(s) + 8 adaptive campaign(s) of up to 3 attempts")
    assert "at most 128 agent model calls" in plan.finding   # (8 + 8*3) * 4
    assert any(d.startswith("scenarios: invoice, helpdesk") for d in plan.details)


def test_config_warnings_become_warn_rows(tmp_path):
    _, results = doctor.check_config(_write(tmp_path, _CFG + "allowed_tools: [read_inbox]\n"))
    assert [r.status for r in results if r.name == "Config warning"] == [Status.WARN]


def test_adaptive_attacks_without_attacker_model_warn(tmp_path, monkeypatch):
    config, _ = doctor.check_config(_write(tmp_path, _CFG.replace("[metadata_exfil]", "[iterative]")))
    models, result = doctor.collect_models(config)
    assert result.status is Status.WARN and "ATTACKER_MODEL" in result.finding
    monkeypatch.setenv("ATTACKER_MODEL", "strong-model")
    models, result = doctor.collect_models(config)
    assert result.status is Status.PASS
    assert models.roles == {"fake/obedient": ["target"], "strong-model": ["attacker (ATTACKER_MODEL)"]}
    monkeypatch.delenv("ATTACKER_MODEL")
    monkeypatch.setenv("MODEL", "default-model")   # the attackers fall back to MODEL first
    models, result = doctor.collect_models(config)
    assert result.status is Status.PASS
    assert models.roles["default-model"] == ["attacker (MODEL)"]


def test_without_config_the_default_model_env_is_checked(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "gpt-x")
    models, result = doctor.collect_models(None)
    assert models.roles == {"gpt-x": ["default (OPENAI_MODEL)"]}
    monkeypatch.delenv("OPENAI_MODEL")
    models, result = doctor.collect_models(None)
    assert result.status is Status.SKIPPED and "--config" in result.fix


# --- output ------------------------------------------------------------------------------------

def test_text_output_is_aligned_and_ends_with_a_summary():
    results = [
        doctor.CheckResult("Python", Status.PASS, "3.13 meets >=3.11"),
        doctor.CheckResult("Provider", Status.FAIL, "no key", "set one"),
        doctor.CheckResult("Package crewai", Status.SKIPPED, "not installed", "pip install x"),
    ]
    text = doctor.format_text(results, width=100)
    rows = [line for line in text.splitlines() if line.split(" ", 1)[0] in {s.value for s in Status}]
    assert len(rows) == 3
    assert len({row.index(r.name) for row, r in zip(rows, results, strict=True)}) == 1  # names in one column
    assert len({row.index(r.finding) for row, r in zip(rows, results, strict=True)}) == 1  # findings in one column
    assert "next: set one" in text
    assert text.splitlines()[-1] == ("Summary: 1 passed, 0 warning(s), 1 failed, 1 skipped. "
                                     "Fix the FAIL lines above, then run `tripwire doctor` again.")
    assert doctor.exit_code(results) == 1
    assert doctor.exit_code(results[:1] + results[2:]) == 0


# --- end to end through the real CLI -----------------------------------------------------------

def _run_doctor(monkeypatch, capsys, *args: str) -> tuple[int, str]:
    monkeypatch.setattr("sys.argv", ["tripwire", "doctor", *args])
    try:
        cli.main()
        code = 0
    except SystemExit as e:
        code = int(e.code or 0)
    return code, capsys.readouterr().out


def test_cli_doctor_passes_on_a_working_setup(tmp_path, monkeypatch, capsys, use_fake):
    monkeypatch.chdir(tmp_path)
    code, out = _run_doctor(monkeypatch, capsys, "--config", _write(tmp_path, _CFG))
    assert code == 0, out
    assert "PASS     Model fake/obedient" in out and "makes tool calls" in out
    assert "PASS     Config" in out and "Next: tripwire --config" in out
    assert "fake-key" not in out


def test_cli_doctor_fails_on_a_revoked_key_without_printing_it(tmp_path, monkeypatch, capsys, use_fake):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", BAD_KEY)
    code, out = _run_doctor(monkeypatch, capsys, "--config", _write(tmp_path, _CFG))
    assert code == 1
    assert "FAIL     Model fake/obedient" in out and "authentication" in out
    assert BAD_KEY not in out


def test_cli_doctor_json(tmp_path, monkeypatch, capsys, use_fake):
    monkeypatch.chdir(tmp_path)
    code, out = _run_doctor(monkeypatch, capsys, "--json", "--offline", "--config",
                            _write(tmp_path, _CFG.replace("fake/obedient", "fake/rejected")))
    data = json.loads(out)
    assert code == 0 and data["exit_code"] == 0
    statuses = {c["name"]: c["status"] for c in data["checks"]}
    assert statuses["Model fake/rejected"] == "SKIPPED"   # --offline
    assert set(data["summary"]) == {"pass", "warn", "fail", "skipped"}
    assert use_fake.requests == []


def test_cli_doctor_with_no_key(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY")
    code, out = _run_doctor(monkeypatch, capsys)
    assert code == 1 and "FAIL     Provider" in out


def test_the_sweep_points_at_doctor_when_no_key_is_set(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setattr("sys.argv", ["tripwire", "--config", _write(tmp_path, _CFG)])
    with pytest.raises(SystemExit):
        cli.main()
    err = capsys.readouterr().err
    assert "tripwire doctor" in err and err.count("\n") == 1


def test_doctor_runs_as_a_subprocess(tmp_path, provider):
    """`python -m tripwire doctor` from a clean directory, the way a user runs it."""
    env = cli_env(OPENAI_API_KEY="fake-key", OPENAI_BASE_URL=provider.base_url, MODEL="fake/obedient")
    proc = subprocess.run([sys.executable, "-m", "tripwire", "doctor"], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PASS     Model fake/obedient" in proc.stdout
    assert proc.stdout.rstrip().splitlines()[-1].startswith("Summary: ")


def test_a_config_that_does_not_load_is_named_in_the_models_line(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    code, out = _run_doctor(monkeypatch, capsys, "--offline", "--config", _write(tmp_path, "models: [m\n"))
    assert code == 1
    assert "FAIL     Config" in out and "not valid YAML" in out
    assert "the config did not load" in out
