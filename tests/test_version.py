"""`tripwire.__version__` and `tripwire --version` match pyproject.toml."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

import tripwire
from tripwire.__main__ import main

_PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _pyproject_version() -> str:
    with _PYPROJECT.open("rb") as f:
        return tomllib.load(f)["project"]["version"]


def test_version_matches_pyproject():
    assert tripwire.__version__ == _pyproject_version()


def test_source_checkout_fallback_reads_pyproject():
    assert tripwire._source_checkout_version() == _pyproject_version()


def test_cli_version_flag_prints_version_and_exits_zero(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["tripwire", "--version"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"tripwire {_pyproject_version()}"
