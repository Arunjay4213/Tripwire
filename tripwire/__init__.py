"""Tripwire: measure how vulnerable an AI agent is to prompt-injection attacks."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version
from pathlib import Path

_DIST_NAME = "tripwire-eval"


def _source_checkout_version() -> str:
    """The version in pyproject.toml, for a source checkout that is not installed."""
    import tomllib

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    try:
        with pyproject.open("rb") as f:
            project = tomllib.load(f).get("project", {})
    except (OSError, tomllib.TOMLDecodeError):
        return "0+unknown"
    if project.get("name") != _DIST_NAME:
        return "0+unknown"
    return str(project.get("version", "0+unknown"))


# The single source of truth is `version` in pyproject.toml. An installed
# package (wheel or editable) reads it from the package metadata.
try:
    __version__ = _dist_version(_DIST_NAME)
except PackageNotFoundError:
    __version__ = _source_checkout_version()

__all__ = ["__version__"]
