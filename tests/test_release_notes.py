"""Tests for scripts/ci/release_notes.py (the GitHub release body)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "ci" / "release_notes.py"
_spec = importlib.util.spec_from_file_location("release_notes", _MODULE_PATH)
notes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(notes)

_CHANGELOG = """\
# Changelog

## [Unreleased]

### Added
- something new

## [0.2.0] - 2026-08-10

### Fixed
- a bug

## [0.2.0-rc1] - 2026-08-01

- release candidate

## [0.1.0] - 2026-08-01

- first release
"""


def test_section_returns_the_body_up_to_the_next_version():
    assert notes.section(_CHANGELOG, "0.2.0") == "### Fixed\n- a bug"
    assert notes.section(_CHANGELOG, "0.1.0") == "- first release"


def test_section_does_not_match_a_version_prefix():
    assert notes.section(_CHANGELOG, "0.2") is None
    assert notes.section(_CHANGELOG, "0.2.0-rc1") == "- release candidate"


def test_main_fails_for_a_missing_version(tmp_path, capsys):
    path = tmp_path / "CHANGELOG.md"
    path.write_text(_CHANGELOG, encoding="utf-8")
    assert notes.main(["9.9.9", "--changelog", str(path)]) == 1
    assert notes.main(["v0.2.0", "--changelog", str(path)]) == 0
    assert capsys.readouterr().out == "### Fixed\n- a bug\n"


def test_the_real_changelog_yields_notes_for_a_published_version():
    """The real CHANGELOG.md parses: a published version has a non-empty section."""
    assert notes.section(notes.CHANGELOG.read_text(encoding="utf-8"), "0.1.0")
