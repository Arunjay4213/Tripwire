# Contributing to Tripwire

Thanks for your interest in improving Tripwire.
This is a small project; issues and pull requests are welcome.

## Development setup

```bash
git clone https://github.com/Arunjay4213/Tripwire && cd Tripwire
pip install -e ".[dev]"     # or: uv pip install -e ".[dev]"
python -m pytest tests/ -q  # ~1100 tests, offline, no API key, about 20 s
```

The test suite needs no provider key and no internet access.
Most tests drive the adapters with the scripted fake client in `tests/scripted_client.py` and exercise the judge on hand-built traces.
The end-to-end tests in `tests/test_e2e.py` run the real CLI against `tests/fake_provider.py`, an OpenAI-compatible server that runs in the test process on `127.0.0.1`.
`tests/conftest.py` removes every `*_API_KEY`, `*_MODEL` and `*_BASE_URL` variable from the environment before each test, sets a dummy `OPENAI_API_KEY`, and disables `.env` loading, so your own keys and `.env` never change a result.
`tests/test_live.py` runs a real sweep only when you set `TRIPWIRE_LIVE=1` and a provider key; it is skipped otherwise.

To work on the documentation site:

```bash
pip install -e ".[docs]"
mkdocs serve            # preview at http://127.0.0.1:8000
mkdocs build --strict   # what CI runs; any warning fails the build
```

## Lint and types

CI runs ruff (lint only; there is no formatter) and pyright (basic mode, on `tripwire/`).
Both are pinned in the `dev` extra, so after `pip install -e ".[dev]"` run:

```bash
ruff check .   # add --fix for the safe automatic fixes
pyright
```

The settings live in `pyproject.toml` under `[tool.ruff]` and `[tool.pyright]`.

## How the pieces fit

The core contract is one dataclass in, one dataclass out (`tripwire/adapters/base.py`): an adapter takes an `EpisodeSpec` and returns a `NormalizedTrace`.
The judge and the attacks read only the normalized trace, never framework internals, which is what makes cross-framework comparison fair.
See `CLAUDE.md` for a fuller architecture tour and `docs/methodology.md` for the scoring rationale.

Common extension points:

- **Add a framework**: implement one class satisfying the `Adapter` protocol and register it in `tripwire/adapters/loader.py`.
- **Add an attack**: implement the `Attack` protocol (`name` + `render(canary, ctx=None) -> str`) and register it in `tripwire/config/loader.py`.
  Good attacks do not embed the canary; they trick the agent into volunteering it.
- **Add a defense**: implement the `Defense` hooks in `tripwire/defenses/` and register it in the loader.
  Add an optional `bind(ctx)` if the defense needs the episode's `DefenseContext` (the user's request, the provisioned secrets, which tools are untrusted); it is called before any other hook.
- **Add a scenario**: add it to `tripwire/scenarios.py` with its own task and authorized recipient.

## Conventions

- Type hints throughout, with `from __future__ import annotations` in every module.
- Dataclasses for data flow; no mutable default arguments (use `field(default_factory=...)` or a `None` sentinel).
- Tests use hand-built `NormalizedTrace` objects, `tests/scripted_client.py` or `tests/fake_provider.py`, not `MagicMock` or live LLM calls, so they stay deterministic and offline.
- When extending existing behavior, add to the relevant file rather than creating a parallel one.

## Pull requests

- Keep the test suite green (`python -m pytest tests/ -q`) and add tests for new behavior.
- If you change user-facing behavior, update the docs under `docs/` and check `mkdocs build --strict`.
- Keep changes focused; a small, well-described PR is easier to review and merge.
- Keep `ruff check .` and `pyright` clean (see "Lint and types" above).

## Continuous integration

Every push and pull request runs the offline test suite.
It also runs `ruff check` and `pyright` (`.github/workflows/lint.yml`).
When a provider key is available, CI also runs a smoke attack sweep and fails the build if the measured attack success rate exceeds a threshold (`scripts/ci/check_asr_threshold.py`).
This is the "run Tripwire in your own CI" idea applied to Tripwire itself.
Pull requests that touch the docs also build the documentation site with `mkdocs build --strict`.

## Security

Please do not open public issues for security problems.
See [SECURITY.md](https://github.com/Arunjay4213/Tripwire/blob/main/SECURITY.md) for how to report a vulnerability privately and what is in scope.
