## What this changes

<!-- One or two sentences: what changes and why. Link the issue if there is one (Fixes #123). -->

## How it was tested

<!-- The commands you ran and what they showed. For example: python -m pytest tests/ -q -->

## Checklist

- [ ] `python -m pytest tests/ -q` passes.
- [ ] New behavior has tests (hand-built traces or `tests/fake_provider.py`, no live LLM calls).
- [ ] Docs are updated if user-facing behavior changed, and `mkdocs build --strict` passes (`pip install -e ".[docs]"`).
- [ ] A `CHANGELOG.md` entry is added under `[Unreleased]` if users will notice the change.
- [ ] No API keys, tokens or private data in the diff.
