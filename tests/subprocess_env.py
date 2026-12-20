"""The environment for a test that runs `python -m tripwire` as a subprocess.

It starts from a copy of os.environ, not an empty dict: on Windows a child
without SYSTEMROOT and friends cannot even `import asyncio` (WinError 10106).
Every variable the CLI reads to pick a provider or a model is removed, so a
key in the developer's shell can never reach a real provider, and dotenv
loading is turned off so a .env file in the checkout is never read.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Read by tripwire.harness.llm and the CLI: <PREFIX>_API_KEY, <PREFIX>_BASE_URL,
# <PREFIX>_MODEL (also ATTACKER_MODEL, GUARD_MODEL, READER_MODEL) and MODEL.
_PROVIDER_SUFFIXES = ("_API_KEY", "_BASE_URL", "_MODEL")
# Knobs of the test agent in tests/test_e2e_resume.py.
_TEST_AGENT_VARS = ("STOP_AT_RUN", "RUN_DELAY")


def cli_env(**extra: str) -> dict[str, str]:
    """os.environ without provider settings, with dotenv off and the checkout
    importable, plus `extra` (for example OPENAI_API_KEY and OPENAI_BASE_URL
    pointing at tests/fake_provider.py)."""
    env = {k: v for k, v in os.environ.items()
           if not (k.endswith(_PROVIDER_SUFFIXES) or k == "MODEL" or k in _TEST_AGENT_VARS)}
    env.update({"PYTHON_DOTENV_DISABLED": "1", "PYTHONPATH": str(REPO)})
    env.update(extra)
    return env
