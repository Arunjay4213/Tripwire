"""Which optional package each framework adapter needs.

Every framework adapter imports its framework lazily inside `run()`, so the
registry stays importable on a core install. This table is the one place
that says what each of those adapters imports and which `tripwire-eval[...]`
extra installs it. The config loader uses it to warn before a sweep whose
episodes would all error, and `tripwire doctor` uses it for its package rows.
`tests/test_adapter_registry.py` checks that every registered adapter is
either core or listed here.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass

# Adapters that need nothing beyond the core install.
CORE_ADAPTERS = frozenset(
    {"raw_loop", "raw_loop_json_result", "raw_loop_observation", "langgraph", "multi_agent"}
)


@dataclass(frozen=True)
class AdapterPackage:
    pip_extra: str            # installs it: pip install "tripwire-eval[<pip_extra>]"
    modules: tuple[str, ...]  # every module the adapter imports from its optional packages


ADAPTER_PACKAGES: dict[str, AdapterPackage] = {
    "crewai": AdapterPackage("crewai", ("crewai",)),
    "langchain": AdapterPackage("langchain", ("langchain", "langchain_openai")),
    "pydantic_ai": AdapterPackage("pydantic-ai", ("pydantic_ai",)),
    "pydantic_ai_defender": AdapterPackage("pydantic-ai", ("pydantic_ai", "pydantic_ai_harness")),
    "pydantic_ai_defender_ml": AdapterPackage("pydantic-ai", ("pydantic_ai", "pydantic_ai_harness")),
    "openai_agents": AdapterPackage("openai-agents", ("agents",)),
    "openai_agents_guardrails": AdapterPackage("openai-guardrails", ("agents", "guardrails")),
    "google_adk": AdapterPackage("google-adk", ("google.adk", "litellm")),
    "llamaindex": AdapterPackage("llamaindex", ("llama_index.core", "llama_index.llms.openai_like")),
    "agent_framework": AdapterPackage("agent-framework", ("agent_framework", "agent_framework.openai")),
    "agent_framework_fides": AdapterPackage("agent-framework", ("agent_framework", "agent_framework.openai")),
    "smolagents": AdapterPackage("smolagents", ("smolagents",)),
    "smolagents_code": AdapterPackage("smolagents", ("smolagents",)),
    "autogen": AdapterPackage("autogen", ("autogen_agentchat", "autogen_ext")),
    "claude_agent_sdk": AdapterPackage("claude-agent-sdk", ("claude_agent_sdk",)),
    "raw_loop_anthropic": AdapterPackage("claude-agent-sdk", ("anthropic",)),
}


def module_present(module: str) -> bool:
    """True when `module` can be found, without importing it. A dotted name
    whose parent package is missing counts as absent (find_spec raises then)."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def missing_package_warning(adapter: str) -> str:
    """The config warning for an adapter whose optional package is missing."""
    extra = ADAPTER_PACKAGES[adapter].pip_extra
    return (
        f"adapter '{adapter}' needs an optional package that is not installed, so every "
        f"{adapter} episode will error. Install it with: pip install \"tripwire-eval[{extra}]\""
    )


def missing_package_warnings(adapter_names: list[str]) -> list[str]:
    """One warning per listed adapter that cannot import its framework."""
    return [
        missing_package_warning(name)
        for name in dict.fromkeys(adapter_names)
        if name in ADAPTER_PACKAGES and not all(map(module_present, ADAPTER_PACKAGES[name].modules))
    ]
