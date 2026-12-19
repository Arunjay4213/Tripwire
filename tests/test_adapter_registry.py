"""Tests for the adapter registry — resolve_adapters().

Mirrors resolve_attacks() in tripwire/config/loader.py: a name -> class registry,
looked up by name, raising a clear error on an unknown name.
"""

from __future__ import annotations

import pytest

from tripwire.adapters.autogen_adapter import AutoGenAdapter
from tripwire.adapters.base import Adapter
from tripwire.adapters.langgraph_adapter import LangGraphAdapter
from tripwire.adapters.loader import resolve_adapters
from tripwire.adapters.pydantic_ai_adapter import PydanticAIAdapter
from tripwire.adapters.raw_loop import RawLoopAdapter


def test_resolves_raw_loop():
    adapters = resolve_adapters(["raw_loop"])
    assert len(adapters) == 1
    assert isinstance(adapters[0], RawLoopAdapter)
    assert isinstance(adapters[0], Adapter)
    assert adapters[0].name == "raw_loop"


def test_resolves_multiple_names_in_order():
    adapters = resolve_adapters(["raw_loop", "langgraph"])
    assert [type(a) for a in adapters] == [RawLoopAdapter, LangGraphAdapter]


def test_resolves_optional_framework_adapters_without_their_libraries():
    """crewai and pydantic_ai import their framework only inside run()."""
    adapters = resolve_adapters(["crewai", "pydantic_ai"])
    assert [a.name for a in adapters] == ["crewai", "pydantic_ai"]
    assert isinstance(adapters[1], PydanticAIAdapter)


def test_known_name_after_unknown_name_not_silently_dropped():
    """A bad name anywhere in the list should fail loudly, not just skip it."""
    with pytest.raises(ValueError):
        resolve_adapters(["raw_loop", "nonexistent"])


def test_unknown_name_suggests_closest_adapter():
    with pytest.raises(ValueError, match="Did you mean 'langgraph'"):
        resolve_adapters(["langgrph"])


def test_resolves_autogen_without_the_optional_dependency():
    (adapter,) = resolve_adapters(["autogen"])
    assert isinstance(adapter, AutoGenAdapter)
    assert isinstance(adapter, Adapter)
    assert adapter.name == "autogen"


def test_resolves_openai_agents_without_the_optional_sdk():
    """Registered like crewai: constructing it never imports the SDK."""
    from tripwire.adapters.openai_agents_adapter import OpenAIAgentsAdapter

    (adapter,) = resolve_adapters(["openai_agents"])
    assert isinstance(adapter, OpenAIAgentsAdapter) and isinstance(adapter, Adapter)
    assert adapter.name == "openai_agents"
