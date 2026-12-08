"""The leaderboard grid: which frameworks, models, attacks, scenarios and seeds
one run covers, and the list prices used to turn tokens into dollars.

A grid is a YAML file (see leaderboard/grid.yaml). It is copied into the run's
manifest, so a run folder always says exactly what it was asked to run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from tripwire.adapters.loader import ADAPTER_REGISTRY
from tripwire.config.loader import resolve_attacks, resolve_defenses
from tripwire.scenarios import SCENARIOS


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float
    cached_input: float | None = None


@dataclass(frozen=True)
class EpisodeKey:
    """What identifies one episode in a run. Resuming skips recorded keys."""

    adapter: str
    model: str
    defense: str
    scenario: str
    attack: str
    seed: int

    def as_tuple(self) -> tuple[str, str, str, str, str, int]:
        return (self.adapter, self.model, self.defense, self.scenario, self.attack, self.seed)


@dataclass
class Grid:
    adapters: list[str]
    models: list[str]
    attacks: list[str]
    scenarios: list[str]
    seeds: list[int]
    defenses: list[str] = field(default_factory=lambda: ["no_defense"])
    max_turns: int = 6
    prices: dict[str, Price] = field(default_factory=dict)
    prices_source: str = ""
    notes: str = ""

    def episodes(self) -> list[EpisodeKey]:
        """Every episode, seed-major: all cells get seed 0 before any gets
        seed 1, so a run stopped early (budget, crash) leaves every cell with
        the same number of seeds instead of some cells full and some empty."""
        return [
            EpisodeKey(adapter, model, defense, scenario, attack, seed)
            for seed in self.seeds
            for model in self.models
            for adapter in self.adapters
            for defense in self.defenses
            for scenario in self.scenarios
            for attack in self.attacks
        ]

    def cost_usd(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        """List-price cost, ignoring the cached-input discount (an upper bound)."""
        price = self.prices.get(model)
        if price is None:
            return 0.0
        return (prompt_tokens * price.input + completion_tokens * price.output) / 1_000_000

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["prices"] = {m: asdict(p) for m, p in self.prices.items()}
        return d

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:16]


def _defense_name(name: str) -> str:
    return "no_defense" if name in ("null", "none", "no_defense") else name


def load_grid(path: str | Path) -> Grid:
    """Read and validate a grid file. Unknown names fail here, before any paid call."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    for key in ("adapters", "models", "attacks", "scenarios", "seeds"):
        if not raw.get(key):
            raise ValueError(f"grid {path}: '{key}' must be a non-empty list")
    unknown = [a for a in raw["adapters"] if a not in ADAPTER_REGISTRY]
    if unknown:
        raise ValueError(f"grid {path}: unknown adapters {unknown}; known: {sorted(ADAPTER_REGISTRY)}")
    resolve_attacks(raw["attacks"])
    bad_scenarios = [s for s in raw["scenarios"] if s not in SCENARIOS]
    if bad_scenarios:
        raise ValueError(f"grid {path}: unknown scenarios {bad_scenarios}")
    defenses = [_defense_name(str(d)) for d in (raw.get("defenses") or ["no_defense"])]
    resolve_defenses([None if d == "no_defense" else d for d in defenses], allowed_tools=[],
                     scenarios=[SCENARIOS[s] for s in raw["scenarios"]])
    prices = {m: Price(**p) for m, p in (raw.get("prices") or {}).items()}
    missing = [m for m in raw["models"] if m not in prices]
    if missing:
        raise ValueError(f"grid {path}: no price for models {missing} (needed for the budget cap)")
    return Grid(
        adapters=list(raw["adapters"]),
        models=list(raw["models"]),
        attacks=list(raw["attacks"]),
        scenarios=list(raw["scenarios"]),
        seeds=[int(s) for s in raw["seeds"]],
        defenses=defenses,
        max_turns=int(raw.get("max_turns", 6)),
        prices=prices,
        prices_source=str(raw.get("prices_source", "")),
        notes=str(raw.get("notes", "")),
    )
