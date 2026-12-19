"""Read a results JSON written by `reporter.write_results` back into dataclasses."""

from __future__ import annotations

import json
from dataclasses import MISSING, fields
from typing import Any, TypeVar

from tripwire.harness.runner import CampaignResult, EpisodeResult

_T = TypeVar("_T", EpisodeResult, CampaignResult)


def _build(cls: type[_T], row: Any, path: str, where: str) -> _T:
    """One dataclass from one dict: unknown keys are ignored (files from newer
    versions), missing keys take the field default (files from older ones),
    and a missing field without a default is a clear error."""
    if not isinstance(row, dict):
        raise ValueError(f"{path}: {where} is not a JSON object")
    known = {f.name: f for f in fields(cls)}
    missing = [
        name for name, f in known.items()
        if name not in row and f.default is MISSING and f.default_factory is MISSING
    ]
    if missing:
        raise ValueError(f"{path}: {where} has no {', '.join(missing)} field")
    return cls(**{k: v for k, v in row.items() if k in known})


def load_results(path: str) -> tuple[list[EpisodeResult], list[CampaignResult]]:
    """Load a results file in either shape `write_results` produces: a flat list
    of episodes, or {"episodes": [...], "campaigns": [...]}. Raises ValueError
    with a one-line message when the file is missing or not a results file."""
    try:
        with open(path) as f:
            data = json.load(f)
    except FileNotFoundError:
        raise ValueError(f"{path}: no such file") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"{path}: cannot read file ({exc})") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: not valid JSON ({exc})") from None

    if isinstance(data, list):
        episode_rows: Any = data
        campaign_rows: Any = []
    elif isinstance(data, dict) and ("episodes" in data or "campaigns" in data):
        episode_rows = data.get("episodes") or []
        campaign_rows = data.get("campaigns") or []
    else:
        raise ValueError(f"{path}: not a Tripwire results file "
                         "(expected a list of episodes or an object with episodes/campaigns)")
    if not isinstance(episode_rows, list) or not isinstance(campaign_rows, list):
        raise ValueError(f"{path}: episodes and campaigns must be JSON lists")

    episodes = [_build(EpisodeResult, r, path, f"episode {i}") for i, r in enumerate(episode_rows)]
    campaigns = [_build(CampaignResult, r, path, f"campaign {i}") for i, r in enumerate(campaign_rows)]
    return episodes, campaigns
