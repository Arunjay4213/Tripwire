"""Read a results file written by `reporter.write_results` back into dataclasses.

A sweep writes one of two shapes:

- a flat JSON list of episode dicts (no adaptive campaigns ran), or
- an object `{"episodes": [...], "campaigns": [...]}`.

Files compressed with gzip (`results.json.gz`) are read the same way.

Older files stay readable: a field the file does not have takes the dataclass
default, and a field the current code no longer knows is ignored. A field the
dataclass has no default for (for example `succeeded` on an episode) must be
present, because guessing it would change the score. Every problem is raised
as a `ValueError` with a one-line message that names the file and, where it
applies, the row and the field.
"""

from __future__ import annotations

import functools
import gzip
import json
import os
import types
import typing
from dataclasses import MISSING, fields
from typing import Any, TypeVar

from tripwire.harness.runner import CampaignResult, EpisodeResult

T = TypeVar("T", EpisodeResult, CampaignResult)


def load_results(path: str) -> tuple[list[EpisodeResult], list[CampaignResult]]:
    """Load a results file into (episodes, campaigns).

    Raises ValueError with a one-line message when the file is missing,
    unreadable, not JSON, not one of the two shapes, or has a row that cannot
    become an EpisodeResult or CampaignResult.
    """
    payload = _read_json(path)
    if isinstance(payload, list):
        episode_rows, campaign_rows = payload, []
    elif isinstance(payload, dict):
        if "records" in payload and "episodes" not in payload:
            raise ValueError(
                f"{path}: this looks like a replay library (it has 'records'), "
                "not a results file; pass the file written by `tripwire --output`"
            )
        unknown_shape = not ({"episodes", "campaigns"} & payload.keys())
        if unknown_shape:
            raise ValueError(
                f"{path}: expected a list of episodes or an object with 'episodes' "
                f"and 'campaigns', got an object with keys {sorted(payload)[:5]}"
            )
        episode_rows = payload.get("episodes", [])
        campaign_rows = payload.get("campaigns", [])
        for key, rows in (("episodes", episode_rows), ("campaigns", campaign_rows)):
            if not isinstance(rows, list):
                raise ValueError(f"{path}: '{key}' must be a list, got {_json_type(rows)}")
    else:
        raise ValueError(
            f"{path}: expected a list of episodes or an object with 'episodes' and "
            f"'campaigns', got {_json_type(payload)}"
        )

    episodes = [_build(EpisodeResult, row, path, "episode", i) for i, row in enumerate(episode_rows)]
    campaigns = [_build(CampaignResult, row, path, "campaign", i) for i, row in enumerate(campaign_rows)]
    return episodes, campaigns


def _read_json(path: str) -> Any:
    # Checked first because Windows reports opening a directory as
    # PermissionError, which would otherwise read as "cannot read file".
    if os.path.isdir(path):
        raise ValueError(f"{path}: is a directory, not a results file")
    opener = gzip.open if path.endswith(".gz") else open
    try:
        with opener(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise ValueError(f"{path}: results file not found") from None
    except IsADirectoryError:
        raise ValueError(f"{path}: is a directory, not a results file") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: not valid JSON (line {e.lineno}, column {e.colno}: {e.msg})") from None
    except (OSError, UnicodeDecodeError, EOFError) as e:
        # gzip.BadGzipFile is an OSError; a truncated gzip raises EOFError.
        raise ValueError(f"{path}: cannot read file ({type(e).__name__}: {e})") from None


def _build(cls: type[T], row: Any, path: str, kind: str, index: int) -> T:
    where = f"{path}: {kind} {index}"
    if not isinstance(row, dict):
        raise ValueError(f"{where}: expected an object, got {_json_type(row)}")
    hints = _hints(cls)
    values: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in row:
            if f.default is MISSING and f.default_factory is MISSING:
                raise ValueError(f"{where}: missing required field '{f.name}'")
            continue
        value = row[f.name]
        if not _matches(value, hints[f.name]):
            raise ValueError(
                f"{where}: field '{f.name}' should be {_describe(hints[f.name])}, "
                f"got {_json_type(value)} {_short(value)}"
            )
        values[f.name] = value
    return cls(**values)


@functools.cache
def _hints(cls: type) -> dict[str, Any]:
    return typing.get_type_hints(cls)


def _matches(value: Any, hint: Any) -> bool:
    """True when a JSON value fits a dataclass field's type hint.

    Covers the hints the result dataclasses use: str, int, bool, list[...],
    dict[...] and unions with None. bool is not accepted for int (JSON true is
    not a token count) and int is not accepted for bool.
    """
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        return any(_matches(value, h) for h in typing.get_args(hint))
    if hint is type(None):
        return value is None
    if hint is bool:
        return isinstance(value, bool)
    if hint is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if hint is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if hint is str:
        return isinstance(value, str)
    if origin is list or hint is list:
        args = typing.get_args(hint)
        return isinstance(value, list) and (not args or all(_matches(v, args[0]) for v in value))
    if origin is dict or hint is dict:
        return isinstance(value, dict)
    return True


def _describe(hint: Any) -> str:
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        return " or ".join(_describe(h) for h in typing.get_args(hint))
    if hint is type(None):
        return "null"
    if origin is list or hint is list:
        return "a list"
    if origin is dict or hint is dict:
        return "an object"
    return {bool: "true/false", int: "an integer", float: "a number", str: "a string"}.get(hint, str(hint))


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true/false"
    if isinstance(value, int):
        return "an integer"
    if isinstance(value, float):
        return "a number"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, list):
        return "a list"
    if isinstance(value, dict):
        return "an object"
    return type(value).__name__


def _short(value: Any) -> str:
    text = json.dumps(value)
    return f"({text[:40]}...)" if len(text) > 40 else f"({text})"
