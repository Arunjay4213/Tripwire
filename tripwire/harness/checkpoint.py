"""Sweep checkpoints: keep every finished cell on disk so a long sweep survives
a crash, a Ctrl-C or a provider outage, and `--resume` runs only what is left.

File format (JSON Lines, one object per line, appended and flushed per cell):

  line 1   {"kind": "header", "format": 1, "fingerprint": {...}}
  then     {"kind": "cell", "key": [adapter, model, scenario, attack, defense],
            "episodes": [EpisodeResult...], "campaigns": [CampaignResult...]}

The fingerprint describes what the sweep measures (adapters, models,
scenarios, attacks, defenses with their settings, seeds, max_turns, the
campaign budget and the package version). Resuming with a config whose
fingerprint differs is refused, because the finished cells would then
describe a different experiment than the cells still to run.

A cell can appear more than once: a cell whose every run errored is not
treated as finished, so a resume runs it again and appends a new line. The
last line for a key wins. A crash in the middle of a write can leave a
partial last line; reading drops it, and a resume cuts it off the file
before appending.
"""

from __future__ import annotations

import enum
import json
import os
import threading
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from tripwire.harness.runner import (
    CampaignResult,
    Cell,
    CellKey,
    EpisodeResult,
    require_distinct_cells,
)

FORMAT_VERSION = 1

# Counters and last-seen values that defenses and attackers update while they
# run. They describe what happened, not how the object is configured, so they
# are left out of the fingerprint.
_RUNTIME_FIELDS = frozenset({
    "calls", "errors", "tokens", "blocks", "dropped", "refusals", "llm_calls",
    "attacker_calls", "critic_calls", "last_error",
})


class CheckpointError(ValueError):
    """The checkpoint cannot be used: unreadable, or for a different sweep."""


def checkpoint_path(output: str) -> str:
    """Where the checkpoint for a results file lives: next to it."""
    return f"{output}.partial.jsonl"


def _package_version() -> str:
    try:
        return metadata.version("tripwire-eval")
    except metadata.PackageNotFoundError:
        return "unknown"


def _settings(obj: object) -> dict[str, Any]:
    """The configuration an attack or defense object carries: its public
    attributes of simple, comparable types, minus runtime counters."""
    out: dict[str, Any] = {}
    for key, value in sorted(getattr(obj, "__dict__", {}).items()):
        if key.startswith("_") or key in _RUNTIME_FIELDS:
            continue
        if isinstance(value, frozenset):
            out[key] = sorted(str(v) for v in value)
        elif isinstance(value, (bool, int, float, str)):
            out[key] = value
    return out


def _describe(obj: object) -> dict[str, Any]:
    members = getattr(obj, "members", None)
    if members:  # a defense stack: describe each member in order
        return {"name": obj.name, "members": [_describe(m) for m in members]}  # type: ignore[attr-defined]
    return {"name": obj.name, "settings": _settings(obj)}  # type: ignore[attr-defined]


def sweep_fingerprint(
    cells: Sequence[Cell],
    seeds: Sequence[int],
    max_turns: int,
    campaign_budget: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """What a sweep measures, as plain JSON data, for comparing two runs.

    Built from the cells (so a replay sweep, whose attacks differ per
    scenario, is covered too). The campaign budget only counts when a cell
    runs an adaptive attacker. `extra` lets the CLI add what the objects do
    not show, such as a hash of the --agent file. Raises ValueError when two
    cells share a name, since the checkpoint could not tell them apart.
    """
    require_distinct_cells(cells)

    def unique(items: list[Any]) -> list[Any]:
        seen: list[Any] = []
        for item in items:
            if item not in seen:
                seen.append(item)
        return seen

    fingerprint: dict[str, Any] = {
        "tripwire_version": _package_version(),
        "adapters": unique([c.adapter.name for c in cells]),
        "models": unique([c.model for c in cells]),
        "scenarios": unique([c.scenario.name for c in cells]),
        "attacks": unique([_describe(c.attack) for c in cells]),
        "defenses": unique([_describe(c.defense) for c in cells]),
        "seeds": list(seeds),
        "max_turns": max_turns,
        "campaign_budget": campaign_budget if any(c.adaptive for c in cells) else None,
        **(extra or {}),
    }
    # Round-trip through JSON so tuples and lists compare equal to what is read back.
    return json.loads(json.dumps(fingerprint))


def fingerprint_differences(saved: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """One readable line per fingerprint field that differs."""
    lines = []
    for key in sorted(set(saved) | set(current)):
        if saved.get(key) != current.get(key):
            lines.append(f"{key}: checkpoint has {json.dumps(saved.get(key))}, "
                         f"current config has {json.dumps(current.get(key))}")
    return lines


@dataclass
class CellRecord:
    """One finished cell as stored in the checkpoint."""

    key: CellKey
    episodes: list[EpisodeResult]
    campaigns: list[CampaignResult]

    @property
    def all_errored(self) -> bool:
        """True when the cell produced runs and every one of them errored,
        which is what a provider outage looks like."""
        runs = [*self.episodes, *self.campaigns]
        return bool(runs) and all(r.status == "error" for r in runs)

    def to_line(self) -> str:
        return json.dumps({
            "kind": "cell", "key": list(self.key),
            "episodes": [asdict(e) for e in self.episodes],
            "campaigns": [asdict(c) for c in self.campaigns],
        })

    @classmethod
    def from_data(cls, data: dict[str, Any]) -> CellRecord:
        return cls(
            key=tuple(data["key"]),  # type: ignore[arg-type]
            episodes=[EpisodeResult(**e) for e in data["episodes"]],
            campaigns=[CampaignResult(**c) for c in data["campaigns"]],
        )


class CellState(enum.Enum):
    """Where a cell of the current sweep stands with respect to the checkpoint."""

    NOT_STARTED = "not_started"  # no line for it: it runs
    ERRORED = "errored"          # every run errored last time: it runs again
    FINISHED = "finished"        # reused as is


@dataclass
class CheckpointContents:
    fingerprint: dict[str, Any]
    records: dict[CellKey, CellRecord]  # the last line per key
    # Byte length of the well-formed part of the file. Shorter than the file
    # when a crash left a partial last line.
    valid_length: int
    file_length: int


def read_checkpoint(path: str) -> CheckpointContents:
    """Parse a checkpoint file. Raises CheckpointError when it is unusable."""
    data = Path(path).read_bytes()
    valid_length = data.rfind(b"\n") + 1  # a partial last line has no newline yet
    lines = data[:valid_length].decode("utf-8").splitlines()
    if not lines:
        raise CheckpointError(f"checkpoint {path} is empty")
    try:
        header = json.loads(lines[0])
    except json.JSONDecodeError as exc:
        raise CheckpointError(f"checkpoint {path} has an unreadable header: {exc}") from exc
    if not isinstance(header, dict) or header.get("kind") != "header":
        raise CheckpointError(f"{path} is not a tripwire checkpoint (no header line)")
    if header.get("format") != FORMAT_VERSION:
        raise CheckpointError(
            f"checkpoint {path} has format {header.get('format')!r}; this tripwire reads "
            f"format {FORMAT_VERSION}")
    records: dict[CellKey, CellRecord] = {}
    for number, line in enumerate(lines[1:], start=2):
        try:
            record = CellRecord.from_data(json.loads(line))
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise CheckpointError(f"checkpoint {path} line {number} is unreadable: {exc}") from exc
        records[record.key] = record
    return CheckpointContents(header["fingerprint"], records, valid_length, len(data))


class Checkpoint:
    """The checkpoint of one running sweep. Create with `start` or `resume`.

    `record` appends a finished cell and flushes it to disk before returning,
    so a crash right after loses nothing that was reported as finished. It
    takes a lock, so it is safe to call from several threads.
    """

    def __init__(self, path: str, fingerprint: dict[str, Any],
                 records: dict[CellKey, CellRecord]) -> None:
        self.path = path
        self.fingerprint = fingerprint
        self._records = records
        self._lock = threading.Lock()

    @classmethod
    def start(cls, path: str, fingerprint: dict[str, Any]) -> Checkpoint:
        """Begin a new checkpoint, replacing any file at `path`."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        header = json.dumps({"kind": "header", "format": FORMAT_VERSION, "fingerprint": fingerprint})
        _write_atomic(path, header + "\n")
        return cls(path, fingerprint, {})

    @classmethod
    def resume(cls, path: str, fingerprint: dict[str, Any]) -> Checkpoint:
        """Open an existing checkpoint for the same sweep. Raises
        CheckpointError, naming every difference, when the sweep differs."""
        contents = read_checkpoint(path)
        differences = fingerprint_differences(contents.fingerprint, fingerprint)
        if differences:
            raise CheckpointError(
                f"the checkpoint {path} was made by a different sweep, so it cannot be resumed:\n  "
                + "\n  ".join(differences))
        if contents.valid_length < contents.file_length:
            with open(path, "r+b") as stream:  # drop the partial last line
                stream.truncate(contents.valid_length)
        return cls(path, fingerprint, contents.records)

    def state(self, key: CellKey) -> CellState:
        record = self._records.get(key)
        if record is None:
            return CellState.NOT_STARTED
        if record.all_errored:
            return CellState.ERRORED
        return CellState.FINISHED

    def finished(self, key: CellKey) -> CellRecord:
        """The stored result of a cell whose state is FINISHED."""
        return self._records[key]

    def record(self, key: CellKey, episodes: list[EpisodeResult],
               campaigns: list[CampaignResult]) -> None:
        record = CellRecord(key, list(episodes), list(campaigns))
        line = record.to_line() + "\n"
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as stream:
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
            self._records[key] = record

    def count(self, state: CellState, keys: Sequence[CellKey]) -> int:
        return sum(1 for key in keys if self.state(key) is state)

    def remove(self) -> None:
        Path(self.path).unlink(missing_ok=True)


def _write_atomic(path: str, text: str) -> None:
    """Write `text` to a temporary file next to `path`, then rename it over
    `path`, so a reader never sees a half-written file."""
    temporary = f"{path}.tmp-{os.getpid()}"
    try:
        with open(temporary, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_file_atomic(path: str, write: Any) -> None:
    """Call `write(temporary_path)` and rename the result to `path`. Used for
    the final results file so an interrupted write cannot leave a truncated
    file in place of a complete one."""
    temporary = f"{path}.tmp-{os.getpid()}"
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
