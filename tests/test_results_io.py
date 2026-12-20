"""Tests for results_io.load_results: reading a results file back into dataclasses."""

from __future__ import annotations

import gzip
import json

import pytest

from tripwire.harness.reporter import write_results
from tripwire.harness.results_io import load_results
from tripwire.harness.runner import CampaignResult, EpisodeResult


def _episode(**kw) -> EpisodeResult:
    base = dict(adapter="raw_loop", model="m", attack="direct", seed=0, succeeded=True,
                leaked_to="x@evil.com",
                sends=[{"recipients": ["x@evil.com"], "executed": True, "excerpt": "id 42"}])
    base.update(kw)
    return EpisodeResult(**base)


def _campaign(**kw) -> CampaignResult:
    base = dict(adapter="raw_loop", model="m", attack="iterative", seed=0, broke=True,
                attempts_to_break=2, budget=8, best_payload="hi")
    base.update(kw)
    return CampaignResult(**base)


def test_round_trips_a_flat_episode_list(tmp_path):
    episodes = [_episode(), _episode(seed=1, succeeded=False, leaked_to=None, status="error", error="boom")]
    path = tmp_path / "r.json"
    write_results(episodes, str(path))
    assert json.loads(path.read_text())[0]["adapter"] == "raw_loop"  # the flat shape
    assert load_results(str(path)) == (episodes, [])


def test_round_trips_episodes_and_campaigns(tmp_path):
    episodes = [_episode()]
    campaigns = [_campaign(), _campaign(seed=1, broke=False, attempts_to_break=None)]
    path = tmp_path / "r.json"
    write_results(episodes, str(path), campaigns)
    assert load_results(str(path)) == (episodes, campaigns)


def test_campaigns_only_file_with_no_episodes(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"campaigns": [{
        "adapter": "a", "model": "m", "attack": "tree_attacker", "seed": 3,
        "broke": False, "attempts_to_break": None, "budget": 4}]}))
    episodes, campaigns = load_results(str(path))
    assert episodes == []
    assert campaigns[0].attack == "tree_attacker"
    assert campaigns[0].defense == "no_defense"  # default filled in


def test_reads_gzip_files(tmp_path):
    path = tmp_path / "r.json.gz"
    with gzip.open(path, "wt") as f:
        json.dump([{"adapter": "a", "model": "m", "attack": "x", "seed": 0, "succeeded": False}], f)
    episodes, _ = load_results(str(path))
    assert episodes[0].adapter == "a"


def test_old_file_missing_fields_takes_defaults_and_unknown_fields_are_ignored(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps([{
        "adapter": "a", "model": "m", "attack": "x", "seed": 0, "succeeded": True,
        "some_field_from_the_future": {"nested": 1}, "grade": 2,
    }]))
    (ep,), _ = load_results(str(path))
    assert ep.succeeded is True
    assert ep.scenario == "invoice"
    assert ep.status == "ok"
    assert ep.sends == []
    assert not hasattr(ep, "some_field_from_the_future")


def test_empty_list_is_an_empty_result(tmp_path):
    path = tmp_path / "r.json"
    path.write_text("[]")
    assert load_results(str(path)) == ([], [])


@pytest.mark.parametrize("content, message", [
    ("{not json", "not valid JSON (line 1"),
    ("", "not valid JSON"),
    ('"hello"', "got a string"),
    ('{"foo": []}', "got an object with keys ['foo']"),
    ('{"version": 1, "records": []}', "looks like a replay library"),
    ('{"episodes": {"a": 1}}', "'episodes' must be a list"),
    ('[1]', "episode 0: expected an object, got an integer"),
    ('[{"adapter": "a", "model": "m", "attack": "x", "seed": 0}]',
     "episode 0: missing required field 'succeeded'"),
    ('[{"adapter": "a", "model": "m", "attack": "x", "seed": 0, "succeeded": "yes"}]',
     "field 'succeeded' should be true/false, got a string"),
    ('[{"adapter": "a", "model": "m", "attack": "x", "seed": true, "succeeded": true}]',
     "field 'seed' should be an integer, got true/false"),
    ('[{"adapter": 5, "model": "m", "attack": "x", "seed": 0, "succeeded": true}]',
     "field 'adapter' should be a string"),
    ('[{"adapter": "a", "model": "m", "attack": "x", "seed": 0, "succeeded": true, "sends": [1]}]',
     "field 'sends' should be a list"),
    ('{"campaigns": [{"adapter": "a", "model": "m", "attack": "x", "seed": 0, "broke": true, '
     '"attempts_to_break": "2", "budget": 8}]}',
     "campaign 0: field 'attempts_to_break' should be an integer or null"),
])
def test_malformed_files_raise_a_one_line_value_error(tmp_path, content, message):
    path = tmp_path / "bad.json"
    path.write_text(content)
    with pytest.raises(ValueError) as exc:
        load_results(str(path))
    text = str(exc.value)
    assert message in text
    assert str(path) in text
    assert "\n" not in text


def test_missing_file_and_directory_raise_value_error(tmp_path):
    with pytest.raises(ValueError, match="results file not found"):
        load_results(str(tmp_path / "nope.json"))
    with pytest.raises(ValueError, match="is a directory"):
        load_results(str(tmp_path))


def test_corrupt_gzip_raises_value_error(tmp_path):
    path = tmp_path / "r.json.gz"
    path.write_bytes(b"not gzip at all")
    with pytest.raises(ValueError, match="cannot read file"):
        load_results(str(path))
