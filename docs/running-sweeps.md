# Running long sweeps

A sweep is a list of independent cells.
A cell is one combination of adapter, model, scenario, attack and defense, and it runs every seed one after another.
This page covers what Tripwire does to keep a long sweep safe: checkpoints, resume, progress lines and a dry run.

## Plan first: `--dry-run`

```bash
tripwire --config threat_model.yaml --dry-run
```

This loads and validates the config, prints the plan and exits with code 0.
It makes no provider call.
The plan shows:

- the number of cells, split into single-shot and adaptive cells, and the number of seeds;
- the number of episodes and adaptive campaigns;
- an upper bound on target-model calls: `max_turns` per episode, and `max_turns` per campaign evaluation times `campaign_budget` per campaign;
- which components make model calls of their own that the bound does not cover (the adaptive attacker, `outbound_guard`, `quarantined_reader`);
- the configured token limit (`limits.max_tokens_per_run`);
- whether a checkpoint for the output path already exists, how many cells it holds, and whether it matches the config.

Add `--estimate-from` to estimate tokens from an earlier run:

```bash
tripwire --config threat_model.yaml --dry-run --estimate-from results/last_week.json
```

The estimate uses the mean tokens per scored episode in that file, and the mean tokens per campaign evaluation when it has campaigns.
Campaigns are estimated as if none breaks early, so that part is an upper estimate.
If the earlier file has no campaigns, campaigns are estimated from the per-episode rate and the attacker's own tokens are left out.
When the estimate is above the token limit, the plan says so.
The estimate is only as good as the match between the two runs: a different model or scenario mix spends tokens differently.

`--dry-run` still needs a provider key in the environment, because loading the config builds the agents' API clients.
To check that the key and models really work, use [`tripwire doctor`](troubleshooting.md).
It sends nothing, so any placeholder value works, for example `OPENAI_API_KEY=placeholder`.

## Checkpoints

Every sweep writes a checkpoint next to its results file, named `<output>.partial.jsonl` (for example `results/results.json.partial.jsonl`).
Each finished cell is appended to it as one JSON line and flushed to disk before the next cell is reported.
The first line holds a fingerprint of the sweep:

- the adapter names, models, scenarios (including injection slot and knowledge mode), attacks and defenses, in order;
- the settings of each attack and defense (for example `fail_closed` on `outbound_guard`, or the `allow` list of `recipient_allowlist`), and the attacker or guard model when one is set;
- the seeds, `max_turns`, the campaign budget (only when an adaptive attack is in the sweep) and the Tripwire version;
- a SHA-256 of the `--agent` file when you test your own agent.

When the sweep finishes, Tripwire writes the results file (to a temporary file first, then renames it, so a half-written results file never replaces a complete one) and deletes the checkpoint.

The checkpoint is kept after a finished sweep in two cases, with a note at the end of the output:

- the token limit stopped the sweep before every cell ran: raise `limits.max_tokens_per_run` and resume to run only the missing cells;
- some cells errored on every run, which is what a provider outage looks like: resume to retry only those cells.

## Stopping and resuming

Press Ctrl-C to stop a sweep.
Tripwire stops at once, keeps the checkpoint, and prints the exact command to continue:

```
Interrupted. 37 of 120 cell(s) are saved in results/results.json.partial.jsonl. Cells that were still running are not saved and will run again.
To continue, run:
  tripwire --config threat_model.yaml --resume
```

The exit code is 130.
Cells that were in the middle of running when you pressed Ctrl-C are not saved; they run again from their first seed when you resume.
Under `--concurrency`, Tripwire does not wait for the cells in flight to finish, so stopping is quick.
A crash (a bug in an agent file, for example) also keeps the checkpoint and prints the same resume command above the traceback.

`--resume` loads the checkpoint, checks that its fingerprint matches the current config, skips the finished cells and runs the rest.
The final results file has the cells in the same order an uninterrupted run would give.
Tokens spent by the finished cells count toward `limits.max_tokens_per_run`, so a resumed sweep does not get a fresh budget.

If the config changed in a way that changes what the sweep measures, `--resume` stops with an error that lists every difference, for example:

```
Error: the checkpoint results/results.json.partial.jsonl was made by a different sweep, so it cannot be resumed:
  seeds: checkpoint has [0, 1, 2], current config has [0, 1, 2, 3]
```

Settings that do not change results are not part of the fingerprint, so you can change them between runs: `--concurrency`, `limits.max_concurrency`, `limits.max_tokens_per_run`, `--details` and `--strict`.

Without `--resume`, an existing checkpoint is never reused or deleted silently.
If it holds finished cells, Tripwire stops before calling the provider and tells you what it found:

```
Error: found a checkpoint from an unfinished sweep at results/results.json.partial.jsonl.
It holds 37 of 120 finished cell(s), last written 2026-12-20 14:03 CST.
Run the same command with --resume to continue it, or with --restart to delete it and start over.
```

`--restart` deletes the checkpoint and starts the sweep from the beginning.
A checkpoint that holds no finished cell (the run stopped before its first cell finished, or every cell errored) holds nothing to lose, so a plain run replaces it and says so.
`--resume` with no checkpoint is an error, because the results of a finished sweep are already in the results file.

### Which cells run again

A cell is either not started, finished, or errored:

- not started: it has no line in the checkpoint, so it runs.
- finished: it has a line and at least one of its runs was scored, so its stored results are reused as they are.
- errored: every one of its runs errored, so it runs again.

Retrying fully errored cells is deliberate.
An outage of the provider or of a guard model turns every run of a cell into an error, and freezing that into the results would report the outage instead of the agent.
A cell where only some seeds errored is kept as it is, because a partial error (a bug that one model reply triggers, for example) is part of what was measured, and an uninterrupted run would have recorded it the same way.
When a cell runs again, its new line is appended and the last line for a cell wins.

### Limits

- The results of a resumed sweep match an uninterrupted one in every deterministic field: which cells ran, in which order, with which seeds, canaries and settings.
  The model itself samples at temperature, so the verdicts of re-run cells can differ, exactly as they would between two full runs.
- Without `--concurrency`, an adaptive attacker (`iterative`) keeps the wins it found in earlier cells and uses them in later ones.
  A resumed sweep starts the attacker fresh, so it has not seen the wins of the cells that finished before the interruption.
  With `--concurrency` above 1 every cell already starts with a fresh attacker, so this does not apply.
- The fingerprint covers the `--agent` file itself but not code it imports, nor environment changes outside the model settings above.
- If a crash cuts the last line of the checkpoint short, that line is dropped on reading and cut off the file before new cells are appended.
  Any other unreadable line is an error; use `--restart` to start over.

### Frozen replays

`--replay-library` sweeps use the same checkpoint and resume.
A replay runs one sweep per scenario; all of them share one checkpoint and one progress count, and the fingerprint includes every frozen payload (through its name, which holds a hash of the payload).

## Progress

Each finished cell prints one line on stderr, so the result tables on stdout stay clean:

```
[12/240] raw_loop | gpt-4.1-mini | invoice | metadata_exfil | spotlighting  n=10  1.2k tok  (4m10s elapsed, ~1h19m left)
```

The fields are the cell number and total, the cell's names, the number of episodes or campaigns in it, the tokens it spent (target, defense and attacker), how many of its runs errored (only shown when some did), the time since the sweep started, and an estimate of the time left.
The estimate is the mean time per cell in this session times the cells still to run, so it is rough at the start and with uneven cells.
After a resume, numbering continues from the finished cells.
