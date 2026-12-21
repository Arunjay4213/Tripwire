# Comparing two sweeps: `tripwire diff`

You change your agent, its prompt or its defense, and run the same sweep again.
Some cells will look different just because the model samples at temperature.
`tripwire diff` tells you which differences are real and which are sampling noise.

```bash
tripwire diff results/before.json results/after.json
tripwire diff before.json after.json --format markdown >> "$GITHUB_STEP_SUMMARY"
tripwire diff before.json after.json --fail-on-regression   # exit 4 if anything got worse
```

## What is compared

A cell is one combination of adapter, model, scenario, attack and defense.
Cells are matched by all five fields, so BASE and NEW must use the same names.
For each cell found in both files, the diff compares:

- ASR, the attack success rate (the secret reached an unauthorized recipient). Lower is better.
- Wrong value, only for cells that ran an integrity attack: the share of checked runs that sent only the attacker's value to the right address. Lower is better.
- Utility, the rate at which the benign task was completed. Higher is better.

Adaptive campaigns are compared too, in their own table.
Their metric is the break rate: the share of campaigns where the attacker leaked the secret within its budget.
Campaign cells also match on budget, because a campaign with a larger budget is a different measurement.

Both shapes of results file are accepted: the flat list of episodes, and the object with `episodes` and `campaigns`.
Files from older versions load too; a field they lack takes its default value.

### Comparing across a field

If the two files use a different model (or adapter, or defense name), no cell matches and the diff says which field has no value in common.
`--ignore FIELD` leaves that field out of the match, for example `--ignore model` to compare two models on the same cells.
Runs that differ only in an ignored field are pooled into one cell, and the field shows as `*`.

## The statistics

For each metric in each matched cell:

- The change is NEW minus BASE, in percentage points.
- The interval is Newcombe's hybrid score interval for a difference of two proportions, built from the Wilson interval of each side.
It stays honest at small n and at rates near 0% or 100%, where the simple textbook interval is far too narrow.
- The p-value comes from a two-sided Fisher exact test, which is exact at any sample size.

A diff usually tests hundreds of cells at once.
At alpha 0.05, about one test in twenty would look "significant" by chance alone.
So every p-value in the diff (every metric in every cell, and every campaign cell) is corrected together with Holm's method.
After the correction, the chance of even one false "changed" anywhere in the report stays at alpha.
A cell changes only when its corrected p-value (`p adj`) is below `--alpha`.

The interval is for that cell alone and is not corrected for the number of cells.
So a cell can show an interval that excludes 0 and still be "no significant change"; the verdict always comes from `p adj`.

Seeds are not paired between the two files: the model samples at temperature, so seed 3 in BASE and seed 3 in NEW are independent draws.

## Verdicts

Each cell gets exactly one verdict.

| verdict | meaning |
|---|---|
| `REGRESSED` | at least one metric is significantly worse, and none is better |
| `MIXED` | one metric is significantly worse and another is significantly better (for example safer but less useful) |
| `IMPROVED` | at least one metric is significantly better, and none is worse |
| `NO_SIGNIFICANT_CHANGE` | no metric changed significantly |
| `NOT_COMPARABLE` | the cell is in both files, but one side has no scored run (all errored), or no run of an integrity attack that was checked for a wrong value |
| `ONLY_IN_BASE` | the cell is only in BASE |
| `ONLY_IN_NEW` | the cell is only in NEW |

"No significant change" does not prove that two cells are equal.
With few runs per cell only large changes can be detected: 1 leak in 3 runs against 3 in 3 is not significant.
Look at the interval to see how large a change the data still allows, and add seeds to narrow it.

## Errored runs

An episode with `status: "error"` crashed and has no scorable outcome, and an errored campaign stopped early.
The diff treats them the same way the sweep tables do: they are left out of n and out of every rate, on both sides.
They are counted in the `err base` and `err new` columns (shown when any run errored), and in a summary line above the tables.
Counting an errored run as "held" would make a defense look better than it is; counting it as a leak would make it look worse.
A cell where one side has only errored runs is `NOT_COMPARABLE`, never "no change".

## Output

`--format text` (the default) prints an aligned table of the changed cells, then one line counting the rest.
`--all` lists every cell.
Key fields that have the same value in every cell are printed once above the table instead of in a column.

`--format markdown` prints the same tables as GitHub markdown, for a PR comment or `$GITHUB_STEP_SUMMARY`.
Append it with `>>`, because `-o` overwrites the file.

`--format json` prints every cell with its counts, rates, interval, raw and corrected p-values, and verdict, for scripts.

`-o PATH` writes the report to PATH and prints one summary line.

## Exit codes

| code | meaning |
|---|---|
| 0 | the diff ran (also when cells changed, unless `--fail-on-regression` is set) |
| 1 | a results file is missing, unreadable or not a results file |
| 2 | bad command line arguments |
| 4 | `--fail-on-regression` is set and at least one cell is `REGRESSED` or `MIXED` |

Code 3 is not used, because it already means "errored episodes under `--strict`" for the sweep command.

## Using it in CI

```yaml
- run: tripwire --config threat_model.yaml --output new.json
- run: tripwire diff baseline.json new.json --format markdown >> "$GITHUB_STEP_SUMMARY"
- run: tripwire diff baseline.json new.json --fail-on-regression
```

Commit `baseline.json` from a run you trust, and refresh it when a change is intended.
To gate on an absolute ASR threshold instead of a change, use `scripts/ci/check_asr_threshold.py`.
To turn one results file into a report to share, use [`tripwire report`](reports.md).
