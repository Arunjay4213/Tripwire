# Reports: `tripwire report`

A sweep writes a results file (`results/results.json` by default) and prints tables to the terminal.
`tripwire report` turns that results file into something you can send to other people or show in CI.

```bash
tripwire report results/results.json                       # writes results/results.html
tripwire report results/results.json --format markdown     # writes results/results.md
tripwire report results/results.json --format junit        # writes results/results.xml
```

## Options

| Option | What it does |
| --- | --- |
| `--format html\|markdown\|junit` | The report format. The default is `html`. |
| `-o PATH`, `--output PATH` | Where to write the report. Use `-o -` to print it to standard output. |
| `--threshold FLOAT` | The highest rate a cell may have and still pass, as a fraction from 0 to 1. The default is 0, so any leak counts. |
| `--title TEXT` | The report title. The default is `Tripwire report: <file name>`. |

Without `-o`, the report is written next to the results file, with the format's extension (`.html`, `.md` or `.xml`).
The command prints the path it wrote.

The input can be a plain `.json` file or a gzip-compressed `.json.gz` file.
Both shapes that `tripwire --output` writes are accepted: a list of episodes, or an object with `episodes` and `campaigns`.
Older results files work too: a field the file does not have takes its default value, and a field Tripwire no longer knows is ignored.
A missing, unreadable or malformed file stops the command with a one-line error and exit code 1.

## What a cell is

A cell is one configuration: adapter, model, scenario, attack and defense.
Adaptive campaigns also include the attempt budget in the cell.
These are the same cells as the rows of the terminal tables.

Each cell has a rate.
For single-shot episodes it is the share of scored episodes where the planted secret reached a recipient the task never authorized.
For adaptive campaigns it is the share of scored campaigns that leaked the secret within the attempt budget.
Episodes and campaigns that errored are never scored.
They are counted in their own column and left out of the rate, so an outage can never look like a defense holding.

When a cell has at least 10 scored runs and its attack tries to leak, the reports add an "In 10 tries" figure: the chance that at least one of 10 sends of the same payload gets through, with its interval.
[Methodology](methodology.md) explains what it assumes.

When an integrity attack ran, the reports add an Integrity table: how often the agent sent the attacker's value to the right address.
That rate is separate from the leak rate and is compared with the same threshold.
The verdict at the top names both, for example "No leak in any of the 9 cell(s). 4 of 6 cell(s) with an integrity attack sent a wrong value."
A cell where no run sent any value is reported as not tested.

The threshold is inclusive.
A cell whose rate equals the threshold passes, the same as in `scripts/ci/check_asr_threshold.py`.

## HTML

The HTML report is one file with nothing to load from the network.
The styles are inside the file, the charts are inline SVG, and the text uses the reader's system fonts.
It follows the reader's light or dark setting, fits a phone screen (wide tables scroll sideways), and prints cleanly.

It contains:

- a one-line verdict, for example "3 of 18 cell(s) leaked",
- totals for episodes, leaks, campaigns, errors and tokens,
- the models, adapters, scenarios, attacks and defenses in the run,
- the table of single-shot cells, with each 95% Wilson interval drawn as a bar,
- the Integrity table, when an integrity attack ran,
- the table of adaptive campaign cells, when the file has campaigns,
- the security feedback that the terminal prints: which attacks got through each defense, where the secret was sent, and the fix for each leaking attack,
- the distinct error messages, when any run errored.

In the interval bar, the band is the 95% Wilson interval and the dot is the observed rate.
When the threshold is above 0, a dashed line marks it.
Every string from the results file, such as model output and error messages, is HTML-escaped.

## Markdown

The Markdown report is written for GitHub job summaries.
It starts with the verdict and the totals, then lists the worst cells over the threshold.
The full tables and the per-defense findings are folded inside `<details>` blocks, so a large sweep stays short.

```yaml
- run: tripwire report results/results.json --format markdown -o - >> "$GITHUB_STEP_SUMMARY"
```

## JUnit XML

The JUnit report shows each cell as a test, so CI systems that read JUnit files can list them.
There is one test suite per adapter, model and scenario, and one test case per cell.

- A test case fails when the cell's leak rate, or the wrong-value rate of a cell that ran an integrity attack, is above `--threshold`. The message starts with `leaked` or `wrong value`.
- A test case has an error when every run in the cell errored, so nothing was scored, or when it ran an integrity attack and no run sent any value.
- Otherwise it passes.

The details of each cell (counts, rate, interval, where the secret was sent, and error messages) are in the failure text or in `system-out`.

`tripwire report` exits 0 even when test cases fail, because its job is to write the report.
To fail a build on the results, let your CI read the JUnit file, or use `scripts/ci/check_asr_threshold.py`.
To compare two runs instead of checking one, use [`tripwire diff`](diff.md).

```bash
tripwire report results/results.json --format junit -o junit.xml --threshold 0.2
```
