"""Print the CHANGELOG.md section for one version, for the GitHub release body.

    python scripts/ci/release_notes.py 0.3.0 > notes.md

The section starts at the heading `## [0.3.0]` (any text may follow, such as
the date) and ends before the next `## ` heading. Exits 1 when the version has
no section or the section is empty, so the release workflow stops before it
publishes a version the changelog does not describe.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parents[2] / "CHANGELOG.md"


def section(text: str, version: str) -> str | None:
    """The body under `## [version]`, without the heading, or None if absent."""
    heading = re.compile(rf"^## \[{re.escape(version)}\](\s|$)")
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if heading.match(line)), None)
    if start is None:
        return None
    body: list[str] = []
    for line in lines[start + 1:]:
        if line.startswith("## "):
            break
        body.append(line)
    return "\n".join(body).strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("version", help="version without the leading v, e.g. 0.3.0")
    parser.add_argument("--changelog", type=Path, default=CHANGELOG)
    args = parser.parse_args(argv)

    body = section(args.changelog.read_text(encoding="utf-8"), args.version.removeprefix("v"))
    if not body:
        print(f"error: {args.changelog.name} has no '## [{args.version}]' section with content",
              file=sys.stderr)
        return 1
    sys.stdout.write(body + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
