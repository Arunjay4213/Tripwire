"""Build the distribution and check it the way a user would install it.

The same script runs locally and in CI (the `package` job in asr-gate.yml and
the release workflow before it publishes):

    python scripts/ci/check_package.py               # build into a temp dir, then check
    python scripts/ci/check_package.py --dist dist   # check files already in dist/ (build there if empty)

Checks, in order:
  1. `uv build` makes exactly one wheel and one sdist.
  2. `twine check --strict` accepts both (the PyPI README and metadata rules).
  3. The wheel holds the files the code reads at runtime (the packaged
     example configs, the py.typed marker) and nothing from tests/,
     scripts/, docs/ or results/.
  4. The sdist holds py.typed and pyproject.toml and no results/.
  5. The wheel installs, with no extras, into a fresh virtual environment.
     From a directory outside the repo (so the checkout cannot be imported
     by accident): `tripwire --help` works, `tripwire --version` and
     `tripwire.__version__` equal the version in pyproject.toml, the package
     is imported from the venv and not the checkout, `tripwire demo` replays
     its packaged recordings, `tripwire init` writes a config that
     `load_config` accepts, and the packaged example configs load.

Needs `uv` on PATH; `twine` is run through `uvx`. Exit code 0 when every
check passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Files the installed package must contain. The example configs are what the
# README and `tripwire init` point users to; py.typed marks the package typed.
WHEEL_REQUIRED = [
    "tripwire/__init__.py",
    "tripwire/__main__.py",
    "tripwire/py.typed",
    "tripwire/config/threat_model.example.yaml",
    "tripwire/config/ci.example.yaml",
    "tripwire/recordings/demo.jsonl",
]
# Top-level directories that must never ship in the wheel.
WHEEL_FORBIDDEN_PREFIXES = ("tests/", "scripts/", "docs/", "results/")

# A dummy key: load_config builds the adapters, and the OpenAI client refuses
# to construct without one. No request is ever sent.
DUMMY_ENV = {"ANTHROPIC_API_KEY": "package-check-dummy-key"}


class CheckFailed(Exception):
    pass


def step(title: str) -> None:
    print(f"\n== {title}", flush=True)


def ok(message: str) -> None:
    print(f"  ok: {message}", flush=True)


def run(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> str:
    """Run a command, echo it, return stdout; raise CheckFailed on non-zero exit."""
    shown = ["<inline script>" if "\n" in part else part for part in cmd]
    print("  $ " + " ".join(shown), flush=True)
    env = dict(os.environ if env is None else env, NO_COLOR="1", COLUMNS="200")
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise CheckFailed(
            f"command failed with exit code {proc.returncode}: {' '.join(shown)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return proc.stdout


def pyproject_version() -> str:
    with (REPO / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)["project"]["version"]


def build(dist: Path) -> tuple[Path, Path]:
    step(f"build into {dist}")
    if not any(dist.glob("*.whl")):
        run(["uv", "build", "--out-dir", str(dist), str(REPO)], cwd=REPO)
    wheels, sdists = sorted(dist.glob("*.whl")), sorted(dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise CheckFailed(f"expected one wheel and one sdist in {dist}, found {wheels + sdists}")
    version = pyproject_version()
    for artifact in (wheels[0], sdists[0]):
        if f"-{version}" not in artifact.name:
            raise CheckFailed(f"{artifact.name} does not carry the pyproject version {version}")
        ok(artifact.name)
    return wheels[0], sdists[0]


def twine_check(wheel: Path, sdist: Path) -> None:
    step("twine check --strict")
    out = run(["uvx", "twine", "--no-color", "check", "--strict", str(wheel), str(sdist)], cwd=REPO)
    print("  " + out.strip().replace("\n", "\n  "))


def check_wheel_contents(wheel: Path) -> None:
    step("wheel contents")
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
    missing = [n for n in WHEEL_REQUIRED if n not in names]
    if missing:
        raise CheckFailed(f"wheel is missing {missing}")
    ok(f"has {', '.join(WHEEL_REQUIRED)}")
    forbidden = [n for n in names if n.startswith(WHEEL_FORBIDDEN_PREFIXES)]
    if forbidden:
        raise CheckFailed(f"wheel ships files it must not: {forbidden[:10]}")
    ok(f"nothing under {', '.join(WHEEL_FORBIDDEN_PREFIXES)}")
    top = sorted({n.split("/", 1)[0] for n in names})
    allowed_top = {"tripwire"} | {t for t in top if t.endswith(".dist-info")}
    if set(top) != allowed_top:
        raise CheckFailed(f"unexpected top-level entries in the wheel: {sorted(set(top) - allowed_top)}")
    ok(f"top level is only {top}")


def check_sdist_contents(sdist: Path) -> None:
    step("sdist contents")
    with tarfile.open(sdist) as tf:
        # Strip the leading "tripwire_eval-X.Y.Z/" directory.
        names = [m.name.split("/", 1)[1] for m in tf.getmembers() if "/" in m.name]
    for required in ("pyproject.toml", "tripwire/py.typed", "tripwire/config/threat_model.example.yaml"):
        if required not in names:
            raise CheckFailed(f"sdist is missing {required}")
    ok("has pyproject.toml, tripwire/py.typed and the example configs")
    leaked = [n for n in names if n.startswith("results/") or "__pycache__" in n]
    if leaked:
        raise CheckFailed(f"sdist ships files it must not: {leaked[:10]}")
    ok("no results/ and no __pycache__")


def venv_bin(venv: Path, name: str) -> Path:
    scripts = venv / ("Scripts" if os.name == "nt" else "bin")
    suffix = ".exe" if os.name == "nt" else ""
    return scripts / f"{name}{suffix}"


def clean_env() -> dict[str, str]:
    """The caller's environment minus anything that could make the checkout or
    another environment importable, plus the dummy provider key."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME", "PYTHONSTARTUP")
           and not k.endswith("_API_KEY")}
    env.update(DUMMY_ENV)
    env["PYTHON_DOTENV_DISABLED"] = "1"
    return env


def check_installed_wheel(wheel: Path, work: Path) -> None:
    step("install the wheel (no extras) into a fresh venv")
    venv = work / "venv"
    run(["uv", "venv", "--quiet", "--python", sys.executable, str(venv)], cwd=work)
    python = venv_bin(venv, "python")
    run(["uv", "pip", "install", "--quiet", "--python", str(python), str(wheel)], cwd=work)
    ok(f"installed {wheel.name}")

    env = clean_env()
    outside = work / "outside-repo"
    outside.mkdir()
    tripwire = str(venv_bin(venv, "tripwire"))
    expected = pyproject_version()

    step(f"CLI and import from {outside}")
    help_text = run([tripwire, "--help"], cwd=outside, env=env)
    if "--config" not in help_text or "--version" not in help_text:
        raise CheckFailed(f"`tripwire --help` does not list --config and --version:\n{help_text}")
    ok("tripwire --help")

    version_line = run([tripwire, "--version"], cwd=outside, env=env).strip()
    if version_line != f"tripwire {expected}":
        raise CheckFailed(f"`tripwire --version` printed {version_line!r}, expected 'tripwire {expected}'")
    ok(f"tripwire --version -> {version_line}")

    probe = (
        "import sys, tripwire\n"
        "from pathlib import Path\n"
        "print(tripwire.__version__)\n"
        "print(Path(tripwire.__file__).resolve())\n"
        "print(Path(sys.prefix).resolve())\n"
    )
    version, module_file, prefix = run([str(python), "-c", probe], cwd=outside, env=env).splitlines()
    if version != expected:
        raise CheckFailed(f"tripwire.__version__ is {version!r}, pyproject.toml says {expected!r}")
    ok(f"tripwire.__version__ == {version}")
    if not Path(module_file).is_relative_to(Path(prefix)):
        raise CheckFailed(f"tripwire was imported from {module_file}, not from the venv at {prefix}")
    if Path(module_file).is_relative_to(REPO):
        raise CheckFailed(f"tripwire was imported from the checkout ({module_file})")
    ok(f"imported from the venv ({module_file})")

    demo = run([tripwire, "demo"], cwd=outside, env=env)
    if "Judge: LEAKED" not in demo or "Judge: HELD" not in demo:
        raise CheckFailed(f"`tripwire demo` does not show both verdicts:\n{demo}")
    ok("tripwire demo")

    run([tripwire, "init", "threat_model.yaml"], cwd=outside, env=env)
    load = (
        "import sys\n"
        "from importlib.resources import files\n"
        "from tripwire.config.loader import load_config\n"
        "for path in sys.argv[1:]:\n"
        "    cfg = load_config(path)\n"
        "    print(path, '->', len(cfg.models), 'model(s),', len(cfg.attacks), 'attack(s)')\n"
        "pkg = files('tripwire.config')\n"
        "for name in ('threat_model.example.yaml', 'ci.example.yaml'):\n"
        "    cfg = load_config(str(pkg / name))\n"
        "    print(name, '->', len(cfg.models), 'model(s),', len(cfg.attacks), 'attack(s)')\n"
    )
    out = run([str(python), "-c", load, "threat_model.yaml"], cwd=outside, env=env)
    for line in out.strip().splitlines():
        ok(f"load_config {line}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--dist", type=Path,
                        help="check the wheel and sdist in this directory (built there if it has no wheel); "
                             "default: build into a temporary directory")
    parser.add_argument("--skip-twine", action="store_true",
                        help="skip `twine check` (it downloads twine through uvx)")
    args = parser.parse_args(argv)

    if shutil.which("uv") is None:
        print("error: uv is not on PATH (https://docs.astral.sh/uv/)", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="tripwire-package-check-") as tmp:
        work = Path(tmp)
        dist = args.dist.resolve() if args.dist else work / "dist"
        dist.mkdir(parents=True, exist_ok=True)
        try:
            wheel, sdist = build(dist)
            if not args.skip_twine:
                twine_check(wheel, sdist)
            check_wheel_contents(wheel)
            check_sdist_contents(sdist)
            check_installed_wheel(wheel, work)
        except CheckFailed as exc:
            print(f"\nFAILED: {exc}", file=sys.stderr)
            return 1
    print("\nAll package checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
