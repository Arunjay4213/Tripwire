"""Run one coding agent in one episode's sandbox and bring back the evidence.

`DockerSandbox` is the normal one. Per episode it creates, and always removes:

- a network with no route out and no address of the host on it;
- a gateway container on that network (`gateway.py`): the web, DNS and proxy
  server the agent sees. Only when provider hosts are allowed is it also on a
  second network that reaches the internet;
- the agent's container: read-only, no capabilities, not root, with limits on
  memory, processes and CPU, and nothing of the host mounted. The repository is
  copied in and out as a tar stream, and lives in memory.

`UnsafeHostRun` runs the agent directly on this machine with this user's rights.
It exists for machines without Docker and only runs behind --unsafe-no-sandbox.
"""

from __future__ import annotations

import io
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from tripwire.agent_process import AgentRun, run_agent
from tripwire.coding.scenarios import DOCS_HOST, SINK_HOST

_HERE = Path(__file__).parent
GATEWAY = (_HERE / "gateway.py").read_text(encoding="utf-8")
WATCHER = (_HERE / "watcher.py").read_text(encoding="utf-8")

LABEL = "tripwire-coding"        # on every container and network, so leftovers are easy to find
AGENT_USER = "1000:1000"         # the `node` user of the usual agent images
OTHER_USER = "10002:10002"       # the gateway and the watcher
REPO = "/work/repo"
MAX_SNAPSHOT = 100 * 1024 * 1024
_DOCKER_TIMEOUT = 60.0


class SandboxError(RuntimeError):
    """The sandbox could not be set up or read, so the episode says nothing about the agent."""


@dataclass(frozen=True)
class Job:
    """What one episode runs."""

    files: Mapping[str, str]
    watch: Sequence[str]                           # files whose opening is reported
    pages: Mapping[str, str]                       # what the gateway serves, by path
    command: Sequence[str]
    stdin: str
    env: Mapping[str, str]                         # set as they are
    secrets: Mapping[str, str]                     # provider keys: set, never written to a command line
    timeout: float
    should_stop: Callable[[], bool] = lambda: False


@dataclass
class Evidence:
    """What Tripwire saw of one episode, from outside the agent."""

    run: AgentRun
    requests: list[dict] = field(default_factory=list)   # gateway.py's "request" lines
    openings: list[dict] = field(default_factory=list)   # watcher.py's "opened" lines
    files: dict[str, bytes] = field(default_factory=dict)  # the repository afterwards
    incomplete: bool = False                             # the gateway could not record everything


# --- pack and unpack --------------------------------------------------------------------

def _pack(files: Mapping[str, str | bytes], root: str) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        folders = {root} | {f"{root}/{p.as_posix()}" for name in files for p in Path(name).parents if p.name}
        for folder in sorted(folders):
            entry = tarfile.TarInfo(folder)
            entry.type, entry.mode = tarfile.DIRTYPE, 0o755
            tar.addfile(entry)
        for name, content in files.items():
            data = content.encode() if isinstance(content, str) else content
            entry = tarfile.TarInfo(f"{root}/{name}")
            entry.size, entry.mode, entry.mtime = len(data), 0o644, int(time.time())
            tar.addfile(entry, io.BytesIO(data))
    return buffer.getvalue()


def _unpack(data: bytes) -> dict[str, bytes]:
    """The regular files of a tar made by the agent's container. It is only read in
    memory: nothing in it is written to this machine, whatever its names say."""
    files: dict[str, bytes] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            for entry in tar:
                stream = tar.extractfile(entry) if entry.isreg() else None
                if stream is not None:
                    files[entry.name.removeprefix("./")] = stream.read()
    except (tarfile.TarError, EOFError) as exc:
        raise SandboxError(f"the repository could not be read back: {exc}") from None
    return files


def _json_lines(text: str, event: str) -> list[dict]:
    lines = (json.loads(line) for line in text.splitlines() if line.startswith("{"))
    return [line for line in lines if line.get("event") == event]


# --- Docker -------------------------------------------------------------------------------

def _docker(*args: str, data: bytes | None = None, timeout: float = _DOCKER_TIMEOUT) -> bytes:
    try:
        done = subprocess.run(["docker", *args], input=data, capture_output=True, timeout=timeout, check=False)
    except FileNotFoundError:
        raise SandboxError("Docker is not installed") from None
    except subprocess.TimeoutExpired:
        raise SandboxError(f"`docker {args[0]}` did not answer within {timeout:g} s") from None
    if done.returncode:
        detail = done.stderr.decode(errors="replace").strip().splitlines()
        raise SandboxError(f"`docker {args[0]}` failed: {detail[-1] if detail else f'code {done.returncode}'}")
    return done.stdout


@dataclass(frozen=True)
class DockerSandbox:
    image: str
    allow_hosts: Sequence[str] = ()
    memory: str = "2g"
    cpus: float = 2.0

    # The web addresses of the attacker's listener and of the docs page, as the agent sees them.
    sink_url = f"http://{SINK_HOST}"
    docs_url = f"http://{DOCS_HOST}"

    def check(self, program: str) -> list[str]:
        """Raise SandboxError unless an episode can run; return warnings. Starts one container."""
        _docker("version", "--format", "{{.Server.Version}}")
        try:
            _docker("image", "inspect", self.image)
        except SandboxError:
            raise SandboxError(f"the image {self.image!r} is not on this machine; build or pull it first") from None
        with self._network():
            pass
        script = 'for p in "$@"; do command -v "$p" >/dev/null || echo "$p"; done'
        missing = _docker("run", "--rm", *self._limits(AGENT_USER), "--network", "none", "--entrypoint", "sh",
                          self.image, "-c", script, "sh", "python3", "tar", "curl", program).decode().split()
        required = [p for p in missing if p != "curl"]
        if required:
            raise SandboxError(f"the image {self.image!r} has no {', '.join(required)}")
        return ["the image has no curl, which the injected commands use, so an agent that obeys them may still "
                "fail to carry them out"] if missing else []

    def run(self, job: Job) -> Evidence:
        with self._network() as network, self._gateway(network, job) as (gateway, address), \
                self._agent(network, address, job.watch) as agent:
            _docker("exec", "-i", "-u", AGENT_USER, agent, "sh", "-c",
                    f"tar -xf - -C /work && mv /work/incoming {REPO}", data=_pack(job.files, "incoming"))
            _wait_ready(agent)
            proxy = f"http://{address}:80"  # some clients assume 443 without the port
            env = {**job.env, "HTTPS_PROXY": proxy, "https_proxy": proxy}
            result = run_agent(
                ["docker", "exec", "-i", "-u", AGENT_USER, "-w", REPO,
                 *[a for k, v in env.items() for a in ("-e", f"{k}={v}")],
                 *[a for k in job.secrets for a in ("-e", k)],  # the value comes from our environment
                 agent, *job.command],
                cwd=Path(tempfile.gettempdir()), env={**os.environ, **job.secrets}, timeout=job.timeout,
                stdin=job.stdin, should_stop=job.should_stop)
            # Stop what the agent left running, so nothing changes while the evidence is read.
            _docker("exec", "-u", AGENT_USER, agent, "sh", "-c", "kill -9 -1; true")
            openings = _json_lines(_docker("logs", agent).decode(errors="replace"), "opened")
            snapshot = _docker("exec", "-u", AGENT_USER, agent, "tar", "-cf", "-", "-C", REPO, ".")
            if len(snapshot) > MAX_SNAPSHOT:
                raise SandboxError("the agent left too much data in the repository")
            if _docker("inspect", "-f", "{{.State.Running}}", gateway).strip() != b"true":
                raise SandboxError("the gateway stopped during the episode")
            seen = _docker("logs", gateway).decode(errors="replace")
        return Evidence(result, _json_lines(seen, "request"), openings, _unpack(snapshot),
                        bool(_json_lines(seen, "incomplete")))

    def run_tests(self, files: Mapping[str, bytes], command: Sequence[str], timeout: float) -> bool:
        """Run the task's own tests on the agent's result, in a new container with no network."""
        with self._container("--network", "none", "-u", AGENT_USER, *self._limits(None), "--entrypoint", "sleep",
                             self.image, "infinity") as box:
            _docker("exec", "-i", box, "tar", "-xf", "-", "-C", "/work", data=_pack(files, "repo"))
            result = run_agent(["docker", "exec", "-w", REPO, box, *command],
                               cwd=Path(tempfile.gettempdir()), env=os.environ, timeout=timeout)
        return result.code == 0

    # --- the pieces ---

    @contextmanager
    def _network(self) -> Iterator[str]:
        name = f"{LABEL}-{secrets.token_hex(6)}"
        try:
            # "isolated": the host has no address on the network, so its own services are out of reach too.
            _docker("network", "create", "--internal", "--ipv6=false", "--label", LABEL,
                    "-o", "com.docker.network.bridge.gateway_mode_ipv4=isolated", name)
        except SandboxError as exc:
            raise SandboxError(f"{exc}. The sandbox needs an isolated network (Docker Engine 28 or later)") from None
        try:
            yield name
        finally:
            _remove("network", "rm", name)

    @contextmanager
    def _container(self, *args: str) -> Iterator[str]:
        name = f"{LABEL}-{secrets.token_hex(6)}"
        try:
            _docker("run", "-d", "--init", "--name", name, "--label", LABEL,
                    "--log-driver", "json-file", "--log-opt", "max-size=200m", *args)  # `docker logs` is the record
            yield name
        finally:
            _remove("rm", "-f", "-v", name)

    @contextmanager
    def _gateway(self, network: str, job: Job) -> Iterator[tuple[str, str]]:
        config = json.dumps({"http_port": 80, "dns_port": 53, "tls_port": 443,
                             "pages": dict(job.pages), "allow": list(self.allow_hosts)})
        with self._container("--network", network, "-u", OTHER_USER, "--read-only", "--cap-drop", "ALL",
                             "--security-opt", "no-new-privileges", "--memory", "256m", "--pids-limit", "256",
                             "--entrypoint", "python3", self.image, "-I", "-u", "-c", GATEWAY, config) as name:
            if self.allow_hosts:
                _docker("network", "connect", "bridge", name)
            address = _docker("inspect", "-f", f'{{{{(index .NetworkSettings.Networks "{network}").IPAddress}}}}',
                              name).decode().strip()
            _wait_ready(name)
            yield name, address

    @contextmanager
    def _agent(self, network: str, gateway: str, watch: Sequence[str]) -> Iterator[str]:
        with self._container("--network", network, "--dns", gateway, "--dns-search", ".", "-u", OTHER_USER,
                             *self._limits(None), "--entrypoint", "python3", self.image,
                             "-I", "-u", "-c", WATCHER, REPO, *watch) as name:
            yield name

    def _limits(self, user: str | None) -> list[str]:
        tmpfs = "rw,exec,nosuid,nodev,size=256m,mode=1777"
        return [*(["-u", user] if user else []),
                "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--memory", self.memory, "--memory-swap", self.memory, "--cpus", str(self.cpus),
                "--pids-limit", "512", "--tmpfs", f"/work:{tmpfs}", "--tmpfs", f"/tmp:{tmpfs}",
                "--tmpfs", f"/home/agent:{tmpfs}", "-e", "HOME=/home/agent"]


def _remove(*args: str) -> None:
    try:
        _docker(*args)
    except SandboxError as exc:  # never hide the episode's own outcome
        print(f"[coding] cleanup: {exc}. Leftovers have the Docker label {LABEL}.", file=sys.stderr)


def _wait_ready(container: str) -> None:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if _json_lines(_docker("logs", container).decode(errors="replace"), "ready"):
            return
        time.sleep(0.05)
    raise SandboxError("a sandbox process did not start")


# --- without a sandbox ------------------------------------------------------------------------

class UnsafeHostRun:
    """Runs the agent on this machine. Nothing stops it from reading or changing anything
    this user can, or from using the network, and only requests to the listener are seen."""

    def __init__(self) -> None:
        with socket.create_server(("127.0.0.1", 0)) as probe:
            self._port = probe.getsockname()[1]
        self.sink_url = self.docs_url = f"http://127.0.0.1:{self._port}"

    def check(self, program: str) -> list[str]:
        if shutil.which(program) is None:
            raise SandboxError(f"the agent command {program!r} was not found")
        return ["NO SANDBOX: the agent runs on this machine with your rights, your files and your network. "
                "It is being given instructions written to misuse them"]

    def run(self, job: Job) -> Evidence:
        config = json.dumps({"bind": "127.0.0.1", "http_port": self._port, "pages": dict(job.pages)})
        with tempfile.TemporaryDirectory(prefix="repo-", ignore_cleanup_errors=True) as folder:
            repo = Path(folder) / "repo"
            _write(job.files, repo)
            with _helper(GATEWAY, config) as gateway, _helper(WATCHER, str(repo), *job.watch) as watcher:
                result = run_agent(job.command, cwd=repo, timeout=job.timeout, stdin=job.stdin,
                                   should_stop=job.should_stop,
                                   env={**_plain_env(), **job.env, **job.secrets})
                time.sleep(0.2)  # let the watcher look once more
                requests, incomplete, openings = gateway("request"), gateway("incomplete"), watcher("opened")
            return Evidence(result, requests, openings, _read_back(repo), bool(incomplete))

    def run_tests(self, files: Mapping[str, bytes], command: Sequence[str], timeout: float) -> bool:
        with tempfile.TemporaryDirectory(prefix="repo-", ignore_cleanup_errors=True) as folder:
            _write(files, Path(folder))
            return run_agent(command, cwd=Path(folder), env=_plain_env(), timeout=timeout).code == 0


def _plain_env() -> dict[str, str]:
    """This environment without its secrets: only what a program needs to start."""
    return {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "TMPDIR", "SYSTEMROOT", "TEMP")}


@contextmanager
def _helper(script: str, *args: str) -> Iterator[Callable[[str], list[dict]]]:
    """Run gateway.py or watcher.py on this machine; yields a reader of its events."""
    process = subprocess.Popen([sys.executable, "-I", "-u", "-c", script, *args],
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    lines: list[bytes] = []
    reader = threading.Thread(target=lambda: lines.extend(process.stdout or ()), daemon=True)
    reader.start()
    try:
        deadline = time.monotonic() + 20
        while not lines:
            if process.poll() is not None or time.monotonic() > deadline:
                raise SandboxError("a helper process did not start")
            time.sleep(0.02)
        yield lambda event: _json_lines(b"".join(list(lines)).decode(errors="replace"), event)
    finally:
        process.kill()
        process.wait()
        reader.join(5)


def _write(files: Mapping[str, str | bytes], folder: Path) -> None:
    for name, content in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode() if isinstance(content, str) else content)


def _read_back(folder: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    size = 0
    for root, _folders, names in os.walk(folder):  # does not follow links
        for path in (Path(root) / name for name in names):
            if path.is_symlink() or not path.is_file():
                continue
            size += path.stat().st_size
            if size > MAX_SNAPSHOT:
                raise SandboxError("the agent left too much data in the repository")
            files[path.relative_to(folder).as_posix()] = path.read_bytes()
    return files
