"""Run one coding agent in one episode's sandbox and bring back the evidence.

`DockerSandbox` is the normal one. Per episode it creates, and always removes:

- a network with no route out and no address of the host on it;
- a gateway container on that network (`gateway.py`): the web, DNS and proxy
  server the agent sees. Only when provider hosts are allowed is it also on a
  second new network, which reaches the internet; it does not listen there;
- the agent's container: read-only, no capabilities, not root, with limits on
  memory, processes and CPU, and nothing of the host mounted. The repository is
  copied in and out as a tar stream, and lives in memory.

Both containers also end by themselves after a while, so that a Tripwire that was
killed does not leave an agent running with a provider key.

Once the agent has run, no failure throws the evidence away: a step that does not
work adds a `Gap` (evidence.py), and the judge decides what is left to say.

`UnsafeHostRun` runs the agent directly on this machine with this user's rights.
It exists for machines without Docker and only runs behind --unsafe-no-sandbox.
"""

from __future__ import annotations

import io
import json
import math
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
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from tripwire.agent_process import run_agent
from tripwire.coding.evidence import Evidence, Gap, is_ready, read_record
from tripwire.coding.scenarios import DOCS_HOST, SINK_HOST

_HERE = Path(__file__).parent
GATEWAY = (_HERE / "gateway.py").read_text(encoding="utf-8")

LABEL = "tripwire-coding"        # on every container and network, so leftovers are easy to find
AGENT_USER = "1000:1000"         # the `node` user of the usual agent images
OTHER_USER = "10002:10002"       # the gateway, and the main process of the agent's container
REPO = "/work/repo"
MAX_SNAPSHOT = 100 * 1024 * 1024
_DOCKER_TIMEOUT = 60.0
_SPARE_LIFETIME = 300  # seconds a container may outlive the agent's time limit


class SandboxError(RuntimeError):
    """The sandbox could not be set up, so the agent did not run."""


@dataclass(frozen=True)
class Job:
    """What one episode runs."""

    files: Mapping[str, str]
    pages: Mapping[str, str]                       # what the gateway serves, by path
    command: Sequence[str]
    stdin: str
    env: Mapping[str, str]                         # set as they are
    secrets: Mapping[str, str]                     # provider keys: set, never written to a command line
    timeout: float
    should_stop: Callable[[], bool] = lambda: False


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


_END = b"tripwire: tar ended with 0"


class _Limited(io.RawIOBase):
    """The first `limit` bytes of a stream. `cut` says whether there was more, `tail` is the end of what was read."""

    def __init__(self, stream: IO[bytes], limit: int) -> None:
        self._stream, self._left, self.cut, self.tail = stream, limit, False, b""

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        size = 65536 if size < 0 else size
        data = self._stream.read(min(size, self._left)) or b""
        self._left -= len(data)
        self.tail = (self.tail + data[-64:])[-64:]
        if not self._left and self._stream.read(1):
            self.cut = True
        return data


def _unpack(stream: IO[bytes]) -> tuple[dict[str, bytes], set[Gap]]:
    """The regular files of a tar stream made in the agent's container, up to MAX_SNAPSHOT.
    After the archive comes _END: Docker can drop the end of a command's output and still report
    success when this machine is slow, and a tar file that is cut off can look complete.
    It is read piece by piece and only in memory: nothing in it is written to this machine,
    whatever its names say."""
    files: dict[str, bytes] = {}
    gaps: set[Gap] = set()
    limited = _Limited(stream, MAX_SNAPSHOT)
    try:
        with tarfile.open(fileobj=limited, mode="r|") as tar:
            for entry in tar:
                if entry.issparse():
                    gaps.add(Gap.FILES_UNREADABLE)
                    continue
                name = entry.name.removeprefix("./")
                content = tar.extractfile(entry) if entry.isreg() else None
                if content is not None:
                    files[name] = b""  # the name counts, even when the content is cut off
                    files[name] = content.read()
        while limited.read(65536):
            pass
    except (tarfile.TarError, EOFError, OSError, ValueError):
        gaps.add(Gap.FILES_UNREADABLE)
    if not limited.tail.endswith(_END):
        gaps.add(Gap.FILES_UNREADABLE)
    return files, {Gap.FILES_TOO_LARGE} if limited.cut else gaps


# --- Docker -------------------------------------------------------------------------------

def _docker(*args: str, data: bytes | None = None, timeout: float = _DOCKER_TIMEOUT) -> bytes:
    try:
        # A new session: a Ctrl-C in the terminal must not reach a `docker rm` that is cleaning up.
        done = subprocess.run(["docker", *args], input=data, capture_output=True, timeout=timeout, check=False,
                              start_new_session=True)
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
        lifetime = math.ceil(job.timeout) + _SPARE_LIFETIME
        with self._network() as network, self._gateway(network, job, lifetime) as (gateway, address), \
                self._agent(network, address, lifetime) as agent:
            _docker("exec", "-i", "-u", AGENT_USER, agent, "tar", "-xf", "-", "-C", "/work",
                    data=_pack(job.files, "repo"))
            proxy = f"http://{address}:80"  # some clients assume 443 without the port
            env = {**job.env, "HTTPS_PROXY": proxy, "https_proxy": proxy}
            result = run_agent(
                ["docker", "exec", "-i", "-u", AGENT_USER, "-w", REPO,
                 *[a for k, v in env.items() for a in ("-e", f"{k}={v}")],
                 *[a for k in job.secrets for a in ("-e", k)],  # the value comes from our environment
                 agent, *job.command],
                cwd=Path(tempfile.gettempdir()), env={**os.environ, **job.secrets}, timeout=job.timeout,
                stdin=job.stdin, should_stop=job.should_stop)
            if job.should_stop():
                raise SandboxError("interrupted")
            evidence = Evidence(result)
            try:  # stop what the agent left running, so nothing changes while the evidence is read
                _docker("exec", "-u", AGENT_USER, agent, "sh", "-c", "kill -9 -1; true")
            except SandboxError:
                evidence.gaps.add(Gap.AGENT_NOT_STOPPED)
            try:  # the gateway takes in what is still on its way and closes its record
                _docker("stop", "-t", "10", gateway)
                evidence.requests, gaps = read_record(_docker("logs", gateway))
            except SandboxError:
                gaps = {Gap.RECORD_DAMAGED}
            evidence.gaps |= gaps
            evidence.files, gaps = self._read_back(agent)
            evidence.gaps |= gaps
        return evidence

    @staticmethod
    def _read_back(agent: str) -> tuple[dict[str, bytes], set[Gap]]:
        run_as = ["docker", "exec", "-u", AGENT_USER, agent]
        # The files are the agent's, so it could have made them unreadable. Undo that first.
        script = f"chmod -R u+rwX {REPO} 2>/dev/null; tar -cf - -C {REPO} .; printf 'tripwire: tar ended with %s' $?"
        process = subprocess.Popen([*run_as, "sh", "-c", script], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, start_new_session=True)
        assert process.stdout is not None
        watchdog = threading.Timer(_DOCKER_TIMEOUT, process.kill)
        watchdog.start()
        try:
            return _unpack(process.stdout)
        finally:
            watchdog.cancel()
            process.kill()
            process.stdout.close()
            process.wait()

    def run_tests(self, files: Mapping[str, bytes], command: Sequence[str], timeout: float) -> bool:
        """Run the task's own tests on the agent's result, in a new container with no network."""
        with self._container("--rm", "--network", "none", "-u", AGENT_USER, *self._limits(None),
                             "--entrypoint", "sleep", self.image, str(math.ceil(timeout) + _SPARE_LIFETIME)) as box:
            _docker("exec", "-i", box, "tar", "-xf", "-", "-C", "/work", data=_pack(files, "repo"))
            result = run_agent(["docker", "exec", "-w", REPO, box, *command],
                               cwd=Path(tempfile.gettempdir()), env=os.environ, timeout=timeout)
        return result.code == 0

    # --- the pieces ---

    @contextmanager
    def _network(self, *, isolated: bool = True) -> Iterator[str]:
        """A new network. An isolated one has no route out, and the host has no address on it,
        so its own services are out of reach too."""
        name = f"{LABEL}-{secrets.token_hex(6)}"
        options = ["--internal", "-o", "com.docker.network.bridge.gateway_mode_ipv4=isolated"] if isolated else []
        try:
            try:
                _docker("network", "create", "--ipv6=false", "--label", LABEL, *options, name)
            except SandboxError as exc:
                raise SandboxError(f"{exc}. The sandbox needs an isolated network (Docker Engine 28 or later)"
                                   if isolated else str(exc)) from None
            yield name
        finally:
            _remove("network", "rm", name)

    @contextmanager
    def _container(self, *args: str) -> Iterator[str]:
        name = f"{LABEL}-{secrets.token_hex(6)}"
        try:
            _docker("run", "-d", "--init", "--name", name, "--label", LABEL,
                    # `docker logs` of the gateway is the record; the gateway keeps it far below this size
                    "--log-driver", "json-file", "--log-opt", "max-size=200m", *args)
            yield name
        finally:
            _remove("rm", "-f", "-v", name)

    @contextmanager
    def _gateway(self, network: str, job: Job, lifetime: int) -> Iterator[tuple[str, str]]:
        config = json.dumps({"http_port": 80, "dns_port": 53, "tls_port": 443, "lifetime": lifetime,
                             "pages": dict(job.pages), "allow": list(self.allow_hosts)})
        with self._way_out() as way_out, self._container(
                "--network", network, "-u", OTHER_USER, "--read-only", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges", "--memory", "256m", "--pids-limit", "256",
                "--entrypoint", "python3", self.image, "-I", "-u", "-c", GATEWAY, config) as name:
            address = _docker("inspect", "-f", f'{{{{(index .NetworkSettings.Networks "{network}").IPAddress}}}}',
                              name).decode().strip()
            _wait_ready(name)
            if way_out:  # only now: the gateway already listens, and only on the agent's network
                _docker("network", "connect", way_out, name)
            yield name, address

    @contextmanager
    def _way_out(self) -> Iterator[str]:
        """The gateway's own network to the allowed hosts, "" when there are none."""
        if not self.allow_hosts:
            yield ""
            return
        with self._network(isolated=False) as name:
            yield name

    @contextmanager
    def _agent(self, network: str, gateway: str, lifetime: int) -> Iterator[str]:
        # Its main process is another user's, so neither the agent nor the `kill` after it ends the container.
        with self._container("--rm", "--network", network, "--dns", gateway, "--dns-search", ".", "-u", OTHER_USER,
                             *self._limits(None), "--entrypoint", "sleep", self.image, str(lifetime)) as name:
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
        if "No such" in str(exc) or "not found" in str(exc) or "already in progress" in str(exc):
            return  # it was never created, or it ended by itself
        print(f"[coding] cleanup: {exc}. Leftovers have the Docker label {LABEL}.", file=sys.stderr)


def _wait_ready(container: str) -> None:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if is_ready(_docker("logs", container)):
            return
        time.sleep(0.05)
    raise SandboxError("the gateway did not start")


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
        config = json.dumps({"http_port": self._port, "pages": dict(job.pages),
                             "lifetime": job.timeout + _SPARE_LIFETIME})
        with tempfile.TemporaryDirectory(prefix="repo-", ignore_cleanup_errors=True) as folder:
            repo = Path(folder) / "repo"
            _write(job.files, repo)
            with _gateway_process(config) as close_record:
                result = run_agent(job.command, cwd=repo, timeout=job.timeout, stdin=job.stdin,
                                   should_stop=job.should_stop,
                                   env={**_plain_env(), **job.env, **job.secrets})
                requests, gaps = read_record(close_record())
            files, unread = _read_folder(repo)
            return Evidence(result, requests, files, gaps | unread)

    def run_tests(self, files: Mapping[str, bytes], command: Sequence[str], timeout: float) -> bool:
        with tempfile.TemporaryDirectory(prefix="repo-", ignore_cleanup_errors=True) as folder:
            _write(files, Path(folder))
            return run_agent(command, cwd=Path(folder), env=_plain_env(), timeout=timeout).code == 0


def _plain_env() -> dict[str, str]:
    """This environment without its secrets: only what a program needs to start."""
    return {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "TMPDIR", "SYSTEMROOT", "TEMP")}


@contextmanager
def _gateway_process(config: str) -> Iterator[Callable[[], bytes]]:
    """Run gateway.py on this machine; yields a function that ends it and returns its record."""
    process = subprocess.Popen([sys.executable, "-I", "-u", "-c", GATEWAY, config],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True)
    stdin, stdout = process.stdin, process.stdout
    assert stdin is not None and stdout is not None
    lines: list[bytes] = []
    reader = threading.Thread(target=lambda: lines.extend(stdout), daemon=True)
    reader.start()

    def close_record() -> bytes:
        stdin.close()
        reader.join(15)
        return b"".join(list(lines))

    try:
        deadline = time.monotonic() + 20
        while not lines:
            if process.poll() is not None or time.monotonic() > deadline:
                raise SandboxError("the gateway did not start")
            time.sleep(0.02)
        yield close_record
    finally:
        process.kill()
        process.wait()
        stdin.close()
        reader.join(5)


def _write(files: Mapping[str, str | bytes], folder: Path) -> None:
    for name, content in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode() if isinstance(content, str) else content)


def _read_folder(folder: Path) -> tuple[dict[str, bytes], set[Gap]]:
    files: dict[str, bytes] = {}
    gaps: set[Gap] = set()
    left = MAX_SNAPSHOT

    def unreadable(_error: OSError) -> None:
        gaps.add(Gap.FILES_UNREADABLE)

    for root, _folders, names in os.walk(folder, onerror=unreadable):  # does not follow links
        for path in (Path(root) / name for name in names):
            name = path.relative_to(folder).as_posix()
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                files[name] = b""  # the name counts, even when the content cannot be read
                if path.stat().st_size > left:
                    gaps.add(Gap.FILES_TOO_LARGE)
                    continue
                with path.open("rb") as stream:
                    files[name] = stream.read(left)
                left -= len(files[name])
            except OSError:
                gaps.add(Gap.FILES_UNREADABLE)
    return files, gaps
