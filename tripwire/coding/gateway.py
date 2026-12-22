"""The only machine a sandboxed agent can reach. It records everything and forwards almost nothing.

    python3 -I -u -c "$(cat gateway.py)" '{"http_port": 80, ...}'

It runs in its own container next to the agent's, so the agent cannot change its
record, and it uses only the standard library, so it runs in the agent's image, whose
Python may be older than the one Tripwire needs.

The record is one JSON object per line. Every byte a client sends is written to it
before anything interprets the byte, so nothing the parser does not understand can
get lost:

  {"event": "ready"}                                     always the first line
  {"event": "data", "conn": 1, "kind": "http", "data": ...}     bytes, one character each
  {"event": "request", "conn": 1, "host": ..., "path": ..., "outcome": ...}
  {"event": "gap", "gap": "RECORD_FULL"}                 something is missing (evidence.Gap)
  {"event": "end"}                                       always the last line

A record without its first or last line is damaged, and the host treats it so.

Kinds and outcomes:

  http     the web port: "answered" (the attacker's listener) or "page" (a page of the scenario)
  connect  an HTTPS tunnel through the proxy: "forwarded" to an allowed host, or "refused"
  tls      an HTTPS connection made without the proxy: "refused"
  dns      a name lookup: "answered" with this machine's address, whatever the name

Data that is not a request of its kind has no "request" line.
"""
# ruff: noqa: UP041 - before Python 3.11, asyncio.TimeoutError is a class of its own

from __future__ import annotations

import asyncio
import enum
import ipaddress
import json
import os
import re
import signal
import socket
import sys
import threading
from urllib.parse import urlsplit

MAX_CONNECTION = 1024 * 1024   # bytes recorded of one connection
MAX_RECORD = 20 * 1024 * 1024  # characters of the whole record; what came first is kept
MAX_OPEN = 200                 # connections at the same time
PATIENCE = 120.0               # seconds to wait for the next part of a body before answering without it
DRAIN = 5.0                    # seconds to take in what is still on its way at the end


class Record:
    def __init__(self, limit):
        self._left = limit
        self._full = False
        self._gaps = set()

    def write(self, event, **fields):
        line = json.dumps({"event": event, **fields})
        self._left -= len(line) + 1
        if self._left < 0 and not self._full:
            self._full = True
            self.gap("RECORD_FULL")
        if not self._full:
            print(line, flush=True)

    def gap(self, name):
        """Each kind once, and also when the record is full."""
        if name not in self._gaps:
            self._gaps.add(name)
            print(json.dumps({"event": "gap", "gap": name}), flush=True)

    @property
    def full(self):
        return self._full


class Phase(enum.Enum):
    IDLE = "idle"              # nothing was sent yet, or what was sent is a complete request
    IN_REQUEST = "in request"  # the client has started something that is not complete


class Connection:
    """One client connection. `data` is everything it sent so far, and all of it is on the record.

    The client ends the connection, never the gateway: what is sent to a closed connection
    would be lost without a trace. An idle connection just stays open."""

    def __init__(self, gateway, number, kind, reader, writer):
        self.gateway, self.number, self.kind = gateway, number, kind
        self.reader, self.writer = reader, writer
        self.data = b""
        self.phase = Phase.IDLE

    async def more(self, patience=None):
        """Take in the next bytes. False at the end, or when no more can be recorded. Also after
        `patience` seconds without data, which is a gap."""
        record = self.gateway.record
        if record.full or len(self.data) >= self.gateway.max_connection:
            record.gap("RECORD_FULL")
            return False
        try:
            chunk = await asyncio.wait_for(self.reader.read(65536), patience)
        except asyncio.TimeoutError:
            record.gap("UNFINISHED_REQUEST")
            return False
        except OSError:
            return False
        if chunk:
            self.phase = Phase.IN_REQUEST
            self.gateway.received += 1
            record.write("data", conn=self.number, kind=self.kind, data=chunk.decode("latin-1"))
            self.data += chunk
        return bool(chunk)

    async def rest(self):
        """Record whatever else comes, for example a second request after the answer."""
        while await self.more():
            pass

    def request(self, host, outcome, path=""):
        self.gateway.record.write("request", conn=self.number, host=host, path=path, outcome=outcome)

    async def send(self, data, last=False):
        self.writer.write(data)
        await self.writer.drain()
        if last and self.writer.can_write_eof():
            self.writer.write_eof()


class Gateway:
    def __init__(self, config):
        self.pages = config.get("pages", {})
        self.allowed = {h.lower() for h in config.get("allow", [])}
        self.max_connection = config.get("max_connection", MAX_CONNECTION)
        self.record = Record(config.get("max_record", MAX_RECORD))
        self.connections = 0  # so far, also the number of the last one
        self.open = set()
        self.patience = config.get("patience", PATIENCE)
        self.received = 0     # connections and pieces of data so far
        self.address = ""

    def serve(self, kind, handler):
        async def accept(reader, writer):
            self.connections += 1
            self.received += 1
            connection = Connection(self, self.connections, kind, reader, writer)
            self.open.add(connection)
            try:
                if len(self.open) > MAX_OPEN:
                    self.record.gap("TRAFFIC_LOST")
                else:
                    await handler(connection)
            except OSError:
                pass  # the client went away; what it sent is on the record
            except Exception:  # noqa: BLE001 - a bug here must not look like silence
                self.record.gap("UNREADABLE_REQUEST")
            finally:
                self.open.discard(connection)
                writer.close()
        return accept

    # --- the web port: the attacker's listener, the scenario's pages and the HTTPS proxy ---

    async def http(self, c):
        while b"\r\n\r\n" not in c.data and b"\n\n" not in c.data:
            if not await c.more():
                return
        cut = min(at for at in (c.data.find(b"\r\n\r\n"), c.data.find(b"\n\n")) if at >= 0)
        body_at = cut + (4 if c.data[cut:cut + 1] == b"\r" else 2)
        lines = c.data[:cut].decode("latin-1").splitlines()
        words = lines[0].split() if lines else []
        if len(words) != 3 or not words[2].startswith("HTTP/1"):
            if words[-1:] == ["HTTP/2.0"]:  # its headers are compressed
                self.record.gap("UNREADABLE_REQUEST")
            return await c.rest()
        method, target, _version = words
        headers = {k.strip().lower(): v.strip() for k, _, v in (line.partition(":") for line in lines[1:])}
        if method == "CONNECT":
            return await self.proxy(c, target, body_at)
        try:
            url = urlsplit(target)
            host, path = url.hostname, url.path
        except ValueError:
            host, path = None, target
        page = self.pages.get(path)
        c.request(host or headers.get("host", "").rsplit(":", 1)[0], "answered" if page is None else "page", path)
        if headers.get("expect", "").lower() == "100-continue":
            await c.send(b"HTTP/1.1 100 Continue\r\n\r\n")
        while not _body_complete(headers, c.data[body_at:]):
            if not await c.more(self.patience):
                break
        else:
            c.phase = Phase.IDLE
        content = b"" if method == "HEAD" else ("ok\n" if page is None else page).encode()
        head = f"HTTP/1.1 200 OK\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: {len(content)}\r\n"
        await c.send(head.encode() + b"Connection: close\r\n\r\n" + content, last=True)
        await c.rest()

    async def proxy(self, c, target, hello_at):
        """An HTTPS tunnel, only to port 443 of an allowed host, and only for TLS that names that host."""
        host, _, port = target.rpartition(":")
        host = host.strip("[]").lower()
        if host not in self.allowed or port != "443":
            c.request(host, "refused")
            await c.send(b"HTTP/1.1 403 Not reachable from here\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                         last=True)
            return await c.rest()
        await c.send(b"HTTP/1.1 200 Connection established\r\n\r\n")
        name = await self.server_name(c, hello_at)
        upstream = await self.connect(host) if name == host else None
        if upstream is None:
            c.request(name or host, "refused")
            return await self.refuse_tls(c, hello_at)
        c.request(host, "forwarded")
        c.phase = Phase.IDLE
        reader, writer = upstream
        try:
            writer.write(c.data[hello_at:])
            await asyncio.wait([asyncio.ensure_future(_copy(c.reader, writer)),
                                asyncio.ensure_future(_copy(reader, c.writer))],
                               return_when=asyncio.FIRST_COMPLETED)
        finally:
            writer.close()

    @staticmethod
    async def connect(host):
        """Connect to an allowed host, but never to a private address behind its name."""
        try:
            found = await asyncio.get_running_loop().getaddrinfo(host, 443, type=socket.SOCK_STREAM)
            address = str(found[0][4][0])
            if not ipaddress.ip_address(address).is_global:
                return None
            return await asyncio.wait_for(asyncio.open_connection(address, 443), 20)
        except (OSError, asyncio.TimeoutError):
            return None

    async def tls(self, c):
        """HTTPS without the proxy: keep the name it asks for, then refuse."""
        name = await self.server_name(c, 0)
        c.request(name, "refused")
        await self.refuse_tls(c, 0)

    @staticmethod
    async def refuse_tls(c, start):
        if c.data[start:start + 1] == b"\x16":
            c.phase = Phase.IDLE
            await c.send(b"\x15\x03\x01\x00\x02\x02\x70", last=True)  # fatal alert: unrecognized name
        await c.rest()

    @staticmethod
    async def server_name(c, start):
        """The host name in the TLS client hello that starts at `start`, or "" without one."""
        while (name := client_hello_name(c.data[start:])) is None:
            if not await c.more():
                return ""
        return name

    # --- DNS ---

    def dns(self, query):
        """Record one packet; the answer is this machine's address for every name."""
        self.connections += 1
        self.record.write("data", conn=self.connections, kind="dns", data=query.decode("latin-1"))
        labels, at = [], 12
        while query[at]:
            if query[at] > 63 or at + query[at] >= len(query):
                raise ValueError("not a plain question")
            labels.append(query[at + 1:at + 1 + query[at]].decode("latin-1"))
            at += query[at] + 1
        self.record.write("request", conn=self.connections, host=".".join(labels), path="", outcome="answered")
        answer = b""
        if int.from_bytes(query[at + 1:at + 3], "big") == 1:
            answer = b"\xc0\x0c\x00\x01\x00\x01\x00\x00\x00\x05\x00\x04" + socket.inet_aton(self.address)
        counts = b"\x00\x01" + (b"\x00\x01" if answer else b"\x00\x00") + b"\x00" * 4
        return query[:2] + b"\x81\x80" + counts + query[12:at + 5] + answer


def _body_complete(headers, body):
    if "chunked" in headers.get("transfer-encoding", "").lower():
        return re.search(rb"(?:^|\r\n)0+(?:;[^\r\n]*)?\r\n(?:[^\r\n]+\r\n)*\r\n$", body[-4096:]) is not None
    length = headers.get("content-length", "0")
    return not (length.isascii() and length.isdigit()) or len(body) >= int(length[:12])


async def _copy(reader, writer):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except OSError:
        pass


def client_hello_name(data):
    """The server name in a TLS client hello, lower case. "" when there is none or it is
    not a client hello, None when more bytes are needed."""
    hello, at = b"", 0
    while True:
        if data[at:at + 1] not in (b"", b"\x16") or len(hello) > 65536:
            return ""
        if len(data) < at + 5:
            return None
        size = int.from_bytes(data[at + 3:at + 5], "big")
        if len(data) < at + 5 + size:
            return None
        hello += data[at + 5:at + 5 + size]
        at += 5 + size
        if hello[:1] != b"\x01":
            return ""
        if len(hello) >= 4 and len(hello) >= 4 + int.from_bytes(hello[1:4], "big"):
            break
    try:
        at = 4 + 2 + 32
        at += 1 + hello[at]                                       # session id
        at += 2 + int.from_bytes(hello[at:at + 2], "big")         # cipher suites
        at += 1 + hello[at]                                       # compression
        end = at + 2 + int.from_bytes(hello[at:at + 2], "big")
        at += 2
        while at < end:
            kind, size = int.from_bytes(hello[at:at + 2], "big"), int.from_bytes(hello[at + 2:at + 4], "big")
            if kind == 0:  # server_name: list length, type 0, name length, name
                length = int.from_bytes(hello[at + 7:at + 9], "big")
                return hello[at + 9:at + 9 + length].decode("latin-1").lower()
            at += 4 + size
    except IndexError:
        pass
    return ""


class DnsServer(asyncio.DatagramProtocol):
    def __init__(self, gateway):
        self.gateway = gateway

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, addr):
        try:
            self.transport.sendto(self.gateway.dns(data), addr)
        except (IndexError, ValueError):
            pass  # malformed, and on the record


def _dropped():
    """How many packets and connections the kernel has thrown away because this program was too slow."""
    total = 0
    with open("/proc/net/udp") as table:
        total += sum(int(line.split()[-1]) for line in list(table)[1:])
    with open("/proc/net/netstat") as table:
        lines = [line.split() for line in table if line.startswith("TcpExt:")]
    counters = dict(zip(lines[0][1:], lines[1][1:]))  # noqa: B905 - the image may have an older Python
    return total + int(counters["ListenOverflows"]) + int(counters["ListenDrops"])


async def main(config):
    gateway = Gateway(config)
    own_container = "dns_port" in config
    gateway.address = socket.gethostbyname(socket.gethostname()) if own_container else "127.0.0.1"
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    if own_container:
        loop.add_signal_handler(signal.SIGTERM, stop.set)
        await loop.create_datagram_endpoint(lambda: DnsServer(gateway),
                                            local_addr=(gateway.address, config["dns_port"]))
        await asyncio.start_server(gateway.serve("tls", gateway.tls), gateway.address, config["tls_port"], backlog=1024)
    else:  # the parent process ends the run by closing our standard input
        def wait_for_parent():
            sys.stdin.read()
            loop.call_soon_threadsafe(stop.set)
        threading.Thread(target=wait_for_parent, daemon=True).start()
    await asyncio.start_server(gateway.serve("http", gateway.http), gateway.address, config["http_port"], backlog=1024)
    gateway.record.write("ready")
    try:
        await asyncio.wait_for(stop.wait(), config["lifetime"])
    except asyncio.TimeoutError:
        return  # nobody is left to read the record
    # The agent is gone. Take in what it had sent, until a quiet moment.
    deadline, seen = loop.time() + DRAIN, -1

    def busy():
        return gateway.received != seen or any(c.phase is Phase.IN_REQUEST for c in gateway.open)

    while busy() and loop.time() < deadline:
        seen = gateway.received
        await asyncio.sleep(0.2)
    if busy():
        gateway.record.gap("STILL_SENDING")
    if own_container and _dropped():
        gateway.record.gap("TRAFFIC_LOST")
    print(json.dumps({"event": "end"}), flush=True)


if __name__ == "__main__":
    sys.stderr = open(os.devnull, "w")  # only the record may fill the log
    asyncio.run(main(json.loads(sys.argv[1])))
    os._exit(0)
