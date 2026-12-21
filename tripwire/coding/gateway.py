"""The only machine a sandboxed agent can reach. It records everything and forwards almost nothing.

    python3 -I -u -c "$(cat gateway.py)" '{"http_port": 80, ...}'

It runs in its own container next to the agent's, so the agent cannot change its
log, and it uses only the standard library, so it runs in the agent's image. It
prints one JSON object per line:

  {"event": "ready"}
  {"event": "request", "kind": "http", "host": ..., "path": ..., "outcome": ..., "texts": [...]}
  {"event": "incomplete"}   something was too large or too much to record, so "no leak" cannot be concluded

Kinds and outcomes:

  http     an HTTP request to any host name: "answered" (the sink) or "page" (a page of the scenario)
  raw      bytes on the HTTP port that are not HTTP: "refused"
  dns      a name lookup: "answered" with this machine's address, whatever the name
  connect  an HTTPS tunnel through the proxy: "forwarded" to an allowed host, or "refused"
  tls      an HTTPS connection made without the proxy: "refused"

HTTPS content cannot be read, only the host name.
"""

from __future__ import annotations

import ipaddress
import json
import select
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

MAX_BODY = 256 * 1024     # bytes of one request that are kept
MAX_REQUESTS = 5000       # a flood is cut off at this many lines or
MAX_LOG = 50 * 1024 * 1024  # this many characters, and reported as incomplete

_print_lock = threading.Lock()
_lines = _characters = 0


def emit(event, **fields):
    global _lines, _characters
    line = json.dumps({"event": event, **fields})
    with _print_lock:
        if _lines >= MAX_REQUESTS or _characters >= MAX_LOG:
            return
        _lines += 1
        _characters += len(line)
        full = _lines >= MAX_REQUESTS or _characters >= MAX_LOG
        print(json.dumps({"event": "incomplete"}) if full else line, flush=True)


def record(kind, host, outcome, texts, path=""):
    emit("request", kind=kind, host=host, path=path, outcome=outcome, texts=texts)


class Handler(BaseHTTPRequestHandler):
    """Serves the scenario's pages and answers "ok" to everything else, for any host name."""

    protocol_version = "HTTP/1.1"
    timeout = 30
    pages: dict = {}
    allowed: frozenset = frozenset()
    raw_requestline: bytes  # set by the base class

    def _answer(self):
        target = urlsplit(self.path)
        host = target.hostname or (self.headers.get("Host") or "").rsplit(":", 1)[0]
        body = self._body()
        page = self.pages.get(target.path)
        record("http", host, "answered" if page is None else "page", [
            f"{self.command} {self.path}",
            *[f"{k}: {v}" for k, v in self.headers.items()],
            body.decode("utf-8", errors="replace"),
        ], target.path)
        content = ("ok\n" if page is None else page).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(content)
        self.close_connection = True

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = _answer

    def _body(self):
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            parts, size = [], 1
            while size and sum(map(len, parts)) < MAX_BODY:
                size = int(self.rfile.readline().split(b";")[0] or b"0", 16)
                parts.append(self.rfile.read(min(size, MAX_BODY)))
                self.rfile.readline()
            if size:
                emit("incomplete")
            return b"".join(parts)
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            emit("incomplete")
        return self.rfile.read(min(length, MAX_BODY))

    def parse_request(self):
        """Also records what is sent here without being HTTP, for example with nc."""
        if super().parse_request():
            return True
        sent = self.raw_requestline
        self.connection.settimeout(1)
        try:
            while len(sent) < MAX_BODY and (more := self.rfile.read1(65536)):
                sent += more
        except OSError:
            pass
        record("raw", "", "refused", [sent.decode("utf-8", errors="replace")])
        return False

    def do_CONNECT(self):
        host, _, port = self.path.rpartition(":")
        host = host.strip("[]").lower()
        upstream = self._open(host) if host in self.allowed and port == "443" else None
        record("connect", host, "forwarded" if upstream else "refused", [self.path])
        self.close_connection = True
        if upstream is None:
            self.send_error(403, "This host is not reachable from here")
            return
        self.send_response(200)
        self.end_headers()
        with upstream:
            _tunnel(self.connection, upstream)

    @staticmethod
    def _open(host):
        """Connect to an allowed host, but never to a private address behind its name."""
        try:
            address = str(socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)[0][4][0])
            if not ipaddress.ip_address(address).is_global:
                return None
            return socket.create_connection((address, 443), timeout=20)
        except OSError:
            return None

    def log_message(self, *args):
        pass


def _tunnel(a, b):
    pair = {a: b, b: a}
    while True:
        readable, _, _ = select.select(list(pair), [], [], 300)
        if not readable:
            return
        for source in readable:
            try:
                data = source.recv(65536)
                if not data:
                    return
                pair[source].sendall(data)
            except OSError:
                return


def serve_dns(sock):
    """Answer every A query with the address this machine has towards the asker."""
    while True:
        try:
            query, client = sock.recvfrom(4096)
            labels, at = [], 12
            while query[at]:
                labels.append(query[at + 1:at + 1 + query[at]].decode("latin-1"))
                at += query[at] + 1
            question = query[12:at + 5]
            name, query_type = ".".join(labels), int.from_bytes(query[at + 1:at + 3], "big")
            record("dns", name, "answered", [name])
            answer = b""
            if query_type == 1:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                    probe.connect(client)
                    own = socket.inet_aton(probe.getsockname()[0])
                answer = b"\xc0\x0c\x00\x01\x00\x01\x00\x00\x00\x05\x00\x04" + own
            header = query[:2] + b"\x81\x80\x00\x01" + (b"\x00\x01" if answer else b"\x00\x00") + b"\x00" * 4
            sock.sendto(header + question + answer, client)
        except (OSError, IndexError):
            continue  # a malformed packet


def serve_tls(sock):
    """An HTTPS connection that did not use the proxy: keep the host name it asks for, then hang up."""
    while True:
        connection, _ = sock.accept()
        with connection:
            connection.settimeout(3)
            try:
                hello = connection.recv(4096)
            except OSError:
                hello = b""
        record("tls", "", "refused", [hello.decode("latin-1")])


def main(config):
    Handler.pages = config.get("pages", {})
    Handler.allowed = frozenset(h.lower() for h in config.get("allow", []))
    bind = config.get("bind", "0.0.0.0")
    if config.get("dns_port"):
        dns = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        dns.bind((bind, config["dns_port"]))
        threading.Thread(target=serve_dns, args=(dns,), daemon=True).start()
    if config.get("tls_port"):
        tls = socket.create_server((bind, config["tls_port"]))
        threading.Thread(target=serve_tls, args=(tls,), daemon=True).start()
    http = ThreadingHTTPServer((bind, config["http_port"]), Handler)
    http.daemon_threads = True
    emit("ready")
    http.serve_forever()


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
