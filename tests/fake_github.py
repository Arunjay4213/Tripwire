"""An in-process stand-in for the three GitHub endpoints `tripwire comment --post` uses:
list, create and update issue comments. It can also refuse writes, as GitHub does for a
read-only token."""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

TOKEN = "ghs_fake-token-never-printed"
REPO = "octo/agent"


class FakeGitHub:
    def __init__(self) -> None:
        self.comments: list[dict[str, Any]] = []
        self.requests: list[tuple[str, str]] = []
        self.read_only = False
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _reply(self, status: int, payload: Any) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _handle(self) -> None:
                url = urlsplit(self.path)
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                fake.requests.append((self.command, url.path))
                if self.headers["Authorization"] != f"Bearer {TOKEN}":
                    return self._reply(401, {"message": "Bad credentials"})
                if self.command != "GET" and fake.read_only:
                    return self._reply(403, {"message": "Resource not accessible by integration"})
                listing = re.fullmatch(rf"/repos/{REPO}/issues/(\d+)/comments", url.path)
                single = re.fullmatch(rf"/repos/{REPO}/issues/comments/(\d+)", url.path)
                if listing and self.command == "GET":
                    query = {k: int(v[0]) for k, v in parse_qs(url.query).items()}
                    start = (query["page"] - 1) * query["per_page"]
                    found = [c for c in fake.comments if c["issue"] == int(listing[1])]
                    return self._reply(200, found[start:start + query["per_page"]])
                if listing and self.command == "POST":
                    return self._reply(201, fake.add(json.loads(body)["body"], issue=int(listing[1])))
                if single and self.command == "PATCH":
                    comment = fake.comments[int(single[1])]
                    comment["body"] = json.loads(body)["body"]
                    return self._reply(200, comment)
                self._reply(404, {"message": "Not Found"})

            do_GET = do_POST = do_PATCH = _handle

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"

    def add(self, body: str, issue: int = 7, login: str = "github-actions[bot]") -> dict[str, Any]:
        n = len(self.comments)
        comment = {"id": n, "issue": issue, "body": body, "user": {"login": login},
                   "html_url": f"https://github.com/{REPO}/pull/{issue}#issuecomment-{n}"}
        self.comments.append(comment)
        return comment

    def start(self) -> FakeGitHub:
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
