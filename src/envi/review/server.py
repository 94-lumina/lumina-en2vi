"""The web server, reachable from this computer only."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from envi.review.store import ReviewError, Store

PAGE = Path(__file__).with_name("page.html")
MAX_BODY = 5_000_000


class Handler(BaseHTTPRequestHandler):
    store: Store

    def _send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, value: dict) -> None:
        self._send(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _from_this_page(self) -> bool:
        """Other web sites open in the same browser must not reach the data."""
        local = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in local and (origin is None or urlsplit(origin).netloc in local)

    def _answer(self, action) -> None:
        try:
            self._json(200, action())
        except ReviewError as error:
            self._json(400, {"errors": error.errors})
        except (OSError, ValueError, KeyError, TypeError) as error:
            self._json(500, {"errors": [f"{type(error).__name__}: {error}"]})

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        if not self._from_this_page():
            self._json(403, {"errors": ["not allowed"]})
        elif url.path == "/":
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/page":
            self._answer(lambda: self.store.page(int(parse_qs(url.query)["number"][0])))
        else:
            self._json(404, {"errors": ["not found"]})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        # A form on another site cannot send JSON without the browser asking first.
        kind = (self.headers.get("Content-Type") or "").split(";")[0]
        if not self._from_this_page() or kind != "application/json" or length > MAX_BODY:
            self.rfile.read(min(length, MAX_BODY))
            self._json(403, {"errors": ["not allowed"]})
            return
        body = self.rfile.read(length)

        def action() -> dict:
            request = json.loads(body)
            if self.path == "/api/preview":
                return {"changes": self.store.preview(request["text"])}
            if self.path == "/api/save":
                return {"changes": self.store.save(request["text"])}
            if self.path == "/api/reviewed":
                self.store.set_reviewed(int(request["number"]), bool(request["reviewed"]))
                return {}
            raise ReviewError("not found")

        self._answer(action)

    def log_message(self, *args) -> None:
        pass


def create(store: Store, port: int) -> ThreadingHTTPServer:
    handler = type("ReviewHandler", (Handler,), {"store": store})
    return ThreadingHTTPServer(("127.0.0.1", port), handler)
