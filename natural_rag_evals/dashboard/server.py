"""Local read-only server for a prepared dashboard."""

import gzip
import mimetypes
import re
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote


PUBLIC_PATH = re.compile(
    r"assets/index-[a-zA-Z0-9_-]+\.(?:js|css)|"
    r"index\.html|summary\.json|[0-9a-f]{32}/(?:questions/\d+\.json|runs/\d+/(?:index\.txt|\d+\.(?:txt|json)))"
)


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, root: Path, **kwargs):
        self.root = root
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        self.respond(head=False)

    def do_HEAD(self) -> None:
        self.respond(head=True)

    def respond(self, *, head: bool) -> None:
        name = unquote(self.path.partition("?")[0]).lstrip("/") or "index.html"
        path = self.root / name
        if not PUBLIC_PATH.fullmatch(name) or path.resolve() != path or not path.is_file():
            self.send_error(404)
            return
        body = path.read_bytes()
        encodings = self.headers.get("Accept-Encoding", "").lower().split(",")
        compress = len(body) >= 1024 and "gzip" in (e.strip() for e in encodings)
        if compress:
            body = gzip.compress(body, compresslevel=3, mtime=0)
        self.send_response(200)
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        self.send_header("Content-Type", mime + ("; charset=utf-8" if mime.startswith("text/") else ""))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Vary", "Accept-Encoding")
        if compress:
            self.send_header("Content-Encoding", "gzip")
        cache = "no-cache" if name in ("index.html", "summary.json") else "private, max-age=31536000, immutable"
        self.send_header("Cache-Control", cache)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if not head:
            self.wfile.write(body)


def create_server(out: Path, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, root=out.resolve()))
