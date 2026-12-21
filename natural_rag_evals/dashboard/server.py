"""Serve the bundled frontend and a read-only API for one dataset."""

import gzip
import json
import logging
import mimetypes
import re
import zlib
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import ThreadingUnixStreamServer
from threading import Lock
from urllib.parse import unquote

from natural_rag_evals.dashboard import api
from natural_rag_evals.dashboard.discovery import PROJECT_ROOT, load_dataset, index_artifacts, local_file, scan
from natural_rag_evals.dashboard.logs import archives, attempt, index_waterfall, inference_page, request_list

STATIC = Path(__file__).resolve().with_name("static")


class Dashboard:
    def __init__(self, dataset: str, generated: Path, *, bl_analysis: bool = True):
        self.generated = generated.resolve()
        self.analysis = self.generated / "bl_analysis" if bl_analysis and dataset == "bl" else None
        self.name = dataset
        self.dataset = load_dataset(dataset)
        self.results = None
        self.documents = sorted(self.dataset.documents)
        self.lock = Lock()

    def analysis_session(self, index: int) -> Path | None:
        if self.analysis is None or not local_file(self.analysis / f"answers/{index}.json"):
            return None
        directory = self.analysis / "requests/infer" / str(index)
        return directory if archives(directory) else None

    def read(self, name: str) -> bytes:
        if name == "index.html" or re.fullmatch(r"assets/index-[a-zA-Z0-9_-]+\.(?:js|css)", name):
            path = STATIC / name
            if not local_file(path):
                raise FileNotFoundError
            return path.read_bytes()
        value = self.lookup(name)
        if isinstance(value, str):
            return value.encode()
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()

    def lookup(self, name: str) -> dict | str:
        results = self.results
        if name == "api/summary.json" or results is None:
            with self.lock:
                if name == "api/summary.json" or self.results is None:
                    self.results = scan(self.name, self.dataset, self.generated)
                results = self.results
                if name == "api/summary.json":
                    summary = api.summary(results)
                    if self.analysis is not None:
                        summary["bl_analysis"] = [i for i in summary["questions"] if self.analysis_session(i)]
                    return summary

        if match := re.fullmatch(r"api/bl_analysis/([0-9]{1,9})(?:/([0-9]{1,9}))?\.json", name):
            index = int(match[1])
            if index not in results.question_indices or not (directory := self.analysis_session(index)):
                raise FileNotFoundError
            return attempt(directory, int(match[2])) if match[2] else request_list(directory)

        if name == "api/corpus.json":
            return {"documents": self.documents}
        if match := re.fullmatch(r"api/corpus/([0-9]{1,9})(?:/([0-9]{1,9}))?\.json", name):
            index = int(match[1])
            if index >= len(self.documents):
                raise FileNotFoundError
            doc = results.dataset.documents[self.documents[index]]
            question = None
            if match[2]:
                number = int(match[2])
                if number not in results.question_indices:
                    raise FileNotFoundError
                question = results.dataset.questions[number]
            root = PROJECT_ROOT / "datasets" / results.name / "docs"
            if not doc.text_path or Path(doc.text_path).is_absolute() or not local_file(root / doc.text_path):
                raise FileNotFoundError
            text = (root / doc.text_path).read_text(encoding="utf-8")
            return api.document_card(doc.id, text, question)
        if name == "api/timings.json":
            return api.timing_summary(results)
        if match := re.fullmatch(r"api/questions/([0-9]{1,9})\.json", name):
            index = int(match[1])
            if index not in results.question_indices:
                raise FileNotFoundError
            return api.question_card(results.dataset.questions[index])

        match = re.fullmatch(r"api/runs/([^/]+)/(.+)", name)
        if not match or (run := results.runs.get(match[1])) is None:
            raise FileNotFoundError
        resource = match[2]
        if resource == "index.txt":
            return api.index_log(run.directory)
        if resource == "index/waterfall.json":
            return index_waterfall(run.directory)
        if resource == "index.json":
            return request_list(index_artifacts(run.directory, "requests/index"), include_previews=True)
        if page := re.fullmatch(r"index/pages/([0-9]{1,9})\.json", resource):
            return request_list(index_artifacts(run.directory, "requests/index"), include_previews=True, offset=int(page[1]))
        if page := re.fullmatch(r"inference/pages/([0-9]{1,9})\.json", resource):
            return inference_page(
                run.directory / "requests/infer", sorted(run.answers | run.scores.keys()), int(page[1]),
            )
        if log := re.fullmatch(r"index/([0-9]{1,9})\.json", resource):
            return attempt(index_artifacts(run.directory, "requests/index"), int(log[1]))
        detail = re.fullmatch(r"([0-9]{1,9})(\.json|\.txt|/(inference|evaluation)(?:/([0-9]{1,9}))?\.json)", resource)
        if not detail:
            raise FileNotFoundError
        index = int(detail[1])
        if index not in run.answers and index not in run.scores:
            raise FileNotFoundError
        if detail[2] == ".json":
            return api.answer_card(results, run, index)
        if detail[2] == ".txt":
            return api.read_log(run.directory / f"answers/{index}/infer.log")
        stage = {"inference": "infer", "evaluation": "evaluate"}[detail[3]]
        directory = run.directory / "requests" / stage / str(index)
        if detail[4]:
            record = attempt(directory, int(detail[4]))
            if stage == "evaluate":
                for key in ("duration_ms", "ttft_ms", "full_duration_ms"):
                    record.pop(key, None)
            return record
        listing = request_list(directory, include_previews=stage == "infer")
        if stage == "evaluate":
            for item in listing["requests"]:
                for key in ("duration_ms", "ttft_ms", "full_duration_ms"):
                    item.pop(key, None)
        return listing


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, dashboard: Dashboard, **kwargs):
        self.dashboard = dashboard
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        self.respond(head=False)

    def do_HEAD(self) -> None:
        self.respond(head=True)

    def address_string(self) -> str:
        return super().address_string() if isinstance(self.client_address, tuple) else "local"

    def respond(self, *, head: bool) -> None:
        name = unquote(self.path.partition("?")[0]).lstrip("/") or "index.html"
        try:
            body = self.dashboard.read(name)
        except FileNotFoundError:
            self.send_error(404)
            return
        except (OSError, EOFError, ValueError, zlib.error):
            logging.exception("Cannot read dashboard data")
            self.send_error(500, "Cannot read dashboard data")
            return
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
        cache = "no-store" if not name.startswith("assets/") else "private, max-age=31536000, immutable"
        self.send_header("Cache-Control", cache)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if not head:
            self.wfile.write(body)


def create_server(
    dataset: str, port: int, *, host: str = "127.0.0.1", generated: Path = PROJECT_ROOT / "generated",
    bl_analysis: bool = True,
) -> ThreadingHTTPServer:
    dashboard = Dashboard(dataset, generated, bl_analysis=bl_analysis)
    return ThreadingHTTPServer((host, port), partial(Handler, dashboard=dashboard))


class DashboardUnixServer(ThreadingUnixStreamServer):
    daemon_threads = True


def create_unix_server(
    dataset: str, socket_path: Path, *, generated: Path = PROJECT_ROOT / "generated",
    bl_analysis: bool = True,
) -> DashboardUnixServer:
    dashboard = Dashboard(dataset, generated, bl_analysis=bl_analysis)
    return DashboardUnixServer(str(socket_path), partial(Handler, dashboard=dashboard))
