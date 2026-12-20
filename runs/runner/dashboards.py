"""Manage one local results dashboard per dataset and serve it through the runner."""

import hmac
from http.client import HTTPConnection, HTTPException
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Lock
import time
from urllib.parse import quote

from flask import abort, jsonify, request

from natural_rag.benchmarks import BENCHMARKS

from .queue import ROOT, Conflict

COOKIE = "natural_rag_results"
COOKIE_PATH = "/dashboards/"
UNIT_PREFIX = "natural-rag-results-"


class DashboardError(RuntimeError):
    pass


class DashboardConnection(HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=60)
        self.path = path

    def connect(self):
        sock = socket.socket(socket.AF_UNIX)
        try:
            sock.settimeout(self.timeout)
            sock.connect(str(self.path))
        except OSError:
            sock.close()
            raise
        self.sock = sock


class Dashboards:
    def __init__(self, runtime=None):
        self.runtime = Path(runtime or os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
        self.locks = {dataset: Lock() for dataset in BENCHMARKS}

    def socket_path(self, dataset):
        return self.runtime / (UNIT_PREFIX + dataset) / "http.sock"

    def running(self, dataset):
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(0.5)
            try:
                sock.connect(str(self.socket_path(dataset)))
            except OSError:
                return False
        return True

    def start(self, dataset):
        lock = self.locks[dataset]
        if not lock.acquire(blocking=False):
            raise Conflict("Дашборд уже запускается или перезапускается")
        try:
            self._start(dataset)
        finally:
            lock.release()

    def _start(self, dataset):
        name = UNIT_PREFIX + dataset
        path = self.socket_path(dataset)
        systemctl = ["systemctl", "--user"]
        unit = name + ".service"
        try:
            state = self._run(systemctl + ["show", "-p", "LoadState", "--value", unit])
            if state == "not-found":
                self._run([
                    "systemd-run", "--user", "--quiet", "--service-type=exec", f"--unit={unit}",
                    f"--working-directory={ROOT}", f"--property=RuntimeDirectory={name}",
                    "--property=RuntimeDirectoryMode=0700",
                    sys.executable, "-u", "-m", "natural_rag_evals.dashboard",
                    "--dataset", dataset, "--unix-socket", str(path),
                ])
            else:
                self._run(systemctl + ["restart", unit])

            deadline = time.monotonic() + 10
            while not self.running(dataset):
                state = self._run(systemctl + ["show", "-p", "ActiveState", "--value", unit])
                if state in {"inactive", "failed"}:
                    raise DashboardError(f"Дашборд завершился при запуске. Журнал: journalctl --user -u {unit}")
                if time.monotonic() >= deadline:
                    raise DashboardError(f"Дашборд ещё не открылся. Журнал: journalctl --user -u {unit}")
                time.sleep(0.2)
        except (OSError, subprocess.SubprocessError) as exc:
            raise DashboardError(f"Не удалось запустить {unit}: {exc}") from exc

    @staticmethod
    def _run(command):
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        if result.returncode:
            raise DashboardError(result.stderr.strip() or f"{command[0]} завершился с кодом {result.returncode}")
        return result.stdout.strip()


def register_routes(app, key):
    dashboards = Dashboards()
    access = hmac.digest(key.encode(), b"natural-rag results dashboard access", "sha256").hex()

    @app.get("/api/dashboards")
    def dashboard_status():
        response = jsonify(dashboards={dataset: dashboards.running(dataset) for dataset in BENCHMARKS})
        response.set_cookie(COOKIE, access, path=COOKIE_PATH, httponly=True,
                            samesite="Strict", secure=request.is_secure)
        return response

    @app.post("/api/dashboards/logout")
    def dashboard_logout():
        response = jsonify(ok=True)
        response.delete_cookie(COOKIE, path=COOKIE_PATH, httponly=True,
                               samesite="Strict", secure=request.is_secure)
        return response

    @app.post("/api/dashboards/<dataset>")
    def start_dashboard(dataset):
        if dataset not in BENCHMARKS:
            abort(404)
        try:
            dashboards.start(dataset)
        except DashboardError as exc:
            return jsonify(error=str(exc)), 503
        return jsonify(ok=True)

    @app.get("/dashboards/<dataset>/", defaults={"resource": ""})
    @app.get("/dashboards/<dataset>/<path:resource>")
    def dashboard_page(dataset, resource):
        if not hmac.compare_digest(request.cookies.get(COOKIE, "").encode(), access.encode()):
            abort(401, "Откройте дашборд из интерфейса runner.")
        if dataset not in BENCHMARKS:
            abort(404)
        connection = DashboardConnection(dashboards.socket_path(dataset))
        try:
            connection.request(request.method, "/" + quote(resource), headers={
                "Accept-Encoding": request.headers.get("Accept-Encoding", ""),
            })
            upstream = connection.getresponse()
            headers = {name: value for name, value in upstream.getheaders()
                       if name.lower() in {"content-type", "content-encoding", "content-length", "vary"}}
            response = app.response_class(upstream.read(), status=upstream.status)
            response.headers.update(headers)
            return response
        except (FileNotFoundError, ConnectionRefusedError):
            abort(503, "Дашборд сейчас недоступен. Запустите его из интерфейса runner.")
        except (OSError, HTTPException):
            app.logger.exception("Ошибка запроса к дашборду %s", dataset)
            abort(502)
        finally:
            connection.close()
