"""Local vLLM process groups owned by the proxy."""

from contextlib import suppress
from dataclasses import dataclass
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
from threading import Event
from time import monotonic, sleep

import httpx


@dataclass(frozen=True)
class Spec:
    model: str
    path: str
    port: int
    gpus: str
    args: tuple[str, ...]

    @classmethod
    def parse(cls, data, proxy_port):
        path = Path(data["path"])
        if not path.is_absolute() or not path.is_dir():
            raise ValueError(f"Нет каталога модели {path}")
        port = int(data.get("port", 0))
        if not 0 <= port <= 65535 or port in (8080, proxy_port):
            raise ValueError("Недопустимый порт vLLM")
        args = data.get("args", [])
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise ValueError("Ожидается список аргументов vLLM")
        reserved = {"--host", "--port", "--api-key", "--served-model-name", "--uds"}
        if any(arg.split("=")[0].replace("_", "-") in reserved for arg in args):
            raise ValueError("Сетевые параметры и имя модели задаёт прокси")
        return cls(data["model"], str(path), port, data["gpus"], tuple(args))


@dataclass
class LocalModel:
    spec: Spec
    process: subprocess.Popen
    port: int
    key: str

    @classmethod
    def launch(cls, spec, client, cancelled: Event):
        timeout = int(os.getenv("VLLM_STARTUP_TIMEOUT", "2700"))
        if timeout <= 0:
            raise ValueError("VLLM_STARTUP_TIMEOUT должен быть положительным")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", spec.port))
            port = sock.getsockname()[1]
        key = secrets.token_hex()
        log = Path("generated") / f"vllm-{port}.log"
        log.parent.mkdir(exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=spec.gpus, VLLM_API_KEY=key)
        env.pop("OPENROUTER_KEY", None)
        # vLLM runs in a separate environment. Make our ASGI extension importable.
        root = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
        with log.open("ab") as output:
            process = subprocess.Popen(
                [os.getenv("VLLM_BIN", "vllm"), "serve", spec.path,
                 "--host", "127.0.0.1", "--port", str(port),
                 "--served-model-name", spec.model, "--enable-per-request-metrics",
                 "--middleware", "natural_rag_evals.serve_models.vllm_timing.FirstTokenMiddleware",
                 *spec.args],
                env=env, stdin=subprocess.DEVNULL, stdout=output,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
        instance = cls(spec, process, port, key)
        deadline = monotonic() + timeout
        try:
            while process.poll() is None and monotonic() < deadline:
                if cancelled.is_set():
                    raise RuntimeError("Запуск модели отменён")
                try:
                    response = client.get(f"http://127.0.0.1:{port}/v1/models",
                                          headers={"Authorization": f"Bearer {key}"}, timeout=2)
                    if response.is_success and any(
                        item["id"] == spec.model for item in response.json()["data"]
                    ):
                        return instance
                except (httpx.HTTPError, ValueError, KeyError, TypeError):
                    pass
                cancelled.wait(1)
            raise RuntimeError(f"Не удалось запустить {spec.model}, см. {log}")
        except BaseException:
            instance.stop()
            raise

    def stop(self):
        pid = self.process.pid
        with suppress(ProcessLookupError):
            os.killpg(pid, signal.SIGTERM)
            deadline = monotonic() + 10
            while monotonic() < deadline:
                self.process.poll()
                os.killpg(pid, 0)
                sleep(0.1)
            os.killpg(pid, signal.SIGKILL)
        self.process.wait()
