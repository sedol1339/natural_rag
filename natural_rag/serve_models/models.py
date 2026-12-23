"""Local model servers owned by the proxy."""

from contextlib import suppress
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
from threading import Event, Thread
from time import monotonic, sleep

import httpx

LLAMA_IMAGE = "ghcr.io/ggml-org/llama.cpp@sha256:f332d5c5c4e4372fdd5c9fa44e8de2f8fc26a238e0ac6129c4d1080a8cfeccc4"


@dataclass(frozen=True)
class Spec:
    model: str
    path: str
    port: int
    gpus: str
    args: tuple[str, ...]
    backend: str = "local"
    rerank: bool = False
    qwen4: bool = False

    @classmethod
    def parse(cls, data, proxy_port):
        path = Path(data["path"])
        if not path.is_absolute() or not path.is_dir():
            raise ValueError(f"Нет каталога модели {path}")
        port = int(data.get("port", 0))
        if not 0 <= port <= 65535 or port in (8080, proxy_port):
            raise ValueError("Недопустимый порт модели")
        args = data.get("args", [])
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise ValueError("Ожидается список аргументов модели")
        reserved = {"--host", "--port", "--api-key", "--api-key-file", "--served-model-name", "--uds", "--alias", "-a"}
        if any(arg.split("=")[0].replace("_", "-") in reserved for arg in args):
            raise ValueError("Сетевые параметры и имя модели задаёт прокси")
        return cls(data["model"], str(path), port, data["gpus"], tuple(args), data["backend"],
                   rerank=data.get("rerank") is True, qwen4=data.get("qwen4") is True)


@dataclass
class LocalModel:
    spec: Spec
    process: subprocess.Popen
    port: int
    key: str
    container: str | None = None

    @classmethod
    def launch(cls, spec, client, cancelled: Event):
        timeout = int(os.getenv("VLLM_STARTUP_TIMEOUT", "2700"))
        if timeout <= 0:
            raise ValueError("VLLM_STARTUP_TIMEOUT должен быть положительным")
        with socket.socket() as sock:
            # A stopped server can leave connections in TIME_WAIT on its fixed port.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", spec.port))
            sock.listen()
            port = sock.getsockname()[1]
        key = secrets.token_hex()
        llama = spec.backend == "llama"
        log = Path("generated") / f"{'llama' if llama else 'vllm'}-{port}.log"
        log.parent.mkdir(exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=spec.gpus, VLLM_API_KEY=key)
        env.pop("OPENROUTER_KEY", None)
        # vLLM runs in a separate environment. Make our ASGI extension importable.
        root = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
        container = None
        if llama:
            container = f"natural-rag-llama-{port}-{secrets.token_hex(4)}"
            env["LLAMA_API_KEY"] = key
            command = [
                "docker", "run", "--rm", "--name", container, "--network", "host",
                "--gpus", f'"device={spec.gpus}"', "--env", "LLAMA_API_KEY",
                "--volume", f"{spec.path}:/models:ro", LLAMA_IMAGE,
                "--host", "127.0.0.1", "--port", str(port), "--alias", spec.model,
                *spec.args,
            ]
        else:
            if spec.qwen4:
                # The A100 host shares PyTorch with 0.34 and overlays only the nightly packages.
                packages = Path(os.getenv("QWEN4_VLLM_PACKAGES", "~/qwen4-600k/packages")).expanduser()
                if packages.is_dir():
                    env["PYTHONPATH"] = os.pathsep.join((str(packages), env["PYTHONPATH"]))
                # FirstTokenMiddleware needs the Python API server.
                env["VLLM_USE_RUST_FRONTEND"] = "0"
            command = [os.getenv("VLLM_BIN", "vllm"), "serve", spec.path,
                       "--host", "127.0.0.1", "--port", str(port),
                       "--served-model-name", spec.model, "--enable-per-request-metrics",
                       "--middleware", "natural_rag.serve_models.vllm_timing.FirstTokenMiddleware",
                       *spec.args]
        with log.open("ab") as output:
            process = subprocess.Popen(
                command,
                env=env, stdin=subprocess.DEVNULL, stdout=output,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
        instance = cls(spec, process, port, key, container)
        deadline = monotonic() + timeout
        headers = {"Authorization": f"Bearer {key}"}
        try:
            while process.poll() is None and monotonic() < deadline:
                if cancelled.is_set():
                    raise RuntimeError("Запуск модели отменён")
                try:
                    if llama and not client.get(f"http://127.0.0.1:{port}/health",
                                                timeout=2).is_success:
                        cancelled.wait(1)
                        continue
                    response = client.get(f"http://127.0.0.1:{port}/v1/models",
                                          headers=headers, timeout=2)
                    if response.is_success and any(
                        item["id"] == spec.model for item in response.json()["data"]
                    ):
                        break
                except (httpx.HTTPError, ValueError, KeyError, TypeError):
                    pass
                cancelled.wait(1)
            else:
                raise RuntimeError(f"Не удалось запустить {spec.model}, см. {log}")

            warmup_deadline = min(deadline, monotonic() + 120)
            warmed_up = Event()

            def warm_up():
                try:
                    instance.warm_up(client, headers, warmup_deadline, cancelled)
                finally:
                    warmed_up.set()

            Thread(target=warm_up, daemon=True).start()
            while not warmed_up.wait(0.2) and not cancelled.is_set() and process.poll() is None:
                pass
            if cancelled.is_set():
                raise RuntimeError("Запуск модели отменён")
            if process.poll() is not None:
                raise RuntimeError(f"Модель {spec.model} завершилась во время прогрева, см. {log}")
            return instance
        except BaseException:
            instance.stop()
            raise

    def warm_up(self, client, headers, deadline, cancelled):
        prompt = "List the numbers from one to one hundred, separated by commas."
        generation = {"max_tokens": 32, "temperature": 0, "stream": False}
        if self.spec.backend == "llama":
            generation["cache_prompt"] = False
        requests = (
            ("chat/completions", {**generation, "messages": [{"role": "user", "content": prompt}]}),
            ("embeddings", {"input": prompt}),
            ("completions", {**generation, "prompt": prompt}),
        )
        if self.spec.rerank:
            requests = (("rerank", {"query": "What is the capital of France?",
                                    "documents": ["Paris is the capital of France."], "top_n": 1}),)
        start = monotonic()
        outcomes = []
        for endpoint, body in requests:
            if cancelled.is_set():
                return
            remaining = deadline - monotonic()
            if remaining <= 0:
                outcomes.append("истёк таймаут")
                break
            try:
                response = client.post(f"http://127.0.0.1:{self.port}/v1/{endpoint}",
                                       headers=headers, json={"model": self.spec.model, **body},
                                       timeout=remaining)
            except httpx.HTTPError as exc:
                outcomes.append(f"{endpoint}: {exc}")
                break
            if response.is_success:
                logging.info("Прогрев %s через %s занял %.2f с", self.spec.model, endpoint, monotonic() - start)
                return
            outcomes.append(f"{endpoint}: HTTP {response.status_code}")
            if response.status_code not in (400, 404, 405, 422, 501):
                break
        if not cancelled.is_set():
            logging.warning("Не удалось прогреть %s (%s)", self.spec.model, ", ".join(outcomes))

    def stop(self):
        if self.container is not None:
            subprocess.run(["docker", "stop", "--time", "2", self.container],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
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
        if self.container is not None:
            subprocess.run(["docker", "rm", "-f", self.container],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
