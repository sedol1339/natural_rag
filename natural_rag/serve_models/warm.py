"""State and runtime identity for the opt-in Qwen4 Dense warm pool."""

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
from shutil import which
import subprocess
import sys
from time import monotonic

from .models import Spec


IDLE_SECONDS = 600


def checkout_revision():
    root = Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False, timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def runtime_fingerprint(specs):
    """Fingerprint installed snapshot metadata, without reading model weights."""
    vllm = which(os.getenv("VLLM_BIN", "vllm"))
    if not vllm:
        raise ValueError("Warm pool cannot identify the vLLM launcher")
    vllm = Path(vllm).resolve()
    service_env = Path.home() / ".config/natural-rag/models.env"
    overlay = Path(os.getenv("QWEN4_VLLM_PACKAGES", "~/qwen4-600k/packages")).expanduser()
    paths = [Path(sys.executable), vllm, service_env, overlay, *(Path(spec.path) for spec in specs.values())]
    paths.extend(sorted(vllm.parent.parent.glob("lib/python*/site-packages/*.dist-info")))
    fingerprint = sha256()

    def add(path):
        resolved = path.resolve()
        stat = resolved.stat()
        fingerprint.update(repr((str(path), str(resolved), stat.st_dev, stat.st_ino,
                                 stat.st_size, stat.st_mtime_ns)).encode())
        fingerprint.update(b"\0")

    for path in paths:
        if not path.exists():
            fingerprint.update(f"missing:{path}\0".encode())
            continue
        if not path.is_dir():
            add(path)
            continue
        visited = set()
        for directory, subdirs, names in os.walk(path, followlinks=True, onerror=_raise_error):
            folder = Path(directory)
            resolved = folder.resolve()
            fingerprint.update(repr((directory, str(resolved))).encode() + b"\0")
            if resolved in visited:
                subdirs.clear()
                continue
            visited.add(resolved)
            subdirs[:] = sorted(d for d in subdirs if d != "__pycache__")
            for name in sorted(name for name in names if not name.endswith(".pyc")):
                add(folder / name)
    return fingerprint.hexdigest()


def _raise_error(error):
    raise error


@dataclass
class WarmRun:
    root: str
    revision: str
    job: str
    specs: dict[str, Spec]
    fingerprint: str
    salt: str
    expires_at: float | None = None

    @classmethod
    def from_request(cls, data, port, revision):
        if not revision or data["revision"] != revision or checkout_revision() != revision:
            raise ValueError("Warm pool requires the daemon's exact checkout revision")
        root = data["root"]
        if not isinstance(root, str) or not Path(root).is_absolute():
            raise ValueError("Warm pool requires an absolute recording root")
        job = data["job"]
        if not isinstance(job, str) or not job:
            raise ValueError("Warm pool requires a runner job token")
        specs = {spec.model: spec for spec in (Spec.parse(item, port) for item in data["models"])}
        if (len(data["models"]) != 2 or set(specs) != {"Qwen4-35B-A3B", "gte-multilingual-base"}
                or any(s.backend != "local" or s.rerank for s in specs.values())
                or not specs["Qwen4-35B-A3B"].qwen4 or specs["gte-multilingual-base"].qwen4):
            raise ValueError("Warm pool requires exactly Qwen4 and GTE local models")
        return cls(root, revision, job, specs, runtime_fingerprint(specs), secrets.token_hex(32))

    def can_reuse(self, incoming):
        return (self.expires_at is not None and monotonic() < self.expires_at
                and self.job != incoming.job and self.root != incoming.root and self.revision == incoming.revision
                and self.specs == incoming.specs and self.fingerprint == incoming.fingerprint)


def isolate_qwen4_chat(raw, body, backend, path, model, session):
    if (session and session.expires_at is None and backend == "local"
            and path == "/v1/chat/completions" and model == "Qwen4-35B-A3B"):
        return json.dumps({**body, "cache_salt": session.salt}, ensure_ascii=False).encode()
    return raw
