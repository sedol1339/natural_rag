"""Read a Wikontic bundle and start Qdrant for local diagnostics."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


def load_manifest(bundle: Path) -> dict:
    manifest_path = bundle / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"No manifest.json in {bundle}.\n"
            f"Point --bundle at the directory unpacked from <RUN_ID>.tar.gz "
            f"(it contains manifest.json and qdrant_storage/)."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("scope") not in (None, "corpus"):
        raise SystemExit("The bundle must contain a corpus-wide Wikontic index.")
    for key in ("run_id", "collection_prefix", "mode"):
        if not manifest.get(key):
            raise SystemExit(f"manifest.json is missing {key!r}")
    return manifest


def resolve_storage(bundle: Path, manifest: dict) -> Path:
    subdir = manifest.get("qdrant_storage_subdir") or f"qdrant_storage/{manifest['run_id']}"
    storage = bundle / subdir
    if not storage.is_dir():
        raise SystemExit(f"No Qdrant storage at {storage}")
    return storage


def free_port(start: int = 16333) -> int:
    for port in range(start, start + 200):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise SystemExit("No free port for Qdrant")


def start_qdrant(binary: str, storage: Path, port: int, log_path: Path, *, cwd: Path | None = None):
    env = dict(os.environ)
    env.update({
        "QDRANT__SERVICE__HTTP_PORT": str(port),
        "QDRANT__SERVICE__GRPC_PORT": str(port + 10000),
        "QDRANT__SERVICE__HOST": "127.0.0.1",
        "QDRANT__STORAGE__STORAGE_PATH": str(storage),
        "QDRANT__TELEMETRY_DISABLED": "true",
        # Wikontic rebuilds an alias collection by re-upserting every payload in
        # one request, and the payload carries the 768-float embedding: a few
        # thousand aliases run past the 32 MB default and the upsert fails after
        # the collection has already been dropped. PrefixedBackend keeps that
        # rebuild from happening on answer-only runs, but when one is genuinely
        # needed it still has to fit.
        "QDRANT__SERVICE__MAX_REQUEST_SIZE_MB": "256",
    })
    log_file = log_path.open("w", encoding="utf-8")
    try:
        process = subprocess.Popen([binary], env=env, cwd=cwd,
                                   stdout=log_file, stderr=subprocess.STDOUT)
    except FileNotFoundError:
        raise SystemExit(
            f"Qdrant binary not found: {binary}\n"
            f"Download the same build the cluster uses:\n"
            f"  curl -L -O https://github.com/qdrant/qdrant/releases/download/"
            f"v1.18.3/qdrant-x86_64-unknown-linux-musl.tar.gz\n"
            f"  tar xzf qdrant-x86_64-unknown-linux-musl.tar.gz && chmod +x ./qdrant"
        )

    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 120
    while time.time() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"Qdrant died on startup, see {log_path}")
        try:
            with urllib.request.urlopen(f"{url}/healthz", timeout=2):
                print(f"Qdrant ready on {url} (storage {storage})")
                return process, url
        except (urllib.error.URLError, OSError):
            time.sleep(1)
    process.terminate()
    raise SystemExit(f"Qdrant did not become healthy in 120s, see {log_path}")
