"""Convert captured HTTP requests into Langfuse v4 OTLP spans."""
from __future__ import annotations

import argparse
import base64
from decimal import Decimal
import gzip
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

from natural_rag_evals.utils import atomic_write, lock_output

REQUEST_DIRS = {"requests_index": "index", "requests_infer": "infer"}
OTLP_ENDPOINT = "/api/public/otel/v1/traces"
BATCH_BYTES = 2 * 1024 * 1024


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def observation(source: Path, phase_dir: Path, record: dict) -> dict:
    run = "/".join(phase_dir.parent.parts[-2:])
    phase = REQUEST_DIRS[phase_dir.name]
    trace_id = sha256(f"{run}/{phase}/{source.name}".encode()).hexdigest()[:32]
    span_id = trace_id[:16]
    started = int(Decimal(str(record["started_at"])) * 1_000_000_000)
    duration = int(Decimal(str(record["duration_ms"])) * 1_000_000)

    request = record["request"]
    response = record.get("response") or {}
    input_body = request.get("body")
    output_body = response.get("body")
    options = input_body if isinstance(input_body, dict) else {}
    result = output_body if isinstance(output_body, dict) else {}
    upstream = urlsplit(record["upstream"])
    model = result.get("model") or options.get("model")
    status = response.get("status_code")
    failed = bool(record.get("error")) or status is None or status >= 400

    kind = "span"
    input_value = input_body
    output_value = output_body
    if upstream.path.endswith("/embeddings"):
        kind = "embedding"
        input_value = options.get("input", input_body)
        vectors = result.get("data")
        if isinstance(vectors, list):
            output_value = {"embedding_count": len(vectors)}
    elif "messages" in options or upstream.path.endswith(("/chat/completions", "/completions", "/responses")):
        kind = "generation"
        input_value = options.get("messages", input_body)
        choices = result.get("choices")
        if isinstance(choices, list) and len(choices) == 1:
            choice = choices[0]
            if isinstance(choice, dict):
                output_value = choice.get("message", choice.get("text", output_body))

    endpoint = upstream.path or "/"
    name = f"{phase} · {endpoint.rsplit('/', 1)[-1]}"
    if model:
        name += f" · {model}"
    values = {
        "langfuse.trace.name": name,
        "langfuse.session.id": f"{run}/{phase}",
        "langfuse.observation.type": kind,
        "langfuse.observation.input": json_text(input_value),
        "langfuse.observation.output": json_text(output_value),
        "langfuse.observation.metadata.run": run,
        "langfuse.observation.metadata.phase": phase,
        "langfuse.observation.metadata.raw_file": f"raw/{source.name}",
        "url.path": endpoint,
    }
    if upstream.hostname:
        values["server.address"] = upstream.hostname
    if upstream.port:
        values["server.port"] = upstream.port
    if request.get("method"):
        values["http.request.method"] = request["method"]
    if status is not None:
        values["http.response.status_code"] = status
    if model:
        values["langfuse.observation.model.name"] = model
    if failed:
        values["langfuse.observation.level"] = "ERROR"
        values["langfuse.observation.status_message"] = str(record.get("error") or f"HTTP {status}")
    params = {
        key: value
        for key, value in options.items()
        if key in ("temperature", "max_tokens", "max_completion_tokens", "top_p", "seed", "stream")
        and isinstance(value, (str, bool, int, float))
    }
    if params:
        values["langfuse.observation.model.parameters"] = json_text(params)
    if "tools" in options:
        values["langfuse.observation.metadata.tools"] = json_text(options["tools"])

    usage = result.get("usage") or {}
    token_counts = {
        key: value
        for key, value in {
            "input": usage.get("prompt_tokens", usage.get("input_tokens")),
            "output": usage.get("completion_tokens", usage.get("output_tokens")),
            "total": usage.get("total_tokens"),
        }.items()
        if type(value) is int
    }
    usage_details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    cached = usage_details.get("cached_tokens")
    # Langfuse sums non-total counters. Cache reads are included in provider input.
    if type(cached) is int and 0 <= cached <= token_counts.get("input", -1):
        token_counts["input"] -= cached
        token_counts["input_cached"] = cached
    if token_counts:
        values["langfuse.observation.usage_details"] = json_text(token_counts)
    if type(usage.get("cost")) in (float, int):
        values["langfuse.observation.cost_details"] = json_text({"total": usage["cost"]})

    attributes = [
        {"key": key, "value": {"intValue": str(value)} if type(value) is int else {"stringValue": value}}
        for key, value in values.items()
    ]
    return {
        "traceId": trace_id,
        "spanId": span_id,
        "name": name,
        "kind": 3,
        "startTimeUnixNano": str(started),
        "endTimeUnixNano": str(started + duration),
        "attributes": attributes,
        "status": {"code": 2 if failed else 1},
    }


def otlp(spans):
    scope = {"name": "natural_rag_evals.langfuse"}
    return {"resourceSpans": [{"scopeSpans": [{"scope": scope, "spans": spans}]}]}


def source_files(path: Path):
    return sorted(item for item in path.iterdir() if item.is_file() and item.name.endswith(".json.gz"))


def convert(phase_dir: Path) -> int:
    raw_dir = phase_dir / "raw"
    converted_dir = phase_dir / "langfuse"
    converted_dir.mkdir(exist_ok=True)
    with lock_output(converted_dir / ".lock"):
        raw_dir.mkdir(exist_ok=True)
        for source in source_files(phase_dir):
            target = raw_dir / source.name
            try:
                target.hardlink_to(source)
            except FileExistsError:
                if not source.samefile(target):
                    raise ValueError(f"Файл уже существует: {target}")
            source.unlink()

        files = source_files(raw_dir)
        for source in files:
            try:
                with gzip.open(source, "rt", encoding="utf-8") as file:
                    record = json.load(file)
                data = otlp([observation(source, phase_dir, record)])
                atomic_write(converted_dir / source.with_suffix("").name, json_text(data) + "\n")
            except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
                raise ValueError(f"{source}: {error}") from error
    return len(files)


def upload(phase_dir: Path) -> int:
    user = os.environ["NR_LANGFUSE_PUBLIC_KEY"]
    password = os.environ["NR_LANGFUSE_SECRET_KEY"]
    auth = base64.b64encode(f"{user}:{password}".encode()).decode("ascii")
    headers = {
        "Authorization": f"Basic {auth}",
        "Content-Type": "application/json",
        "x-langfuse-ingestion-version": "4",
    }
    conn = HTTPConnection("127.0.0.1", int(os.environ.get("NR_LANGFUSE_PORT", "3000")), timeout=60)

    def send(spans):
        conn.request("POST", OTLP_ENDPOINT, json_text(otlp(spans)).encode(), headers)
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise ValueError(f"Langfuse вернул HTTP {response.status}: {data[:500]!r}")
        partial = (json.loads(data) if data else {}).get("partialSuccess") or {}
        if int(partial.get("rejectedSpans", 0)):
            raise ValueError(f"Langfuse отклонил записи: {partial}")

    count = 0
    batch = []
    size = 0
    try:
        for source in source_files(phase_dir / "raw"):
            path = phase_dir / "langfuse" / source.with_suffix("").name
            payload = path.read_bytes()
            if batch and size + len(payload) > BATCH_BYTES:
                send(batch)
                batch = []
                size = 0
            batch.append(json.loads(payload)["resourceSpans"][0]["scopeSpans"][0]["spans"][0])
            size += len(payload)
            count += 1
        if batch:
            send(batch)
    finally:
        conn.close()
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    directories = set()
    for path in args.paths:
        path = path.resolve()
        matches = [path] if path.name in REQUEST_DIRS else [path / name for name in REQUEST_DIRS]
        found = {match for match in matches if match.is_dir()}
        if not found:
            parser.error(f"Нет папок с логами в {path}")
        directories.update(found)

    action = upload if args.upload else convert
    total = 0
    try:
        for directory in sorted(directories):
            count = action(directory)
            total += count
            verb = "Отправлено" if args.upload else "Сконвертировано"
            print(f"{verb} {count} · {directory / 'langfuse'}", flush=True)
    except (OSError, ValueError, KeyError, HTTPException) as error:
        print(f"Ошибка обработки {directory}: {error}", file=sys.stderr)
        return 1
    if total == 0:
        print("Сырые файлы *.json.gz не найдены.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
