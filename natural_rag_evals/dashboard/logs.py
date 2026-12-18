"""Read one recorder attempt. Never return the raw transport record."""

import gzip
import json
import zlib
from pathlib import Path

from natural_rag_evals.dashboard.discovery import local_file


def archives(directory: Path) -> list[Path]:
    raw = directory / "raw"
    if raw.resolve() != raw:
        return []

    def order(path: Path) -> tuple[int, str]:
        sequence, _, request_id = path.name.partition("-")
        return (int(sequence) if sequence.isdecimal() else 0, request_id)

    return sorted((p for p in raw.glob("*.json.gz") if not p.is_symlink() and p.is_file()), key=order)


def message_fields(message: dict) -> dict:
    public = {key: message[key] for key in ("role", "content", "name", "tool_call_id") if key in message}
    if calls := message.get("tool_calls"):
        public["tool_calls"] = [
            {"id": call.get("id"), "name": call.get("function", {}).get("name"),
             "arguments": call.get("function", {}).get("arguments")}
            for call in calls
        ]
    return public


def attempt(directory: Path, number: int) -> dict:
    files = archives(directory)
    if not 1 <= number <= len(files) or not local_file(files[number - 1]):
        raise FileNotFoundError
    record = read_record(files[number - 1])
    try:
        return public_attempt(record)
    except (AttributeError, TypeError, KeyError) as exc:
        raise ValueError("Invalid proxy record") from exc


def read_record(path: Path) -> dict:
    if not local_file(path):
        raise FileNotFoundError
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        record = json.load(stream)
    if not isinstance(record, dict):
        raise ValueError("Invalid proxy record")
    return record


def request_info(record: dict) -> dict:
    response = record.get("response") or {}
    return {
        "sequence": record.get("sequence"), "request_id": record.get("request_id"),
        "model": record.get("model"), "status": response.get("status"),
        "duration_ms": (record.get("timing_ms") or {}).get("finished"),
        "failed": bool(record.get("error")),
    }


def request_list(directory: Path) -> dict:
    """Keep the original attempt numbers even if individual archives are broken."""
    requests = []
    for path in archives(directory):
        try:
            requests.append(request_info(read_record(path)))
        except (OSError, EOFError, ValueError, AttributeError, zlib.error):
            requests.append({"unreadable": True})
    return {"requests": requests}


def public_attempt(record: dict) -> dict:
    request = (record.get("request") or {}).get("body")
    response = record.get("response") or {}
    body = response.get("body")
    messages = request.get("messages") if isinstance(request, dict) else None
    choices = body.get("choices") if isinstance(body, dict) else None
    reply = choices[0].get("message") if choices else None
    return {
        **request_info(record),
        "messages": [message_fields(m) for m in messages or []],
        "reply": message_fields(reply) if reply else None,
        "choices": len(choices or []),
    }
