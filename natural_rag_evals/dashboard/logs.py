"""Read one recorder attempt. Never return the raw transport record."""

import gzip
import json
import math
import zlib
from datetime import datetime
from pathlib import Path

from natural_rag_evals.dashboard.discovery import local_file
from natural_rag_evals.dashboard.timings import elapsed_ms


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


def first_token_offset(record: dict) -> float | None:
    if record.get("cache_hit"):
        return None
    response = record.get("response") or {}
    body = response.get("body")
    metrics = body.get("metrics") if isinstance(body, dict) else None
    first_token = metrics.get("first_token_at") if isinstance(metrics, dict) else None
    return elapsed_ms(record.get("started_at"), first_token)


def request_latency(record: dict) -> dict:
    timing = record.get("timing_ms") or {}

    def offset(key: str) -> float | None:
        value = timing.get(key)
        return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None

    sent, complete = offset("upstream_sent"), offset("response_complete")
    first = first_token_offset(record)
    full = ttft = None
    if sent is not None:
        if complete is not None and complete >= sent:
            full = complete - sent
        if first is not None and first >= sent and (complete is None or first <= complete):
            ttft = first - sent
    return {"ttft_ms": ttft, "full_duration_ms": full}


def request_info(record: dict) -> dict:
    response = record.get("response") or {}
    return {
        "sequence": record.get("sequence"), "request_id": record.get("request_id"),
        "model": record.get("model"), "status": response.get("status"),
        "duration_ms": (record.get("timing_ms") or {}).get("finished"),
        **request_latency(record),
        "failed": bool(record.get("error")),
    }


def token_usage(record: dict) -> dict[str, int | None]:
    response = record.get("response")
    body = response.get("body") if isinstance(response, dict) else None
    usage = body.get("usage") if isinstance(body, dict) else None
    usage = usage if isinstance(usage, dict) else {}

    def tokens(primary: str, alternative: str) -> int | None:
        value = usage.get(primary, usage.get(alternative))
        return value if type(value) is int and value >= 0 else None

    return {
        "input_tokens": tokens("prompt_tokens", "input_tokens"),
        "output_tokens": tokens("completion_tokens", "output_tokens"),
    }


def index_preview(record: dict) -> dict:
    request = (record.get("request") or {}).get("body")
    body = (record.get("response") or {}).get("body")
    messages = request.get("messages") if isinstance(request, dict) else None
    messages = list(messages[:4]) if isinstance(messages, list) else []
    if len(messages) < 4 and isinstance(body, dict):
        choices = body.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            reply = choices[0].get("message")
            if isinstance(reply, dict):
                messages.append({**reply, "role": reply.get("role") or "assistant"})

    previews = []
    for message in messages:
        if not isinstance(message, dict):
            previews.append({"role": "unknown", "text": ""})
            continue
        role = message.get("role")
        content = message.get("content")
        if not content and message.get("tool_calls"):
            content = message_fields(message).get("tool_calls")
        if isinstance(content, str):
            text = content
        else:
            text = json.dumps(content, ensure_ascii=False) if content is not None else ""
        previews.append({"role": role if isinstance(role, str) else "unknown", "text": text[:320]})
    return {
        **token_usage(record),
        "previews": previews,
    }


INDEX_PAGE_SIZE = 1000


def request_list(
    directory: Path, *, include_previews: bool = False, offset: int | None = None,
) -> dict:
    """Keep the original attempt numbers even if individual archives are broken."""
    files = archives(directory)
    if offset is not None:
        files = files[offset:offset + INDEX_PAGE_SIZE]
    return {"requests": [read_request_info(path, include_previews) for path in files]}


def read_request_info(path: Path, include_previews: bool) -> dict:
    try:
        record = read_record(path)
        info = request_info(record)
        info["archive_name"] = path.name
        if include_previews:
            info.update(index_preview(record))
        return info
    except (OSError, EOFError, ValueError, AttributeError, TypeError, zlib.error):
        return {"unreadable": True, "archive_name": path.name}


def inference_page(directory: Path, questions: list[int], offset: int) -> dict:
    requests = []
    for question in questions:
        files = archives(directory / str(question))
        if offset >= len(files):
            offset -= len(files)
            continue
        for number, path in enumerate(files[offset:offset + INDEX_PAGE_SIZE - len(requests)], offset + 1):
            requests.append({"question": question, "number": number, **read_request_info(path, True)})
        if len(requests) == INDEX_PAGE_SIZE:
            break
        offset = 0
    return {"requests": requests}


def index_waterfall(directory: Path) -> dict:
    """Return only timing fields, with a common origin at the first timed request."""
    requests = []
    skipped = 0
    for number, path in enumerate(archives(directory), 1):
        try:
            record = read_record(path)
            stamp = record.get("started_at")
            start = datetime.fromisoformat(stamp)
            duration = (record.get("timing_ms") or {}).get("finished")
            if (start.tzinfo is None or type(duration) not in (int, float)
                    or not math.isfinite(duration) or duration < 0):
                raise ValueError("Invalid request timing")
            ttft = first_token_offset(record)
            if ttft is not None and ttft > duration:
                ttft = None
            requests.append({"number": number, "start_ms": start.timestamp() * 1000,
                             "duration_ms": duration, "ttft_ms": ttft})
        except (OSError, EOFError, ValueError, AttributeError, TypeError, OverflowError, zlib.error):
            skipped += 1
    requests.sort(key=lambda row: (row["start_ms"], row["number"]))
    if requests:
        origin = requests[0]["start_ms"]
        for row in requests:
            row["start_ms"] -= origin
    return {"requests": requests, "skipped": skipped}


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
