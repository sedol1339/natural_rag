"""Read one recorder attempt. Never return the raw transport record."""

import gzip
import json
import logging
import math
import zlib
from pathlib import Path

from natural_rag_evals.dashboard.discovery import index_artifact, index_runs, local_file
from natural_rag_evals.dashboard.timings import elapsed_ms, timestamp_ms
from natural_rag_evals.utils import atomic_write


def archives(directory: Path | list[Path]) -> list[Path]:
    if isinstance(directory, list):
        return [file for path in directory for file in archives(path)]
    raw = directory / "raw"
    if raw.resolve() != raw:
        return []

    def order(path: Path) -> tuple[int, str]:
        sequence, _, request_id = path.name.partition("-")
        return (int(sequence) if sequence.isdecimal() else 0, request_id)

    return sorted((p for p in raw.glob("*.json.gz") if not p.is_symlink() and p.is_file()), key=order)


def message_fields(message: dict) -> dict:
    fields = ("role", "content", "name", "tool_call_id",
              "reasoning_content", "reasoning", "thinking", "reasoning_details")
    public = {key: message[key] for key in fields if key in message}
    if calls := message.get("tool_calls"):
        public["tool_calls"] = [
            {"id": call.get("id"), "name": call.get("function", {}).get("name"),
             "arguments": call.get("function", {}).get("arguments")}
            for call in calls
        ]
    return public


def attempt(directory: Path | list[Path], number: int) -> dict:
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
    directory: Path | list[Path], *, include_previews: bool = False, offset: int | None = None,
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
            info["waterfall"] = waterfall_timing(record)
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


def archive_fingerprint(files: list[Path]) -> list[list[str | int]] | None:
    source: list[list[str | int]] = []
    try:
        for path in files:
            stat = path.stat()
            source.append([path.name, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns])
    except OSError:
        return None
    return source


def load_index_ttft(path: Path, source: list[list[str | int]]) -> dict | None:
    try:
        if not local_file(path):
            return None
        cache = json.loads(path.read_bytes())
        if not isinstance(cache, dict) or cache.get("version") != 1 or cache.get("source") != source:
            return None
        requests, skipped = cache["requests"], cache["skipped"]
        if (not isinstance(requests, list) or type(skipped) is not int
                or skipped < 0 or len(requests) + skipped != len(source)):
            return None

        def valid_time(value: object) -> bool:
            return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < math.inf

        for row in requests:
            if (not isinstance(row, dict) or row.keys() != {"number", "start_ms", "duration_ms", "ttft_ms"}
                    or type(row["number"]) is not int or not 1 <= row["number"] <= len(source)
                    or not valid_time(row["start_ms"]) or not valid_time(row["duration_ms"])
                    or (row["ttft_ms"] is not None and not valid_time(row["ttft_ms"]))):
                return None
        return {"requests": requests, "skipped": skipped}
    except (OSError, ValueError, KeyError) as exc:
        logging.warning("Cannot read %s: %s", path, exc)
        return None


def index_waterfall(run: Path) -> dict:
    requests = []
    skipped = offset = 0
    elapsed = 0.0
    for source in index_runs(run):
        part = source_waterfall(source)
        requests.extend(dict(row, number=row["number"] + offset, start_ms=row["start_ms"] + elapsed)
                        for row in part["requests"])
        skipped += part["skipped"]
        offset += len(part["requests"]) + part["skipped"]
        elapsed += max((row["start_ms"] + row["duration_ms"] for row in part["requests"]), default=0)
    return {"requests": requests, "skipped": skipped}


def source_waterfall(run: Path) -> dict:
    directory = index_artifact(run, "requests/index")
    files = archives(directory)
    if not files:
        return {"requests": [], "skipped": 0}
    path = run / "index_ttft.json"
    source = archive_fingerprint(files)
    if source is not None and (cached := load_index_ttft(path, source)) is not None:
        return cached
    result = measure_index_waterfall(files)
    # Publishing can overlap with a new archive or a rebuild of the index.
    if source is not None and archive_fingerprint(archives(directory)) == source:
        try:
            cache = {"version": 1, "source": source, **result}
            atomic_write(path, json.dumps(cache, separators=(",", ":"), allow_nan=False) + "\n")
        except (OSError, ValueError) as exc:
            logging.warning("Cannot write %s: %s", path, exc)
    return result


def waterfall_timing(record: dict) -> dict | None:
    start = timestamp_ms(record.get("started_at"))
    duration = (record.get("timing_ms") or {}).get("finished")
    if (start is None or type(duration) not in (int, float)
            or not math.isfinite(duration) or duration < 0):
        return None
    ttft = first_token_offset(record)
    if ttft is not None and ttft > duration:
        ttft = None
    return {"start_ms": start, "duration_ms": duration, "ttft_ms": ttft}


def measure_index_waterfall(files: list[Path]) -> dict:
    """Return only timing fields, with a common origin at the first timed request."""
    requests = []
    skipped = 0
    for number, path in enumerate(files, 1):
        try:
            record = read_record(path)
            timing = waterfall_timing(record)
            if timing is None:
                raise ValueError("Invalid request timing")
            requests.append({"number": number, **timing})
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
    tools = request.get("tools") if isinstance(request, dict) else None
    choices = body.get("choices") if isinstance(body, dict) else None
    reply = choices[0].get("message") if choices else None
    return {
        **request_info(record),
        "messages": [message_fields(m) for m in messages or []],
        "tools": tools if isinstance(tools, list) else [],
        "reply": message_fields(reply) if reply else None,
        "choices": len(choices or []),
    }
