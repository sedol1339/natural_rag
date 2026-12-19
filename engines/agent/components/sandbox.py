"""Run as PID 1 in a dedicated, networkless Docker PID namespace."""

import argparse
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import socket
import subprocess
from time import monotonic, sleep

from natural_rag_evals.rest_api_rag.corpus_agent.tools import command, tool_names


def reap_children():
    # PID 1 adopts orphans, including programs which started a new session.
    while True:
        children = Path("/proc/1/task/1/children").read_text().split()
        if not children:
            return
        for pid in children:
            try:
                os.kill(int(pid), signal.SIGKILL)
                os.waitpid(int(pid), 0)
            except (ProcessLookupError, ChildProcessError):
                pass


def execute(argv, timeout, limit):
    started = monotonic()
    data = bytearray()
    timed_out = False
    proc = subprocess.Popen(argv, cwd="/corpus", stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env={"PATH": os.environ["PATH"], "LANG": "C.UTF-8", "HOME": "/tmp"})
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ)
            while len(data) <= limit:
                remaining = started + timeout - monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    timed_out = True
                    break
                chunk = os.read(proc.stdout.fileno(), min(65536, limit + 1 - len(data)))
                if not chunk:
                    try:
                        proc.wait(timeout=max(0, started + timeout - monotonic()))
                    except subprocess.TimeoutExpired:
                        timed_out = True
                    break
                data.extend(chunk)
    finally:
        proc.kill()
        proc.wait()
        proc.stdout.close()
        reap_children()
    return dict(output=data[:limit].decode(errors="replace"), exit_code=proc.returncode,
                truncated=len(data) > limit, timed_out=timed_out, seconds=monotonic() - started)


def serve(opts):
    # The engine owns the socket directory. The sandbox mounts it read-only.
    with socket.socket(socket.AF_UNIX) as sock:
        while True:
            try:
                sock.connect("/ipc/agent.sock")
                break
            except FileNotFoundError:
                sleep(0.1)
        with sock.makefile("rb") as stream:
            for line in stream:
                try:
                    request = json.loads(line)
                    if request == {"reset": True}:
                        for path in Path("/tmp").iterdir():
                            if path.is_symlink() or not path.is_dir():
                                path.unlink()
                            else:
                                shutil.rmtree(path)
                        result = {"ok": True}
                    else:
                        argv = command(request["name"], request["args"], opts.tools)
                        result = execute(argv, opts.timeout, opts.limit)
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    result = {"error": str(exc)}
                sock.sendall(json.dumps(result, ensure_ascii=False).encode() + b"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools", type=tool_names, required=True)
    parser.add_argument("--timeout", type=int, default=10)
    parser.add_argument("--limit", type=int, default=16384)
    options = parser.parse_args()
    if os.getpid() != 1 or not os.path.ismount("/tmp") or not os.path.ismount("/corpus"):
        parser.error("requires dedicated container, /tmp tmpfs and /corpus mount")
    if options.limit <= 0 or options.timeout <= 0:
        parser.error("expected positive limits")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    serve(options)
