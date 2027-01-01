import logging
import os
from pathlib import Path
import re
import subprocess as sp
import sys
from threading import Thread
import time
from uuid import uuid4

from dotenv import dotenv_values

from natural_rag.judge_presets import DEFAULT_JUDGE

from .queue import HERE, ROOT, JobInactive, check_tracked_checkout, now
from .results import checked_path, flags
from .transport import Offline, Remote, clear_previous, run_process


def published_ancestor(queue, job, sha, branch_ref, log, env):
    """Verify a rejected pinned push against an independent snapshot of origin."""
    snapshot = f"refs/runner/deploy/{uuid4().hex}"
    try:
        # Neither FETCH_HEAD nor a shared tracking ref identifies this fetch
        # when multiple GPU worker threads deploy at once.
        fetch = ["git", "fetch", "--no-tags", "--no-write-fetch-head", "--refmap=", "origin",
                 f"{branch_ref}:{snapshot}"]
        if run_process(queue, job, fetch, cwd=ROOT, timeout=120, stdout=log, env=env):
            return False
        verify = ["git", "merge-base", "--is-ancestor", sha, snapshot]
        return run_process(queue, job, verify, cwd=ROOT, timeout=120, stdout=log, env=env) == 0
    finally:
        # Cleanup must still run when run_process raises for a canceled job.
        sp.run(["git", "update-ref", "-d", snapshot], cwd=ROOT, stdout=log,
               stderr=sp.STDOUT, check=False)


def run(queue, remote, job):
    if not job["revision"]:
        branch, sha = job["source_branch"], job["source_revision"]
        if branch is None:
            branch = "oleg"
            if sp.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip() != branch:
                raise RuntimeError("The VPS checkout must be on the oleg branch")
            sha = sp.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        else:
            check_tracked_checkout()
        with queue.log(job).open("ab") as log:
            log.write(f"=== deploy ===\n{sha}\n".encode())
            log.flush()
            branch_ref = f"refs/heads/{branch}"
            env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
            cmd = ["git", "push", "origin", f"{sha}:{branch_ref}"]
            if code := run_process(queue, job, cmd, cwd=ROOT, timeout=120, stdout=log, env=env):
                if not job["source_branch"] or not published_ancestor(queue, job, sha, branch_ref, log, env):
                    raise RuntimeError(f"git push exited with code {code}")
                log.write(f"Verified that {sha} is already on origin/{branch}\n".encode())
        if job['start_at'] == 'index':
            clear_previous(queue, job)
        queue.update(job, revision=sha)
    # SQLite stores the handoff so restarting during either copy is safe.
    if job["start_at"] == "index" and job["stage"] not in ("infer", "copy"):
        copy_stage(queue, remote, job, index_only=True)
        if job["index_only"]:
            queue.complete(job)
            return
        queue.update(job, stage="infer")
    copy_stage(queue, remote, job, index_only=False)
    if job["infer_only"]:
        queue.complete(job, finishing=False)
    else:
        queue.enqueue_evaluation(job)


def copy_stage(queue, remote, job, *, index_only):
    size = remote.follow(queue, job, index_only=index_only)
    stage = "copy_index" if index_only else "copy"
    queue.update(job, stage=stage)
    with queue.log(job).open("a") as log:
        print(f"\n=== {stage} ===\nrsync -a, {size} bytes", file=log)
    remote.transfer(queue, job, size, index_only=index_only)


def evaluate(queue, job):
    judge = job.get("judge") or DEFAULT_JUDGE
    directory = checked_path(queue.generated, job["dataset"], job["config"])
    if job["cancel_requested"] and not all(flags(directory, judge=judge)):
        queue.finish_cancel(job)
        return
    if not all(flags(directory, judge=judge)[:2]):
        raise RuntimeError("The VPS is missing a completed index or answers")
    if flags(directory, judge=judge)[2]:
        queue.complete(job)  # Restart after the CLI committed its results.
        return
    if any((directory / item).is_symlink() for item in ("evals", "answers", "requests", "requests/evaluate")):
        raise RuntimeError("Unsafe path to the evaluation files")
    settings = dotenv_values(Path.home() / ".config/natural-rag/openrouter.env", interpolate=False)
    if not settings.get("OPENROUTER_KEY"):
        raise RuntimeError("Set OPENROUTER_KEY in ~/.config/natural-rag/openrouter.env on the VPS")
    env = dict(os.environ, PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}",
               OPENROUTER_KEY=settings["OPENROUTER_KEY"], PYTHONUNBUFFERED="1")
    if settings.get("OPENROUTER_PROXY"):
        env["OPENROUTER_PROXY"] = settings["OPENROUTER_PROXY"]
    with queue.log(job).open("a") as log:
        print(f"\n=== evaluate · VPS · {judge} ===", file=log, flush=True)
        cmd = ["bash", str(HERE / "evaluate.sh"), job["dataset"], job["engine"], job["config"], str(directory), judge]

        def consume(stream):
            for line in stream:
                log.write(line.replace(settings["OPENROUTER_KEY"], "[redacted]"))
                log.flush()
                if match := re.search(r"Judge (\d+/\d+)", line):
                    queue.progress[job["id"]] = match[1]

        code = run_process(queue, job, cmd, cwd=ROOT, env=env, stdout=sp.PIPE,
                           text=True, errors="replace", consume=consume)
    if code or not all(flags(directory, judge=judge)):
        raise RuntimeError("Evaluation on the VPS did not finish. Answers were saved")
    queue.complete(job)


class Workers:
    def __init__(self, queue, settings):
        self.queue = queue
        self.settings = settings
        self.hosts = {}
        self.threads = {}

    def can_force(self, job):
        host = job["host"]
        if job["status"] != "running" or not host or host == "VPS":
            return False
        state = self.hosts.get(host)
        if state is not None:
            return state["state"] == "offline"
        # After a restart a removed IP has no supervising thread.
        return host not in self.settings()[0]

    def supervise(self):
        while True:
            try:
                for host in self.settings()[0] | {"VPS"}:
                    if host not in self.threads or not self.threads[host].is_alive():
                        worker = Thread(target=self.loop, args=(host,), daemon=True)
                        self.threads[host] = worker
                        worker.start()
            except Exception:
                logging.exception("Check .env")
            time.sleep(5)

    def loop(self, host):
        queue = self.queue
        refresh = 0
        while True:
            job = None
            try:
                job = queue.current(host)
                if host == "VPS":
                    job = job or queue.claim(host)
                    if job:
                        evaluate(queue, job)
                    else:
                        time.sleep(2)
                    continue
                hosts, settings = self.settings()
                if host not in hosts and not job:
                    self.hosts.pop(host, None)
                    return
                remote = Remote(host, settings)
                if not job:
                    if time.monotonic() >= refresh:
                        ready = remote.inventory()
                        self.hosts[host] = dict(state="idle", ready=ready)
                        refresh = time.monotonic() + 30
                    job = queue.claim(host)
                    if not job:
                        time.sleep(2)
                        continue
                if self.hosts.get(host, {}).get("state") == "offline":
                    # Keep the button available during a potentially slow reconnect.
                    remote.command("true")
                if job["cancel_requested"]:
                    remote.stop(job)
                    queue.finish_cancel(job)
                    refresh = 0
                    continue
                with queue.running(job):
                    self.hosts[host] = dict(state="busy", ready=self.hosts.get(host, {}).get("ready", {}))
                logging.info("Starting run #%s %s on %s", job["id"], job["config"], host)
                run(queue, remote, job)
                refresh = 0
            except JobInactive:
                refresh = 0
            except Offline as exc:
                # The unit may still be running. Do not retry inference or release its slot.
                self.hosts[host] = dict(state="offline", error=str(exc))
                refresh = 0
                time.sleep(15)
            except Exception as exc:
                logging.exception("Run failed on %s", host)
                refresh = 0
                if job:
                    with queue.log(job).open("a") as out:
                        print(f"\nError: {exc}", file=out)
                    try:
                        queue.update(job, status="failed", error=str(exc), finished=now())
                    except JobInactive:
                        pass
                else:
                    self.hosts[host] = dict(state="offline", error=str(exc))
                    time.sleep(15)
