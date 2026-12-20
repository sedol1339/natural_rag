import logging
import os
import subprocess as sp
from threading import Thread
import time

from .queue import ROOT, now
from .transport import Offline, Remote, clear_previous


def run(queue, remote, job):
    if not job["revision"]:
        branch = sp.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
        if branch != "oleg":
            raise RuntimeError("На VPS нужна ветка oleg")
        sha = sp.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        with queue.log(job).open("ab") as log:
            log.write(f"=== deploy ===\n{sha}\n".encode())
            log.flush()
            sp.run(["git", "push", "origin", f"{sha}:refs/heads/oleg"], cwd=ROOT, check=True,
                   env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, timeout=120,
                   stdout=log, stderr=sp.STDOUT)
        clear_previous(queue, job)
        queue.update(job, revision=sha)
    size = remote.follow(queue, job)
    queue.update(job, stage="copy")
    with queue.log(job).open("ab") as log:
        log.write(f"\n=== copy ===\nrsync -a, {size} байт\n".encode())
    remote.transfer(queue, job, size)
    queue.update(job, status="done", finished=now())


class Workers:
    def __init__(self, queue, settings):
        self.queue = queue
        self.settings = settings
        self.hosts = {}
        self.threads = {}

    def supervise(self):
        while True:
            try:
                for host in self.settings()[0]:
                    if host not in self.threads or not self.threads[host].is_alive():
                        worker = Thread(target=self.loop, args=(host,), daemon=True)
                        self.threads[host] = worker
                        worker.start()
            except Exception:
                logging.exception("Проверьте .env")
            time.sleep(5)

    def loop(self, host):
        queue = self.queue
        refresh = 0
        while True:
            job = None
            try:
                hosts, settings = self.settings()
                job = queue.current(host)
                if host not in hosts and not job:
                    self.hosts.pop(host, None)
                    return
                remote = Remote(host, settings)
                if not job:
                    if time.monotonic() >= refresh:
                        ready = remote.inventory()
                        self.hosts[host] = dict(state="idle", ready=ready)
                        refresh = time.monotonic() + 30
                    job = queue.claim(host, ready)
                    if not job:
                        time.sleep(2)
                        continue
                self.hosts[host] = dict(state="busy", ready=self.hosts.get(host, {}).get("ready", {}))
                logging.info("Запуск #%s %s на %s", job["id"], job["config"], host)
                run(queue, remote, job)
                refresh = 0
            except Offline as exc:
                # The unit may still be running. Do not retry inference or release its slot.
                self.hosts[host] = dict(state="offline", error=str(exc))
                refresh = 0
                time.sleep(15)
            except Exception as exc:
                logging.exception("Ошибка на %s", host)
                refresh = 0
                if job:
                    with queue.log(job).open("a") as out:
                        print(f"\nОшибка: {exc}", file=out)
                    queue.update(job, status="failed", error=str(exc), finished=now())
                else:
                    self.hosts[host] = dict(state="offline", error=str(exc))
                    time.sleep(15)
