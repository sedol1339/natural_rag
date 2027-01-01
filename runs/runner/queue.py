"""Persistent queue that assigns each job to a single thread and server."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import shutil
import sqlite3
import subprocess
import uuid

from natural_rag.index_sources import manifest_path
from natural_rag.judge_presets import JUDGE_PRESETS
from natural_rag.model_presets import RUN_PRESETS
from .indexes import read_catalog, resolve_config
from .results import (Conflict, active_inputs, bases, checked_path, delete_results,
                      flags, has_outputs, index_dependents, input_ready, next_stage, result_complete)

from natural_rag.datasets.benchmarks import BENCHMARKS, get_benchmark

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGES = ("deploy", "build", "clean", "index", "copy_index", "infer", "copy", "evaluate")


def catalog():
    return read_catalog(ROOT)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fingerprint(path):
    return hashlib.sha256(manifest_path(path).read_bytes()).hexdigest()


def check_tracked_checkout():
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=ROOT, check=False).returncode:
        raise Conflict("Commit tracked changes before deploying a branch-specific job")


def source_revision(branch):
    """Pin the committed version of the checkout used to resolve the config."""
    ref = f"refs/heads/{branch}"
    current = subprocess.run(["git", "symbolic-ref", "--quiet", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=False)
    if current.returncode or current.stdout.strip() != ref:
        raise ValueError("The requested branch must be checked out on the VPS")
    check_tracked_checkout()
    return subprocess.check_output(["git", "rev-parse", "--verify", ref], cwd=ROOT, text=True).strip()


class JobInactive(Exception):
    """A worker no longer owns this run."""


class Queue:
    def __init__(self, state=HERE / "state", generated=ROOT / "generated"):
        self.progress = {}
        self.state, self.generated = state, generated
        state.mkdir(mode=0o700, exist_ok=True)
        with self.db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS resets (
                    dataset TEXT, config TEXT, scope TEXT, PRIMARY KEY(dataset,config));
                CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY, token TEXT UNIQUE, dataset TEXT, config TEXT,
                    engine TEXT, base TEXT, manifest TEXT, confirmed INTEGER,
                    status TEXT DEFAULT 'queued', stage TEXT, host TEXT, revision TEXT,
                    created TEXT, started TEXT, finished TEXT, error TEXT);
                CREATE UNIQUE INDEX IF NOT EXISTS active_config ON jobs(dataset, config)
                    WHERE status IN ('queued','running');
                CREATE UNIQUE INDEX IF NOT EXISTS busy ON jobs(host) WHERE status='running';
            """)
            columns = {r["name"] for r in db.execute("PRAGMA table_info(jobs)")}
            if "judge" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN judge TEXT")
            if "infer_only" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN infer_only INTEGER NOT NULL DEFAULT 0")
            if "build_base" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN build_base TEXT")
            if "index_only" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN index_only INTEGER DEFAULT 0")
            if "cancel_requested" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN cancel_requested INTEGER DEFAULT 0")
            if "start_at" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN start_at TEXT DEFAULT 'index'")
            if "gpu_host" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN gpu_host TEXT")
            if "dependents" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN dependents TEXT DEFAULT '[]'")
            if "copy_invalidated" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN copy_invalidated INTEGER DEFAULT 0")
            if "source_branch" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN source_branch TEXT")
            if "source_revision" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN source_revision TEXT")

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.state / "jobs.sqlite3", timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def history(self):
        with self.db() as db:
            return [dict(row, progress=self.progress.get(row["id"])) for row in db.execute("""
                SELECT * FROM jobs WHERE status IN ('queued','running')
                    OR id IN (SELECT id FROM jobs ORDER BY id DESC LIMIT 100)
                ORDER BY id DESC""")]

    def _select(self, dataset, config):
        configs = catalog()
        preset, _, name = config.partition("/")
        try:
            get_benchmark(dataset)
        except KeyError:
            raise ValueError("Unknown dataset, model preset or config") from None
        if preset not in RUN_PRESETS or name not in configs:
            raise ValueError("Unknown dataset, model preset or config")
        directory = checked_path(self.generated, dataset, config)
        info = resolve_config(self.generated / dataset, configs, preset, name)
        return directory, configs, info

    def _check(self, db, directory, configs, info, *, replacing=False, dependents=None, exclude=None, build_base=None):
        dataset, config = directory.parents[1].name, f"{directory.parent.name}/{directory.name}"
        inputs = bases(info["base"] or build_base)
        linked = index_dependents(self.generated, dataset, configs).get(config, []) if replacing else []
        targets = {config, *linked}
        for job in db.execute("""SELECT id,config,base,build_base,stage,dependents FROM jobs
                                WHERE dataset=? AND status IN ('queued','running')""", (dataset,)):
            if job["id"] == exclude:
                continue
            reserved = {job["config"], *json.loads(job["dependents"])}
            if targets & reserved or targets.intersection(bases(active_inputs(job))) or reserved.intersection(inputs):
                raise Conflict("The config or a related index is already in use")
        affected = [name for name in linked if has_outputs(directory.parents[1] / name)]
        if replacing:
            approved = [] if dependents is None else dependents
            # A restart during cleanup can leave a subset of the approved results.
            if affected != approved and (exclude is None or not set(affected).issubset(approved)):
                raise Conflict("The list of dependent results has changed. Refresh the page and confirm again")
        return affected

    def _delete(self, db, dataset, config, scope):
        delete_results(checked_path(self.generated, dataset, config), scope)
        db.execute("INSERT OR REPLACE INTO resets VALUES (?,?,?)", (dataset, config, scope))
        if scope != "evaluate":
            db.execute("""UPDATE jobs SET copy_invalidated=1 WHERE dataset=? AND config=?
                          AND status='failed' AND stage IN ('copy_index','copy')""", (dataset, config))

    def _clear_dependents(self, db, directory, affected):
        dataset = directory.parents[1].name
        for name in affected:
            self._delete(db, dataset, name, "infer")
        # A failed transfer can leave all answers on the A100 and only a link on the VPS.
        db.execute("""UPDATE jobs SET copy_invalidated=1 WHERE dataset=? AND instr(','||base||',', ','||?||',')>0
                      AND status='failed' AND stage IN ('copy_index','copy')""", (dataset, f"{directory.parent.name}/{directory.name}"))

    def clear_dependents(self, job):
        with self.running(job) as db:
            directory, configs, info = self._select(job["dataset"], job["config"])
            info["base"] = job["base"]
            affected = self._check(db, directory, configs, info, replacing=True,
                                   dependents=json.loads(job["dependents"]), exclude=job["id"],
                                   build_base=job["build_base"])
            self._clear_dependents(db, directory, affected)

    def resets(self, dataset):
        with self.db() as db:
            return dict(db.execute("SELECT config,scope FROM resets WHERE dataset=?", (dataset,)))

    def delete(self, dataset, config, scope, *, dependents=None):
        if scope not in ("evaluate", "infer", "all"):
            raise ValueError("Invalid deletion scope")
        with self.db() as db:
            directory, configs, info = self._select(dataset, config)
            affected = self._check(db, directory, configs, info, replacing=scope == "all", dependents=dependents)
            if not directory.is_dir():
                raise Conflict("No results to delete on the VPS")
            if scope == "all":
                self._clear_dependents(db, directory, affected)
            self._delete(db, dataset, config, scope)

    def submit(self, dataset, config, confirmed=False, *, resume=False, remote_ready=False,
               dependents=None, host=None, branch=None, judge=None, infer_only=False):
        if type(infer_only) is not bool:
            raise ValueError("infer_only must be a boolean")
        if infer_only and judge is not None:
            raise ValueError("infer_only cannot be combined with a judge")
        if judge is not None and (not isinstance(judge, str) or judge not in JUDGE_PRESETS):
            raise ValueError("Unknown judge preset")
        if branch is not None and host is None:
            raise ValueError("Select an A100 when requesting a branch")
        revision = source_revision(branch) if branch is not None else None
        with self.db() as db:
            directory, configs, info = self._select(dataset, config)
            if not infer_only and (dataset not in BENCHMARKS or info["infer_only"]):
                raise ValueError("This dataset or config requires infer_only=true")
            reset = db.execute("SELECT scope FROM resets WHERE dataset=? AND config=?",
                               (dataset, config)).fetchone()
            ready = flags(directory, own=bool(info["build_base"]))
            if resume and judge:
                ready = flags(directory, own=bool(info["build_base"]), judge=judge)
            start = next_stage(ready, info["index_only"], infer_only=infer_only) if resume else "index"
            build_base = info["build_base"] if start == "index" else None
            affected = self._check(db, directory, configs, info, replacing=start == "index", dependents=dependents,
                                   build_base=build_base)
            if affected and not confirmed:
                raise Conflict("Confirm deletion of the dependent results")
            if resume:
                if not start or (start == "index" and not reset):
                    raise Conflict("The state has changed. Refresh the config list")
                confirmed = confirmed or bool(reset)
            if start != "evaluate" and not confirmed and (
                remote_ready or result_complete(ready, index_only=info["index_only"], infer_only=infer_only)
            ):
                raise Conflict("Confirm replacement of the previous result")
            base = info["base"]
            hashes = []
            if start != "evaluate":
                for owner in bases(base or build_base):
                    path = checked_path(self.generated, dataset, owner)
                    if not input_ready(path):
                        raise Conflict(f"A completed index for {owner} is required on the VPS")
                    hashes.append(fingerprint(path))
            manifest = ",".join(hashes) or None
            return db.execute("""INSERT INTO jobs
                (token,dataset,config,engine,base,build_base,manifest,confirmed,created,start_at,
                 stage,host,dependents,index_only,source_branch,source_revision,judge,infer_only)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (uuid.uuid4().hex, dataset, config, info["engine"], base, build_base, manifest, confirmed, now(), start,
                 "evaluate" if start == "evaluate" else None, "VPS" if start == "evaluate" else host,
                 json.dumps(affected), info["index_only"], branch, revision, judge, infer_only)).lastrowid

    @contextmanager
    def running(self, job, *, finishing=False):
        """Serialize worker commits and reconnection with forced failure."""
        with self.db() as db:
            row = db.execute("""SELECT cancel_requested FROM jobs WHERE id=? AND token=? AND host=?
                                AND status='running'""", (job["id"], job["token"], job["host"])).fetchone()
            if not row or (row["cancel_requested"] and not finishing):
                raise JobInactive
            yield db

    def check_running(self, job):
        with self.running(job):
            pass

    def enqueue_evaluation(self, job):
        # Release the GPU and reserve the result for evaluation in the same transaction.
        with self.running(job) as db:
            db.execute("""UPDATE jobs SET status='queued', stage='evaluate', gpu_host=host,
                          host='VPS' WHERE id=?""", (job["id"],))
            db.execute("DELETE FROM resets WHERE dataset=? AND config=?", (job["dataset"], job["config"]))

    def complete(self, job, *, finishing=True):
        with self.running(job, finishing=finishing) as db:
            db.execute("UPDATE jobs SET status='done',finished=? WHERE id=?", (now(), job["id"]))
            db.execute("DELETE FROM resets WHERE dataset=? AND config=?", (job["dataset"], job["config"]))

    def current(self, host):
        with self.db() as db:
            row = db.execute("SELECT * FROM jobs WHERE status='running' AND host=?", (host,)).fetchone()
            return dict(row) if row else None

    def claim(self, host):
        with self.db() as db:
            if db.execute("SELECT 1 FROM jobs WHERE host=? AND status='running'", (host,)).fetchone():
                return None
            for job in db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY id"):
                if "/" not in job["config"]:
                    raise Conflict("Cancel legacy jobs before starting preset-based runs")
                if (host == "VPS") != (job["stage"] == "evaluate"):
                    continue
                if job["host"] is not None and job["host"] != host:
                    continue
                db.execute("""UPDATE jobs SET host=?, status='running', started=coalesce(started,?),
                              stage=coalesce(stage,'deploy') WHERE id=?""", (host, now(), job["id"]))
                return dict(db.execute("SELECT * FROM jobs WHERE id=?", (job["id"],)).fetchone())

    def update(self, job, **fields):
        with self.running(job) as db:
            columns = ", ".join(f"{key}=?" for key in fields)
            db.execute(f"UPDATE jobs SET {columns} WHERE id=?", (*fields.values(), job["id"]))
        job.update(fields)

    def cancel(self, number):
        with self.db() as db:
            if db.execute("UPDATE jobs SET status='cancelled',finished=? WHERE id=? AND status='queued'",
                          (now(), number)).rowcount:
                return
            if not db.execute("UPDATE jobs SET cancel_requested=1 WHERE id=? AND status='running'",
                              (number,)).rowcount:
                raise Conflict("The job has already finished")

    def finish_cancel(self, job):
        with self.running(job, finishing=True) as db:
            stage = job["stage"]
            # Publication may have won the race just before the worker handoff.
            if stage in ("copy_index", "copy"):
                dest = checked_path(self.generated, job["dataset"], job["config"])
                marker = dest / ".runner-id"
                if marker.is_file() and marker.read_text().strip() == job["token"]:
                    ready = flags(dest)
                    if stage == "copy_index" and ready[0]:
                        stage = "infer"
                    elif stage == "copy" and ready[1] and not job["infer_only"]:
                        stage = "evaluate"
            if not db.execute("""UPDATE jobs SET status='cancelled',stage=?,finished=? WHERE id=?
                                 AND cancel_requested=1""", (stage, now(), job["id"])).rowcount:
                raise JobInactive
        self.progress.pop(job["id"], None)
        if job["stage"] in ("copy_index", "copy"):
            suffix = "-index" if job["stage"] == "copy_index" else ""
            incoming = self.generated / ".runner-incoming" / (job["token"] + suffix)
            try:
                shutil.rmtree(incoming)
            except FileNotFoundError:
                pass  # The transfer either did not start or was already published.
            except OSError:
                logging.exception("Failed to remove the partial copy at %s", incoming)
        with self.log(job).open("a") as out:
            print("\nRun cancelled by the user", file=out)

    def force_fail(self, number, can_force):
        with self.db() as db:
            job = db.execute("""SELECT * FROM jobs WHERE id=? AND status='running'
                                AND host!='VPS'""", (number,)).fetchone()
            if not job or not can_force(job):
                raise Conflict("Only an active job on an unreachable A100 can be marked as failed")
            db.execute("""UPDATE jobs SET status='failed',finished=?,error=?,copy_invalidated=1
                          WHERE id=?""", (now(), "Marked as failed by the user after losing contact with the A100",
                                         number))
        self.progress.pop(number, None)

    def retry_copy(self, number):
        with self.db() as db:
            job = db.execute("SELECT * FROM jobs WHERE id=? AND status='failed' AND stage IN ('copy_index','copy')",
                             (number,)).fetchone()
            if not job or "/" not in job["config"] or job["copy_invalidated"] or db.execute("""SELECT 1 FROM jobs WHERE dataset=? AND
                    (config=? OR instr(','||?||',', ','||config||',')>0
                    OR instr(','||base||',', ','||?||',')>0) AND (id>? OR status IN ('queued','running'))""",
                    (job["dataset"], job["config"], job["base"], job["config"], number)).fetchone():
                raise Conflict("The copy is unavailable or a newer run already exists")
            self._check(db, *self._select(job["dataset"], job["config"]))
            db.execute("UPDATE jobs SET status='queued',finished=NULL,error=NULL WHERE id=?", (number,))

    def log(self, job):
        return self.state / f"{job['id']}.log"
