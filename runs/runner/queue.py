"""Долговечная очередь. Запись выдаётся одному потоку и одному серверу."""
from contextlib import contextmanager
from datetime import datetime, timezone
from graphlib import TopologicalSorter
import hashlib
import json
import logging
from pathlib import Path
import re
import shutil
import sqlite3
import uuid

from natural_rag_evals.index_sources import manifest_path
from .results import (Conflict, active_inputs, bases, checked_path, delete_results, dependencies,
                      flags, has_outputs, index_dependents, next_stage)

from natural_rag.benchmarks import BENCHMARKS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGES = ("deploy", "build", "clean", "index", "copy_index", "infer", "copy", "evaluate")
NAME = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*")


def catalog():
    configs = {}
    for path in sorted((ROOT / "engines").glob("*/configs/*.sh")):
        name, engine = path.stem, path.parents[1].name
        if not NAME.fullmatch(name) or not NAME.fullmatch(engine) or name in configs:
            raise ValueError(f"Недопустимый или повторяющийся конфиг {path}")
        script = path.read_text()
        match = re.search(r"^USE_INDEX=\(([^)]*)\)$", script, re.M)
        pairs = match[1].split() if match else []
        names = [pair.partition(":")[0] for pair in pairs]
        paths = [pair.partition(":")[2] for pair in pairs]
        index_only = bool(re.search(r"^INDEX_ONLY=1$", script, re.M))
        replace = re.findall(r"^[ \t]*REPLACE_INDEX=(.*)$", script, re.M)
        if replace and (replace != ["1"] or not pairs
                        or any(p == "/output" or p.startswith("/output/") for p in paths)):
            raise ValueError(f"Недопустимый REPLACE_INDEX в {path}")
        if (("USE_INDEX=" in script and not pairs) or len(re.findall(r"^[ \t]*USE_INDEX=", script, re.M)) > 1
                or len(set(names)) != len(names)
                or len(set(paths)) != len(paths) or "/work" in paths
                or (index_only and pairs and not replace) or any(not re.fullmatch(
                    r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*:(?:/[a-zA-Z0-9_][a-zA-Z0-9_.-]*)+", pair)
                    for pair in pairs)):
            raise ValueError(f"Недопустимый USE_INDEX в {path}")
        inputs = ",".join(names) or None
        configs[name] = dict(engine=engine, base=None if replace else inputs,
                             build_base=inputs if replace else None, index_only=index_only)
    graph = TopologicalSorter()
    for name, info in configs.items():
        inputs = bases(info["base"] or info["build_base"])
        for owner in inputs:
            if owner not in configs or configs[owner]["base"]:
                raise ValueError(f"{name}: нет собственного индекса у {owner}")
        graph.add(name, *inputs)
    graph.prepare()  # Reject cycles between configs that both produce their own index.
    return configs


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fingerprint(path):
    return hashlib.sha256(manifest_path(path).read_bytes()).hexdigest()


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
        if dataset not in BENCHMARKS or config not in configs:
            raise ValueError("Неизвестный датасет или конфиг")
        return checked_path(self.generated, dataset, config), configs

    def _check(self, db, directory, configs, *, replacing=False, dependents=None, exclude=None, build_base=None):
        dataset, config = directory.parent.name, directory.name
        inputs = bases(configs[config]["base"] or build_base)
        linked = index_dependents(self.generated, dataset, configs).get(config, []) if replacing else []
        targets = {config, *linked}
        for job in db.execute("""SELECT id,config,base,build_base,stage,dependents FROM jobs
                                WHERE dataset=? AND status IN ('queued','running')""", (dataset,)):
            if job["id"] == exclude:
                continue
            reserved = {job["config"], *json.loads(job["dependents"])}
            if targets & reserved or targets.intersection(bases(active_inputs(job))) or reserved.intersection(inputs):
                raise Conflict("Конфиг или связанный с ним индекс уже занят")
        affected = [name for name in linked if has_outputs(directory.parent / name)]
        if replacing:
            approved = [] if dependents is None else dependents
            # A restart during cleanup can leave a subset of the approved results.
            if affected != approved and (exclude is None or not set(affected).issubset(approved)):
                raise Conflict("Список зависимых результатов изменился. Обновите страницу и подтвердите заново")
        return affected

    def _delete(self, db, dataset, config, scope):
        delete_results(checked_path(self.generated, dataset, config), scope)
        db.execute("INSERT OR REPLACE INTO resets VALUES (?,?,?)", (dataset, config, scope))
        if scope != "evaluate":
            db.execute("""UPDATE jobs SET copy_invalidated=1 WHERE dataset=? AND config=?
                          AND status='failed' AND stage IN ('copy_index','copy')""", (dataset, config))

    def _clear_dependents(self, db, directory, affected):
        dataset = directory.parent.name
        for name in affected:
            self._delete(db, dataset, name, "infer")
        # A failed transfer can leave all answers on the A100 and only a link on the VPS.
        db.execute("""UPDATE jobs SET copy_invalidated=1 WHERE dataset=? AND instr(','||base||',', ','||?||',')>0
                      AND status='failed' AND stage IN ('copy_index','copy')""", (dataset, directory.name))

    def clear_dependents(self, job):
        with self.running(job) as db:
            directory, configs = self._select(job["dataset"], job["config"])
            affected = self._check(db, directory, configs, replacing=True,
                                   dependents=json.loads(job["dependents"]), exclude=job["id"],
                                   build_base=job["build_base"])
            self._clear_dependents(db, directory, affected)

    def resets(self, dataset):
        with self.db() as db:
            return dict(db.execute("SELECT config,scope FROM resets WHERE dataset=?", (dataset,)))

    def delete(self, dataset, config, scope, *, dependents=None):
        if scope not in ("evaluate", "infer", "all"):
            raise ValueError("Неверная область удаления")
        with self.db() as db:
            directory, configs = self._select(dataset, config)
            affected = self._check(db, directory, configs, replacing=scope == "all", dependents=dependents)
            if not directory.is_dir():
                raise Conflict("На VPS нет результата для удаления")
            if scope == "all":
                self._clear_dependents(db, directory, affected)
            self._delete(db, dataset, config, scope)

    def submit(self, dataset, config, confirmed=False, *, resume=False, remote_ready=False, dependents=None):
        with self.db() as db:
            directory, configs = self._select(dataset, config)
            info = configs[config]
            reset = db.execute("SELECT scope FROM resets WHERE dataset=? AND config=?",
                               (dataset, config)).fetchone()
            start = next_stage(directory, info["index_only"]) if resume else "index"
            build_base = info["build_base"] if start == "index" else None
            affected = self._check(db, directory, configs, replacing=start == "index", dependents=dependents,
                                   build_base=build_base)
            if affected and not confirmed:
                raise Conflict("Подтвердите удаление зависимых результатов")
            if resume:
                if not start or (start == "index" and not reset):
                    raise Conflict("Состояние изменилось. Обновите список конфигов")
                confirmed = confirmed or bool(reset)
            ready = flags(directory)
            if start != "evaluate" and not confirmed and (remote_ready or (ready[0] if info["index_only"] else all(ready))):
                raise Conflict("Подтвердите замену предыдущего результата")
            base = info["base"]
            hashes = []
            if start != "evaluate":
                for owner in bases(base or build_base):
                    path = checked_path(self.generated, dataset, owner)
                    if (not (path / "index/.done").is_file() or (path / "index").is_symlink()
                            or not manifest_path(path).is_file()):
                        raise Conflict(f"Требуется готовый индекс {owner} на VPS")
                    hashes.append(fingerprint(path))
            manifest = ",".join(hashes) or None
            return db.execute("""INSERT INTO jobs
                (token,dataset,config,engine,base,build_base,manifest,confirmed,created,start_at,stage,host,dependents,index_only)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (uuid.uuid4().hex, dataset, config, info["engine"], base, build_base, manifest, confirmed, now(), start,
                 "evaluate" if start == "evaluate" else None, "VPS" if start == "evaluate" else None,
                 json.dumps(affected), info["index_only"])).lastrowid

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

    def evaluated(self, job):
        with self.running(job, finishing=True) as db:
            db.execute("UPDATE jobs SET status='done',finished=? WHERE id=?", (now(), job["id"]))
            db.execute("DELETE FROM resets WHERE dataset=? AND config=?", (job["dataset"], job["config"]))

    def current(self, host):
        with self.db() as db:
            row = db.execute("SELECT * FROM jobs WHERE status='running' AND host=?", (host,)).fetchone()
            return dict(row) if row else None

    def claim(self, host, ready):
        with self.db() as db:
            if db.execute("SELECT 1 FROM jobs WHERE host=? AND status='running'", (host,)).fetchone():
                return None
            for job in db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY id"):
                if (host == "VPS") != (job["stage"] == "evaluate"):
                    continue
                if host != "VPS" and any(ready.get(f"{job['dataset']}/{name}") != digest
                                         for name, digest in dependencies(job)):
                    continue
                if job["stage"] in ("copy_index", "copy") and job["host"] != host:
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
                raise Conflict("Задание уже завершено")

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
                    elif stage == "copy" and ready[1]:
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
                logging.exception("Не удалось удалить неполную копию %s", incoming)
        with self.log(job).open("a") as out:
            print("\nЗапуск отменён пользователем", file=out)

    def force_fail(self, number, can_force):
        with self.db() as db:
            job = db.execute("""SELECT * FROM jobs WHERE id=? AND status='running'
                                AND host!='VPS'""", (number,)).fetchone()
            if not job or not can_force(job):
                raise Conflict("Можно завершить только активное задание на недоступной A100")
            db.execute("""UPDATE jobs SET status='failed',finished=?,error=?,copy_invalidated=1
                          WHERE id=?""", (now(), "Принудительно завершено пользователем при потере связи с A100",
                                         number))
        self.progress.pop(number, None)

    def retry_copy(self, number):
        with self.db() as db:
            job = db.execute("SELECT * FROM jobs WHERE id=? AND status='failed' AND stage IN ('copy_index','copy')",
                             (number,)).fetchone()
            if not job or job["copy_invalidated"] or db.execute("""SELECT 1 FROM jobs WHERE dataset=? AND
                    (config=? OR instr(','||?||',', ','||config||',')>0
                    OR instr(','||base||',', ','||?||',')>0) AND (id>? OR status IN ('queued','running'))""",
                    (job["dataset"], job["config"], job["base"], job["config"], number)).fetchone():
                raise Conflict("Копирование недоступно или уже есть более новый запуск")
            self._check(db, *self._select(job["dataset"], job["config"]))
            db.execute("UPDATE jobs SET status='queued',finished=NULL,error=NULL WHERE id=?", (number,))

    def log(self, job):
        return self.state / f"{job['id']}.log"
