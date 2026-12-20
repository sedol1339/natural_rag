"""Долговечная очередь. Запись выдаётся одному потоку и одному серверу."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import sqlite3
import uuid

from .results import Conflict, checked_path, delete_results, flags, next_stage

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
        match = re.search(r"^USE_INDEX=([\w.-]+)$", path.read_text(), re.M)
        configs[name] = dict(engine=engine, base=match[1] if match else None)
    return configs


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fingerprint(path):
    return hashlib.sha256((path / "index/manifest.json").read_bytes()).hexdigest()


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
            if "start_at" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN start_at TEXT DEFAULT 'index'")
            if "gpu_host" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN gpu_host TEXT")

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

    def _check(self, db, dataset, config):
        configs = catalog()
        if dataset not in BENCHMARKS or config not in configs:
            raise ValueError("Неизвестный датасет или конфиг")
        base = configs[config]["base"]
        if db.execute("""SELECT 1 FROM jobs WHERE dataset=? AND status IN ('queued','running')
                         AND (config=? OR config=? OR base=?)""",
                      (dataset, config, base, config)).fetchone():
            raise Conflict("Конфиг или связанный с ним индекс уже занят")
        return checked_path(self.generated, dataset, config), configs[config]

    def resets(self, dataset):
        with self.db() as db:
            return dict(db.execute("SELECT config,scope FROM resets WHERE dataset=?", (dataset,)))

    def delete(self, dataset, config, scope):
        if scope not in ("evaluate", "infer", "all"):
            raise ValueError("Неверная область удаления")
        with self.db() as db:
            directory, _ = self._check(db, dataset, config)
            delete_results(directory, scope)
            db.execute("INSERT OR REPLACE INTO resets VALUES (?,?,?)", (dataset, config, scope))

    def submit(self, dataset, config, confirmed=False, *, resume=False, remote_ready=False):
        with self.db() as db:
            directory, info = self._check(db, dataset, config)
            reset = db.execute("SELECT scope FROM resets WHERE dataset=? AND config=?",
                               (dataset, config)).fetchone()
            start = next_stage(directory) if resume else "index"
            if resume:
                if not start or (start == "index" and not reset):
                    raise Conflict("Состояние изменилось. Обновите список конфигов")
                confirmed = confirmed or bool(reset)
            if start != "evaluate" and not confirmed and (remote_ready or all(flags(directory))):
                raise Conflict("Подтвердите замену предыдущего результата")
            base = info["base"]
            if base and start != "evaluate":
                path = directory.parent / base
                if not all(flags(path)) or not (path / "index/manifest.json").is_file():
                    raise Conflict(f"Требуется готовый прогон {base} на VPS")
                manifest = fingerprint(path)
            else:
                manifest = None
            return db.execute("""INSERT INTO jobs
                (token,dataset,config,engine,base,manifest,confirmed,created,start_at,stage,host)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (uuid.uuid4().hex, dataset, config, info["engine"], base, manifest, confirmed, now(), start,
                 "evaluate" if start == "evaluate" else None, "VPS" if start == "evaluate" else None)).lastrowid

    def enqueue_evaluation(self, job):
        # Release the GPU and reserve the result for evaluation in the same transaction.
        with self.db() as db:
            db.execute("""UPDATE jobs SET status='queued', stage='evaluate', gpu_host=host,
                          host='VPS' WHERE id=?""", (job["id"],))
            db.execute("DELETE FROM resets WHERE dataset=? AND config=?", (job["dataset"], job["config"]))

    def evaluated(self, job):
        with self.db() as db:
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
                key = f"{job['dataset']}/{job['base']}"
                if host != "VPS" and job["base"] and ready.get(key) != job["manifest"]:
                    continue
                if job["stage"] in ("copy_index", "copy") and job["host"] != host:
                    continue
                db.execute("""UPDATE jobs SET host=?, status='running', started=coalesce(started,?),
                              stage=coalesce(stage,'deploy') WHERE id=?""", (host, now(), job["id"]))
                return dict(db.execute("SELECT * FROM jobs WHERE id=?", (job["id"],)).fetchone())

    def update(self, job, **fields):
        with self.db() as db:
            columns = ", ".join(f"{key}=?" for key in fields)
            db.execute(f"UPDATE jobs SET {columns} WHERE id=?", (*fields.values(), job["id"]))
        job.update(fields)

    def cancel(self, number):
        with self.db() as db:
            if not db.execute("UPDATE jobs SET status='cancelled',finished=? WHERE id=? AND status='queued'",
                              (now(), number)).rowcount:
                raise Conflict("Задание уже снято или запущено")

    def retry_copy(self, number):
        with self.db() as db:
            job = db.execute("SELECT * FROM jobs WHERE id=? AND status='failed' AND stage IN ('copy_index','copy')",
                             (number,)).fetchone()
            if not job or db.execute("""SELECT 1 FROM jobs WHERE dataset=? AND
                    (config=? OR config=? OR base=?) AND (id>? OR status IN ('queued','running'))""",
                    (job["dataset"], job["config"], job["base"], job["config"], number)).fetchone():
                raise Conflict("Копирование недоступно или уже есть более новый запуск")
            db.execute("UPDATE jobs SET status='queued',finished=NULL,error=NULL WHERE id=?", (number,))

    def log(self, job):
        return self.state / f"{job['id']}.log"
