"""Долговечная очередь. Запись выдаётся одному потоку и одному серверу."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import sqlite3
import uuid

from natural_rag.benchmarks import BENCHMARKS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGES = ("deploy", "build", "clean", "index", "infer", "evaluate", "copy")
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


def flags(path):
    return [(path / sub / ".done").is_file() for sub in ("index", "answers", "evals")]


def fingerprint(path):
    return hashlib.sha256((path / "index/manifest.json").read_bytes()).hexdigest()


class Conflict(Exception):
    pass


class Queue:
    def __init__(self, state=HERE / "state", generated=ROOT / "generated"):
        self.progress = {}
        self.state, self.generated = state, generated
        state.mkdir(mode=0o700, exist_ok=True)
        with self.db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY, token TEXT UNIQUE, dataset TEXT, config TEXT,
                    engine TEXT, base TEXT, manifest TEXT, confirmed INTEGER,
                    status TEXT DEFAULT 'queued', stage TEXT, host TEXT, revision TEXT,
                    created TEXT, started TEXT, finished TEXT, error TEXT);
                CREATE UNIQUE INDEX IF NOT EXISTS active_config ON jobs(dataset, config)
                    WHERE status IN ('queued','running');
                CREATE UNIQUE INDEX IF NOT EXISTS busy ON jobs(host) WHERE status='running';
            """)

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

    def submit(self, dataset, config, confirmed):
        configs = catalog()
        if dataset not in BENCHMARKS or config not in configs:
            raise ValueError("Неизвестный датасет или конфиг")
        base = configs[config]["base"]
        folder = self.generated / dataset
        with self.db() as db:
            if db.execute("""SELECT 1 FROM jobs WHERE dataset=? AND status IN ('queued','running')
                             AND (config=? OR config=? OR base=?)""",
                          (dataset, config, base, config)).fetchone():
                raise Conflict("Конфиг или связанный с ним индекс уже занят")
            if all(flags(folder / config)) and not confirmed:
                raise Conflict("Подтвердите удаление готового результата")
            if base and (base not in configs or not all(flags(folder / base))
                         or not (folder / base / "index/manifest.json").is_file()):
                raise Conflict(f"Требуется готовый прогон {base} на VPS")
            return db.execute("""INSERT INTO jobs
                (token,dataset,config,engine,base,manifest,confirmed,created) VALUES (?,?,?,?,?,?,?,?)""",
                (uuid.uuid4().hex, dataset, config, configs[config]["engine"], base,
                 fingerprint(folder / base) if base else None, confirmed, now())).lastrowid

    def current(self, host):
        with self.db() as db:
            row = db.execute("SELECT * FROM jobs WHERE status='running' AND host=?", (host,)).fetchone()
            return dict(row) if row else None

    def claim(self, host, ready):
        with self.db() as db:
            if db.execute("SELECT 1 FROM jobs WHERE host=? AND status='running'", (host,)).fetchone():
                return None
            for job in db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY id"):
                key = f"{job['dataset']}/{job['base']}"
                if job["base"] and ready.get(key) != job["manifest"]:
                    continue
                if job["stage"] == "copy" and job["host"] != host:
                    continue
                db.execute("""UPDATE jobs SET host=?, status='running', started=?,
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
            job = db.execute("SELECT * FROM jobs WHERE id=? AND status='failed' AND stage='copy'",
                             (number,)).fetchone()
            if not job or db.execute("""SELECT 1 FROM jobs WHERE dataset=? AND
                    (config=? OR config=? OR base=?) AND (id>? OR status IN ('queued','running'))""",
                    (job["dataset"], job["config"], job["base"], job["config"], number)).fetchone():
                raise Conflict("Копирование недоступно или уже есть более новый запуск")
            db.execute("UPDATE jobs SET status='queued',finished=NULL,error=NULL WHERE id=?", (number,))

    def log(self, job):
        return self.state / f"{job['id']}.log"
