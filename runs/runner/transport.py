"""SSH only starts and observes a transient unit. Losing the connection is safe."""
import json
from pathlib import Path
import shlex
import shutil
import subprocess as sp
import time

from .queue import BENCHMARKS, HERE, STAGES, flags, fingerprint

# Only completed runs are candidates for shared indexes.
INVENTORY = """
from pathlib import Path
import hashlib, json
ready = {}
for path in Path('generated').glob('*/*/evals/.done'):
    run = path.parents[1]
    if (run/'answers/.done').is_file() and (run/'index/.done').is_file():
        manifest = run/'index/manifest.json'
        ready[run.parent.name+'/'+run.name] = hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else ''
print(json.dumps(ready))
"""

# The unique directory prevents duplicate dispatch even when SSH dies after systemd-run.
LAUNCH = r"""
set -eu
umask 077
cd "$HOME/workdir/natural_rag"
d="$HOME/.local/state/natural-rag-runner/$1"
unit="natural-rag-$1"
hours=$2
shift 2
mkdir -p "${d%/*}"
if mkdir "$d" 2>/dev/null; then
    cat > "$d/run.sh"
    systemd-run --user --quiet --collect --unit="$unit" -p "RuntimeMaxSec=${hours}h" \
        -p TimeoutStopSec=90 -p KillMode=control-group \
        /usr/bin/flock -n -o "$PWD/.git/ya.lock" /bin/bash "$d/run.sh" "$@"
fi
"""

POLL = r"""
set -eu
d="$HOME/.local/state/natural-rag-runner/$1"
if [[ ! -d $d ]]; then echo missing; exit; fi
cd "$d"
status=running
if [[ -f exit ]]; then status=$(cat exit)
elif ! systemctl --user is-active --quiet "natural-rag-$1"; then
    if [[ -f exit ]]; then status=$(cat exit); else status=lost; fi
fi
stage=$(cat stage 2>/dev/null || echo deploy)
root="$HOME/workdir/natural_rag/generated"
progress=
shopt -s nullglob
if [[ $stage == infer || $stage == evaluate ]]; then
    sub=answers
    if [[ $stage == evaluate ]]; then sub=evals; fi
    files=("$root/$3/$4/$sub"/[0-9]*.json)
    progress=${#files[@]}
elif [[ $stage == index ]]; then
    for f in "$root"/vllm-*.log; do
        if [[ $f -nt stage ]]; then
            part=$(tail -c 8192 "$f" | grep -oE '[0-9]+/[0-9]+ \[.*it/s|[0-9]+/[0-9]+ \[.*s/it' | tail -1 | cut -d' ' -f1)
            if [[ -n $part ]]; then progress="$progress ${f##*/} $part"; fi
        fi
    done
fi
echo "$status $stage $(cat bytes 2>/dev/null || echo 0) $progress"
if [[ -f log ]]; then tail -c "+$2" log | head -c 262144; fi
"""


class Offline(Exception):
    pass


class Remote:
    def __init__(self, host, settings):
        self.target = settings["SSH_USER"] + "@" + host
        self.ssh = ["ssh", "-i", str(Path(settings["SSH_KEY"]).expanduser()),
                    "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=8",
                    "-oServerAliveInterval=10", "-oServerAliveCountMax=3"]
        self.hours = settings.get("MAX_HOURS", "24")
        if not self.hours.isdecimal() or not 1 <= int(self.hours) <= 168:
            raise ValueError("MAX_HOURS должен быть от 1 до 168")

    def command(self, script, *args, data=b""):
        cmd = shlex.join(["bash", "-c", script, "--", *map(str, args)])
        try:
            proc = sp.run([*self.ssh, self.target, cmd], input=data, capture_output=True, timeout=45)
        except sp.TimeoutExpired as exc:
            raise Offline("Таймаут SSH") from exc
        if proc.returncode:
            error = Offline if proc.returncode == 255 else RuntimeError
            raise error(proc.stderr.decode(errors="replace").strip() or f"ssh: {proc.returncode}")
        return proc.stdout

    def inventory(self):
        probe = """
            set -e
            cd "$HOME/workdir/natural_rag"
            flock -n .git/ya.lock true || { echo "Сервер занят другим запуском или ya" >&2; exit 1; }
            python3 -c "$1"
        """
        return json.loads(self.command(probe, INVENTORY))

    def launch(self, job):
        self.command(LAUNCH, job["token"], self.hours, job["revision"], job["engine"],
                     job["config"], job["dataset"], job["confirmed"], job["base"] or "-",
                     job["manifest"] or "-", data=(HERE / "remote.sh").read_bytes())

    def follow(self, queue, job):
        log = queue.log(job)
        # Separate byte offset for the cloud log, independent of local Git/rsync output.
        offset = queue.state / f"{job['id']}.offset"
        start = int(offset.read_text()) if offset.exists() else 0
        while True:
            header, _, chunk = self.command(
                POLL, job["token"], start + 1, job["dataset"], job["config"]
            ).partition(b"\n")
            if header == b"missing":
                if offset.exists() or job["stage"] != "deploy":
                    raise RuntimeError("На A100 отсутствует состояние запуска. Повторный запуск запрещён")
                self.launch(job)
                offset.write_text("0")
                continue
            status, stage, size, *details = header.decode().split()
            if details and stage in ("infer", "evaluate"):
                details = [f"{details[0]}/{BENCHMARKS[job['dataset']].questions}"]
            queue.progress[job["id"]] = " ".join(details) if status == "running" else ""
            if stage not in STAGES[:-1]:
                raise RuntimeError("Неизвестный этап на A100")
            if stage != job["stage"] and job["stage"] != "copy":
                queue.update(job, stage=stage)
            if chunk:
                with log.open("ab") as out:
                    out.write(chunk)
                start += len(chunk)
                tmp = offset.with_suffix(".tmp")
                tmp.write_text(str(start))
                tmp.replace(offset)
                if len(chunk) == 262144:
                    continue
            if status == "0":
                return int(size)
            if status == "lost":
                raise RuntimeError("Служба A100 остановилась без кода выхода. Проверьте блокировку и таймаут")
            if status != "running":
                raise RuntimeError(f"Этап {stage} завершился с кодом {status}")
            time.sleep(4)

    def transfer(self, queue, job, size):
        root = queue.generated
        dataset, name = job["dataset"], job["config"]
        incoming = root / ".runner-incoming" / job["token"]
        dest = root / dataset / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Crash between publication and committing "done" to SQLite.
        marker = dest / ".runner-id"
        if marker.is_file() and marker.read_text().strip() == job["token"] and all(flags(dest)):
            return
        incoming.mkdir(parents=True, exist_ok=True)
        partial = sum(f.stat().st_size for f in incoming.rglob("*") if not f.is_symlink() and f.is_file())
        if size - partial > shutil.disk_usage(root).free:
            raise RuntimeError(f"Недостаточно места на VPS, требуется {size} байт")
        path = f"workdir/natural_rag/generated/{dataset}/{name}/"
        cmd = ["rsync", "-a", "--partial", "--timeout=120", "--stats", "-e", shlex.join(self.ssh),
               f"{self.target}:{path}", str(incoming) + "/"]
        with queue.log(job).open("ab") as log:
            for attempt in range(3):
                result = sp.run(cmd, stdout=log, stderr=sp.STDOUT, timeout=7200)
                if not result.returncode:
                    break
                if attempt == 2:
                    raise RuntimeError(f"rsync: код {result.returncode}")
                time.sleep(5)
        publish(incoming, dest, job)


def clear_previous(queue, job):
    dest = queue.generated / job["dataset"] / job["config"]
    if dest.is_symlink() or (dest.exists() and not dest.is_dir()):
        raise RuntimeError("Небезопасный путь на VPS")
    if not dest.exists():
        return
    if all(flags(dest)) and not job["confirmed"]:
        raise RuntimeError("На VPS уже есть готовый результат")
    with queue.log(job).open("a") as out:
        print(f"Удаляю прежний результат на VPS: {dest}", file=out)
    shutil.rmtree(dest)


def publish(incoming, dest, job):
    if (incoming / ".runner-id").read_text().strip() != job["token"]:
        raise RuntimeError("На A100 результаты другого запуска")
    if job["base"]:
        base = dest.parent / job["base"]
        if (not all(flags(base)) or fingerprint(base) != job["manifest"]
                or (incoming / "index").readlink() != Path("..") / job["base"] / "index"):
            raise RuntimeError("Общий индекс изменился")
        complete = all(flags(incoming)[1:])
    else:
        complete = not (incoming / "index").is_symlink() and all(flags(incoming))
    if not complete or dest.is_symlink():
        raise RuntimeError("Проверка каталога или флагов .done не пройдена")
    if dest.exists():
        raise RuntimeError("Во время прогона на VPS появился другой результат")
    incoming.rename(dest)
