"""SSH only starts and observes a transient unit. Losing the connection is safe."""
import json
from pathlib import Path
import shlex
import shutil
import subprocess as sp
import time

from .queue import HERE, ROOT, STAGES, flags, fingerprint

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
echo "$status $(cat stage 2>/dev/null || echo deploy) $(cat bytes 2>/dev/null || echo 0)"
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
        return json.loads(self.command('cd "$HOME/workdir/natural_rag" && python3 -c "$1"', INVENTORY))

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
            header, _, chunk = self.command(POLL, job["token"], start + 1).partition(b"\n")
            if header == b"missing":
                self.launch(job)
                continue
            status, stage, size = header.decode().split()
            if stage not in STAGES[:-1]:
                raise RuntimeError("Неизвестный этап на A100")
            if stage != job["stage"]:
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
        incoming.mkdir(parents=True, exist_ok=True)
        if size > shutil.disk_usage(root).free:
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
        if all(flags(dest)) and not job["confirmed"]:
            raise RuntimeError("На VPS уже есть готовый результат")
        shutil.rmtree(dest)
    incoming.rename(dest)
