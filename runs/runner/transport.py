"""SSH only starts and observes a transient unit. Losing the connection is safe."""
from contextlib import suppress
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess as sp
from threading import Thread
import time

from natural_rag.datasets.benchmarks import get_benchmark
from .queue import HERE, STAGES, fingerprint
from .results import active_inputs, bases, dependencies, checked_path, flags, input_ready, result_complete
from natural_rag.index_sources import owners

# A100 keeps only the index and answers. The judge runs on the VPS.
INVENTORY = """
from pathlib import Path
import hashlib, json
ready = {}
for path in Path('generated').glob('*/*/*/index/.done'):
    run = path.parents[1]
    if not (run/'index').is_symlink():
        manifest = run/'index/manifest.json'
        if not manifest.is_file():
            manifest = run/'index/index/manifest.json'
        ready[str(run.relative_to('generated'))] = hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else ''
for path in Path('generated').glob('*/*/*/answers/.done'):
    run = path.parents[1]
    ready.setdefault(str(run.relative_to('generated')), '')
print(json.dumps(ready))
"""

# The unique directory prevents duplicate dispatch even when SSH dies after systemd-run.
LAUNCH = r"""
set -eu
umask 077
cd "$HOME/workdir/natural_rag"
d="$HOME/.local/state/natural-rag-runner/$1"
unit="natural-rag-$1"
shift
mkdir -p "${d%/*}"
exec 9>"$d.lock"
flock 9
if mkdir "$d" 2>/dev/null; then
    cat > "$d/run.sh"
    systemd-run --user --quiet --collect --unit="$unit" \
        -p TimeoutStopSec=90 -p KillMode=control-group \
        /usr/bin/flock -n -o "$PWD/.git/ya.lock" /bin/bash "$d/run.sh" "$@"
fi
"""

# Serialize with an SSH launch that may still be in flight after disconnection.
STOP = r"""
set -eu
d="$HOME/.local/state/natural-rag-runner/$1"
mkdir -p "${d%/*}"
exec 9>"$d.lock"
flock 9
mkdir -p "$d"
unit="natural-rag-$1.service"
state=$(systemctl --user show -p LoadState --value "$unit")
if [[ $state != not-found ]]; then systemctl --user stop "$unit"; fi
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
if [[ $stage == infer ]]; then
    files=("$root/$3/$4/answers"/[0-9]*.json)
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


def run_process(queue, job, cmd, *, timeout=None, consume=None, **options):
    """Stop the entire local command group even when the child is silent."""
    queue.check_running(job)
    started = time.monotonic()
    with sp.Popen(cmd, start_new_session=True, stderr=sp.STDOUT, **options) as proc:
        if consume:
            reader = Thread(target=consume, args=(proc.stdout,))
            reader.start()
        try:
            while True:
                try:
                    return proc.wait(timeout=1)
                except sp.TimeoutExpired:
                    queue.check_running(job)
                    if timeout and time.monotonic() - started >= timeout:
                        raise sp.TimeoutExpired(cmd, timeout)
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
                with suppress(sp.TimeoutExpired):
                    proc.wait(timeout=15)
                # The shell can exit before a child that still holds the log pipe.
                os.killpg(proc.pid, signal.SIGKILL)
            raise
        finally:
            if consume:
                reader.join()


class Offline(Exception):
    pass


class Remote:
    def __init__(self, host, settings):
        self.target = settings["SSH_USER"] + "@" + host
        self.ssh = ["ssh", "-i", str(Path(settings["SSH_KEY"]).expanduser()),
                    "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=8",
                    "-oServerAliveInterval=10", "-oServerAliveCountMax=3"]

    def command(self, script, *args, data=b""):
        cmd = shlex.join(["bash", "-c", script, "--", *map(str, args)])
        try:
            proc = sp.run([*self.ssh, self.target, cmd], input=data, capture_output=True, timeout=45)
        except sp.TimeoutExpired as exc:
            raise Offline("SSH connection timed out") from exc
        if proc.returncode:
            error = Offline if proc.returncode == 255 else RuntimeError
            raise error(proc.stderr.decode(errors="replace").strip() or f"ssh: {proc.returncode}")
        return proc.stdout

    def stop(self, job):
        if not job["revision"] or job["stage"] in ("copy_index", "copy"):
            return
        index = job["start_at"] == "index" and job["stage"] != "infer"
        try:
            self.command(STOP, job["token"] + ("-index" if index else ""))
        except RuntimeError as exc:
            raise Offline(f"Could not confirm that the run stopped: {exc}") from exc

    def inventory(self):
        probe = """
            set -e
            cd "$HOME/workdir/natural_rag"
            flock -n .git/ya.lock true || { echo "The server is busy with another run or ya" >&2; exit 1; }
            python3 -c "$1"
        """
        return json.loads(self.command(probe, INVENTORY))

    def upload_inputs(self, queue, job):
        ready = self.inventory()
        dataset = job["dataset"]
        sources = []
        for name, digest in dependencies(job):
            source = checked_path(queue.generated, dataset, name)
            if not input_ready(source) or fingerprint(source) != digest:
                raise RuntimeError(f"Input index {name} has changed on the VPS")
            if ready.get(f"{dataset}/{name}") != digest:
                # rsync -R preserves only the path following /./
                sources.append(f"{source.parents[1]}/./{name}/index")
        if not sources:
            return
        staging = f"workdir/natural_rag/generated/{dataset}/.runner-incoming/{job['token']}-inputs"
        self.command('mkdir -p -- "$1"', staging)
        cmd = ["rsync", "-aR", "--partial", "--timeout=120", "--stats", "-e", shlex.join(self.ssh),
               *sources, f"{self.target}:{staging}/"]
        with queue.log(job).open("a") as log:
            print("Copying input indexes from the VPS to the A100:", *sources, file=log, flush=True)
            if code := run_process(queue, job, cmd, stdout=log):
                raise RuntimeError(f"Input index transfer failed: rsync exited with code {code}")

    def upload_index(self, queue, job):
        source = checked_path(queue.generated, job["dataset"], job["config"])
        index = source / "index"
        if not flags(source)[0] or (source / "requests").is_symlink():
            raise RuntimeError("The index from the VPS is unavailable")
        staging = f"workdir/natural_rag/generated/{job['dataset']}/.runner-incoming/{job['token']}"
        if job["base"]:
            # The worker already has all verified owners. Resume old link-based runs
            # with the current dependency list, without uploading their old indexes.
            self.command('set -e; mkdir -p -- "$1"; dir=$1; shift; printf "%s\\n" "$@" > "$dir/use_index.txt"',
                         staging, *bases(job["base"]))
            return
        if index.is_symlink() or owners(source):
            raise RuntimeError("Unknown shared index")
        self.command('mkdir -p -- "$1"', staging)
        cmd = ["rsync", "-a", "--partial", "--timeout=120", "--stats", "-e", shlex.join(self.ssh),
               "--exclude=/answers", "--exclude=/evals", "--exclude=/requests/infer",
               "--exclude=/requests/evaluate", "--exclude=/.runner-id", "--exclude=/infer_ttft.json",
               "--exclude=/dashboard_summary.json",
               str(source) + "/", f"{self.target}:{staging}/"]
        with queue.log(job).open("a") as log:
            print("Copying the saved index from the VPS to the A100", file=log, flush=True)
            if code := run_process(queue, job, cmd, stdout=log):
                raise RuntimeError(f"Index transfer failed: rsync exited with code {code}")

    def follow(self, queue, job, *, index_only=False):
        log = queue.log(job)
        # A separate unit and log cursor for each phase, one token for the artifacts.
        phase = "index" if index_only else ("infer" if job["start_at"] == "infer" else "continue")
        suffix = "-index" if index_only else ""
        unit = job["token"] + suffix
        offset = queue.state / f"{job['id']}{suffix}.offset"
        start = int(offset.read_text()) if offset.exists() else 0
        while True:
            queue.check_running(job)
            header, _, chunk = self.command(
                POLL, unit, start + 1, job["dataset"], job["config"]
            ).partition(b"\n")
            if header == b"missing":
                launch_stage = "infer" if phase == "continue" else "deploy"
                if offset.exists() or job["stage"] != launch_stage:
                    raise RuntimeError("Run state is missing on the A100. This run cannot be restarted")
                inputs = active_inputs(job)
                if inputs and phase != "continue":
                    self.upload_inputs(queue, job)
                if phase == "infer":
                    self.upload_index(queue, job)
                queue.check_running(job)
                branch = (job["source_branch"],) if job["source_branch"] else ()
                self.command(LAUNCH, unit, job["revision"], job["engine"], job["config"],
                             job["dataset"], job["confirmed"], job["base"] or "-",
                             inputs or "-", job["manifest"] if inputs else "-", phase, job["token"],
                             *branch,
                             data=(HERE / "remote.sh").read_bytes())
                offset.write_text("0")
                continue
            status, stage, size, *details = header.decode().split()
            if details and stage == "infer":
                details = [f"{details[0]}/{get_benchmark(job['dataset']).questions}"]
            queue.progress[job["id"]] = " ".join(details) if status == "running" else ""
            if stage not in STAGES[:-2]:
                raise RuntimeError("Unknown stage on the A100")
            if phase == "continue":
                stage = "infer"
            if stage != job["stage"] and job["stage"] not in ("copy_index", "copy"):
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
                raise RuntimeError("The A100 service stopped without recording an exit code. Check the lock and the systemd journal")
            if status != "running":
                raise RuntimeError(f"Stage {stage} exited with code {status}")
            time.sleep(4)

    def transfer(self, queue, job, size, *, index_only=False):
        root = queue.generated
        dataset, name = job["dataset"], job["config"]
        incoming = root / ".runner-incoming" / (job["token"] + ("-index" if index_only else ""))
        dest = checked_path(root, dataset, name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Crash between publication and committing "done" to SQLite.
        marker = dest / ".runner-id"
        same_run = marker.is_file() and marker.read_text().strip() == job["token"]
        index_ready, answers_ready, _ = flags(dest)
        if same_run and index_ready and (index_only or answers_ready):
            return
        incoming.mkdir(parents=True, exist_ok=True)
        partial = sum(f.stat().st_size for f in incoming.rglob("*") if not f.is_symlink() and f.is_file())
        # --link-dest skips unchanged index files; the second pass also picks up
        # any engine files updated on shutdown, e.g. SQLite journals.
        reuse = not index_only and index_ready
        if not reuse and size - partial > shutil.disk_usage(root).free:
            raise RuntimeError(f"Insufficient space on the VPS. Required: {size} bytes")
        path = f"workdir/natural_rag/generated/{dataset}/{name}/"
        cmd = ["rsync", "-a", "--protect-args", "--partial", "--timeout=120", "--stats", "-e", shlex.join(self.ssh),
               *(["--link-dest=" + str(dest.resolve())] if reuse else []),
               *(["--exclude=/answers", "--exclude=/evals", "--exclude=/requests/infer",
                  "--exclude=/requests/evaluate"] if index_only else []),
               f"{self.target}:{path}", str(incoming) + "/"]
        with queue.log(job).open("ab") as log:
            for attempt in range(3):
                code = run_process(queue, job, cmd, stdout=log, timeout=7200)
                if not code:
                    break
                if attempt == 2:
                    raise RuntimeError(f"rsync exited with code {code}")
                time.sleep(5)
        with queue.running(job):
            previous = publish(incoming, dest, job, index_only=index_only)
        if previous is not None:
            shutil.rmtree(previous)


def clear_previous(queue, job):
    dest = checked_path(queue.generated, job["dataset"], job["config"])
    if not job["confirmed"] and result_complete(
        flags(dest), index_only=job["index_only"], infer_only=job["infer_only"],
    ):
        raise RuntimeError("A completed result already exists on the VPS")
    queue.clear_dependents(job)
    if not dest.exists():
        return
    with queue.log(job).open("a") as out:
        print(f"Removing the previous result on the VPS: {dest}", file=out)
    shutil.rmtree(dest)


def publish(incoming, dest, job, *, index_only=False):
    """Return the old directory for cleanup outside the queue transaction."""
    if (incoming / ".runner-id").read_text().strip() != job["token"]:
        raise RuntimeError("The results on the A100 belong to a different run")
    if job["base"]:
        if (owners(incoming) != bases(job["base"]) or (incoming / "index").exists()
                or (incoming / "index").is_symlink()):
            raise RuntimeError("Invalid list of shared indexes")
        for name, digest in dependencies(job):
            base = dest.parents[1] / name
            if (not input_ready(base)
                    or fingerprint(base) != digest):
                raise RuntimeError(f"Shared index {name} has changed")
    elif owners(incoming) or (incoming / "index").is_symlink() or not flags(incoming)[0]:
        raise RuntimeError("No completed index was received")
    if dest.is_symlink() or (incoming / "answers").is_symlink():
        raise RuntimeError("Unsafe result path")
    if index_only:
        if (incoming / "answers").exists() or (incoming / "evals").exists():
            raise RuntimeError("The index copy contains answers or evaluations")
    elif not flags(incoming)[1]:
        raise RuntimeError("The answer copy could not be verified")
    if not dest.exists():
        incoming.rename(dest)
        return
    marker = dest / ".runner-id"
    same_run = marker.is_file() and marker.read_text().strip() == job["token"]
    if index_only or flags(dest)[1] or (job["start_at"] != "infer" and not same_run):
        raise RuntimeError("A different result appeared on the VPS during the run")
    previous = incoming.with_name(job["token"] + ".previous")
    dest.rename(previous)
    try:
        incoming.rename(dest)
    except OSError:
        previous.rename(dest)
        raise
    return previous
