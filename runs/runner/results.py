"""Operations on the canonical result directory on the VPS."""
from collections import defaultdict
import os
from pathlib import Path
import shutil

from natural_rag.judge_presets import DEFAULT_JUDGE
from natural_rag.index_sources import RUN_ID, manifest_path, owner_path, owners


class Conflict(Exception):
    pass


def flags(path, *, own=False, judge=DEFAULT_JUDGE):
    try:
        names = owners(path)
        if own and (names or (path / "index").is_symlink()):
            sources = []
        else:
            sources = [owner_path(path, name) for name in names] or [path]
    except (OSError, ValueError):
        sources = []
    ready = bool(sources) and all((run / "index/.done").is_file() for run in sources)
    evaluated = (path / "evals" / judge / ".done").is_file()
    return [ready, (path / "answers/.done").is_file(), evaluated]


def input_ready(path):
    index = path / "index"
    link = path / "use_index.txt"
    return (not path.parent.is_symlink() and not path.is_symlink() and not index.is_symlink()
            and not link.exists() and not link.is_symlink()
            and (index / ".done").is_file() and manifest_path(path).is_file())


def bases(value):
    # Commas cannot occur in config names or SHA-256 digests. Old singletons still work.
    return value.split(",") if value else []


def active_inputs(job):
    # Once the engine has closed, even a retry of the transfer only needs its output.
    if job["stage"] in ("copy_index", "infer", "copy", "evaluate"):
        return job["base"]
    return job["base"] or job["build_base"]


def dependencies(job):
    inputs = active_inputs(job)
    return zip(bases(inputs), bases(job["manifest"]) if inputs else [], strict=True)


def checked_path(root, dataset, config):
    if not RUN_ID.fullmatch(config) or (root / dataset).is_symlink():
        raise Conflict("Unsafe result path")
    directory = root / dataset / config
    if directory.parent.is_symlink() or directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise Conflict("Unsafe result path")
    return directory


def index_dependents(root, dataset, configs):
    """Include old runs even if their configs changed or disappeared."""
    parent = (root / dataset).absolute()
    children = defaultdict(set)
    if not parent.is_dir() or parent.is_symlink():
        return {}
    for folder in parent.iterdir():
        if folder.is_symlink() or not folder.is_dir() or folder.name.startswith("."):
            continue
        for run in folder.iterdir():
            key = f"{folder.name}/{run.name}"
            if not RUN_ID.fullmatch(key) or run.is_symlink() or not run.is_dir():
                continue
            names = owners(run)
            index = run / "index"
            if not names and not index.exists() and not index.is_symlink():
                names = bases(configs.get(run.name, {}).get("base"))
            for base in names:
                children[base if "/" in base else f"{folder.name}/{base}"].add(key)
            if index.is_symlink():
                try:
                    target = Path(os.path.abspath(run / index.readlink()))
                except FileNotFoundError:
                    continue
                if target.parent.parent.parent == parent and target.name == "index":
                    children[str(target.parent.relative_to(parent))].add(key)
    result = {}
    for base in children:
        seen = {base}
        pending = list(children[base])
        while pending:
            name = pending.pop()
            if name not in seen:
                seen.add(name)
                pending.extend(children.get(name, ()))
        result[base] = sorted(seen - {base})
    return result


def has_outputs(directory):
    return any((directory / name).exists() or (directory / name).is_symlink()
               for name in ("answers", "evals", "requests/infer", "requests/evaluate", "infer_ttft.json"))


def remove(path):
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def delete_results(directory: Path, scope):
    if not directory.is_dir():
        raise Conflict("No results to delete on the VPS")
    if scope == "all":
        remove(directory)
        return
    if (directory / "requests").is_symlink():
        raise Conflict("The requests directory must not be a symlink")
    remove(directory / "evals")
    remove(directory / "requests/evaluate")
    remove(directory / "dashboard_summary.json")
    if scope == "infer":
        remove(directory / "answers")
        remove(directory / "requests/infer")
        remove(directory / "infer_ttft.json")


def result_complete(ready, *, index_only, infer_only):
    if index_only:
        return ready[0]
    if infer_only:
        return ready[1]
    return all(ready)


def next_stage(ready, index_only=False, *, infer_only=False):
    index, answers, evaluation = ready
    if not index:
        return "index"
    if index_only:
        return None
    if not answers:
        return "infer"
    return None if evaluation or infer_only else "evaluate"
