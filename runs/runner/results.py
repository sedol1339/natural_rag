"""Operations on the canonical result directory on the VPS."""
from collections import defaultdict
import os
from pathlib import Path
import shutil

from natural_rag_evals.index_sources import manifest_path, owners


class Conflict(Exception):
    pass


def flags(path, *, own=False):
    try:
        names = owners(path)
        if own and (names or (path / "index").is_symlink()):
            sources = []
        else:
            sources = [path.parent / name for name in names] or [path]
    except (OSError, ValueError):
        sources = []
    ready = bool(sources) and all((run / "index/.done").is_file() for run in sources)
    return [ready, (path / "answers/.done").is_file(), (path / "evals/.done").is_file()]


def input_ready(path):
    index = path / "index"
    return (not path.is_symlink() and not index.is_symlink()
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
    directory = root / dataset / config
    if directory.parent.is_symlink() or directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise Conflict("Небезопасный путь к результату")
    return directory


def index_dependents(root, dataset, configs):
    """Include old runs even if their configs changed or disappeared."""
    parent = (root / dataset).absolute()
    children = defaultdict(set)
    if not parent.is_dir() or parent.is_symlink():
        return {}
    for run in parent.iterdir():
        if run.is_symlink() or not run.is_dir() or run.name.startswith("."):
            continue
        names = owners(run)
        if not names and not (run / "index").exists():
            names = bases(configs.get(run.name, {}).get("base"))
        for base in names:
            children[base].add(run.name)
        index = run / "index"
        if index.is_symlink():
            # Keep the immediate target, including dangling links and chains.
            try:
                target = Path(os.path.abspath(run / index.readlink()))
            except FileNotFoundError:
                continue  # Concurrent removal while rendering the dashboard.
            if target.parent.parent == parent and target.name == "index":
                children[target.parent.name].add(run.name)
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
        raise Conflict("На VPS нет результата для удаления")
    if scope == "all":
        remove(directory)
        return
    if (directory / "requests").is_symlink():
        raise Conflict("Каталог requests не должен быть ссылкой")
    remove(directory / "evals")
    remove(directory / "requests/evaluate")
    remove(directory / "dashboard_summary.json")
    if scope == "infer":
        remove(directory / "answers")
        remove(directory / "requests/infer")
        remove(directory / "infer_ttft.json")


def next_stage(ready, index_only=False):
    index, answers, evaluation = ready
    if not index:
        return "index"
    if index_only:
        return None
    if not answers:
        return "infer"
    return None if evaluation else "evaluate"
