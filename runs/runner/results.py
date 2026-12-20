"""Operations on the canonical result directory on the VPS."""
from pathlib import Path
import shutil


class Conflict(Exception):
    pass


def flags(path):
    return [(path / sub / ".done").is_file() for sub in ("index", "answers", "evals")]


def checked_path(root, dataset, config):
    directory = root / dataset / config
    if directory.parent.is_symlink() or directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise Conflict("Небезопасный путь к результату")
    return directory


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
    if scope == "infer":
        remove(directory / "answers")
        remove(directory / "requests/infer")
        remove(directory / "infer_ttft.json")


def next_stage(directory):
    index, answers, evaluation = flags(directory)
    if not index:
        return "index"
    if not answers:
        return "infer"
    return None if evaluation else "evaluate"
