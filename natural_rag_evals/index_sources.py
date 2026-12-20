"""Direct index owners within one dataset, in mount order."""
from pathlib import Path
import re


def owners(run: Path) -> list[str]:
    path = run / "use_index.txt"
    if path.is_symlink():
        raise ValueError(f"Unexpected symlink: {path}")
    try:
        names = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    if not names or len(set(names)) != len(names) or any(
        not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", name) or name == run.name
        or (run.parent / name).is_symlink() for name in names
    ):
        raise ValueError(f"Invalid index owners in {path}")
    return names


def manifest_path(run: Path) -> Path:
    index = run / "index"
    path = index / "manifest.json"
    return path if path.is_file() else index / "index/manifest.json"
