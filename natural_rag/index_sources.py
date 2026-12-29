"""Direct index owners within one dataset, in mount order."""
from pathlib import Path
import re


NAME = r"[a-zA-Z0-9_][a-zA-Z0-9_.+-]*(?: +[a-zA-Z0-9_.+-]+)*"
PRESET_NAME = rf"(?:{NAME}|\(test\) {NAME} -> {NAME})"
RUN_ID = re.compile(f"{PRESET_NAME}/{NAME}")


def owner_path(run: Path, name: str) -> Path:
    # Historical result folders used sibling names without a preset.
    return (run.parent.parent if "/" in name else run.parent) / name


def owners(run: Path) -> list[str]:
    path = run / "use_index.txt"
    if path.is_symlink():
        raise ValueError(f"Unexpected symlink: {path}")
    try:
        names = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    if not names or len(set(names)) != len(names):
        raise ValueError(f"Invalid index owners in {path}")
    for name in names:
        if not (RUN_ID.fullmatch(name) or re.fullmatch(NAME, name)):
            raise ValueError(f"Invalid index owner in {path}")
        target = owner_path(run, name)
        if target == run or target.is_symlink() or target.parent.is_symlink():
            raise ValueError(f"Invalid index owner in {path}")
    return names


def manifest_path(run: Path) -> Path:
    index = run / "index"
    path = index / "manifest.json"
    return path if path.is_file() else index / "index/manifest.json"
