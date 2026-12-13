"""Cheap repository self-check: no GPU, no LLM calls, seconds to run.

Checks:

1. Every benchmark from ``natural_rag.benchmarks`` loads through
   ``RAGDataset.load_from_dir`` (documents/questions counted and cross-checked
   against the registry). Benchmarks marked ``in_repo=False``
   are checked only when their directory exists.
2. Python sources under ``natural_rag``, ``natural_rag_evals``, ``engines``, ``cascade``,
   ``scripts`` and ``examples`` parse recursively.
3. Every ``.sh`` and ``.sbatch`` file under ``engines``, ``cascade`` and ``examples``
   passes a recursive ``bash -n`` syntax check.
4. Local AGENTS/README links and literal repository paths in documented shell
   commands and shell examples exist.

Usage::

    python scripts/validate_repo.py                 # всё
    python scripts/validate_repo.py --skip-loaders  # статические проверки
    python scripts/validate_repo.py --dataset bl_tiny
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from natural_rag.benchmarks import BENCHMARKS  # noqa: E402

PY_DIRS = ["natural_rag", "natural_rag_evals", "engines", "cascade", "scripts", "examples"]
SH_DIRS = ["engines", "cascade", "examples"]
README_DIRS = ["natural_rag_evals", "engines", "cascade", "examples"]
MARKDOWN_LINK = re.compile(r"\]\(([^\s()]+)\)")
EXAMPLE_PATH = re.compile(
    r"(?<![\w/.$*-])(?:\./)?(?:"
    + "|".join(PY_DIRS + ["tests/fixtures"])
    + r")/[\w./-]+(?=$|[\s\"'\x60:;,})])"
)


def check_benchmarks(only: str | None) -> list[tuple[str, bool, str]]:
    from natural_rag.dataset import RAGDataset

    results: list[tuple[str, bool, str]] = []
    for name, bench in BENCHMARKS.items():
        if only and name != only:
            continue
        path = PROJECT_ROOT / bench.path
        if not path.exists():
            if bench.in_repo:
                results.append((name, False, f"missing: {bench.path}"))
            else:
                results.append((name, True, f"optional dataset not installed: {bench.path}"))
            continue
        try:
            dataset = RAGDataset.load_from_dir(path)
        except Exception as exc:  # noqa: BLE001 - report, don't crash
            results.append((name, False, f"load failed: {type(exc).__name__}: {exc}"))
            continue
        n_docs = len(dataset.documents)
        n_questions = len(dataset.questions)
        msg = f"OK: {n_docs} docs, {n_questions} questions"
        if bench.in_repo and (n_docs, n_questions) != (bench.docs, bench.questions):
            msg += (
                f" [REGISTRY MISMATCH: expected {bench.docs} docs,"
                f" {bench.questions} questions — update natural_rag/benchmarks.py]"
            )
            results.append((name, False, msg))
            continue
        results.append((name, True, msg))
    return results


def source_paths(roots: list[str], suffix: str | tuple[str, ...]) -> Iterator[Path]:
    for root in roots:
        for directory, subdirectories, files in (PROJECT_ROOT / root).walk():
            subdirectories[:] = sorted(
                name for name in subdirectories
                if not name.startswith(".") and name != "__pycache__"
                and not (directory / name / "pyvenv.cfg").is_file()
            )
            yield from (directory / name for name in sorted(files) if name.endswith(suffix))


def check_python_compiles() -> list[tuple[str, bool, str]]:
    import ast

    results: list[tuple[str, bool, str]] = []
    for py_file in source_paths(PY_DIRS, ".py"):
        try:
            ast.parse(py_file.read_bytes(), filename=str(py_file))
        except SyntaxError as exc:
            results.append((str(py_file.relative_to(PROJECT_ROOT)), False, str(exc)))
        else:
            results.append((str(py_file.relative_to(PROJECT_ROOT)), True, "syntax OK"))
    return results


def check_shell_syntax() -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []
    bash = shutil.which("bash")
    if bash is None:
        return [("bash", False, "bash not found — shell scripts not checked")]
    for sh_file in source_paths(SH_DIRS, (".sh", ".sbatch")):
        proc = subprocess.run(
            [bash, "-n", str(sh_file)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        rel = str(sh_file.relative_to(PROJECT_ROOT))
        if proc.returncode == 0:
            results.append((rel, True, "syntax OK"))
        else:
            results.append((rel, False, proc.stderr.strip()[:300]))
    return results


def check_documentation_paths() -> list[tuple[str, bool, str]]:
    """Check literal inputs, leaving generated and external data to runtime."""
    readmes = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "AGENTS.md",
        *source_paths(README_DIRS, "README.md"),
    ]
    examples = source_paths(["examples"], ".sh")
    results: list[tuple[str, bool, str]] = []
    for path in [*readmes, *examples]:
        markdown = path.suffix == ".md"
        shell = not markdown
        missing: list[tuple[str, bool, str]] = []
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if markdown and line.startswith("```"):
                shell = line.strip() in {"```bash", "```sh", "```shell"}
                continue
            targets = []
            if markdown and not shell:
                for link in MARKDOWN_LINK.findall(line):
                    target = link.split("#", 1)[0]
                    if target and ":" not in target and not target.startswith("/"):
                        targets.append(path.parent / target)
            if shell and not line.lstrip().startswith("#"):
                for match in EXAMPLE_PATH.findall(line):
                    target = Path(match)
                    if any(part.startswith(".") for part in target.parts):
                        continue
                    targets.append(PROJECT_ROOT / target)
            for target in targets:
                if not target.exists():
                    missing.append((
                        f"{path.relative_to(PROJECT_ROOT)}:{number}",
                        False,
                        f"missing path: {target.relative_to(PROJECT_ROOT)}",
                    ))
        results.extend(missing or [(str(path.relative_to(PROJECT_ROOT)), True, "paths OK")])
    return results


def report(title: str, results: list[tuple[str, bool, str]]) -> bool:
    print(f"\n=== {title} ===")
    ok = True
    for name, passed, message in results:
        status = "PASS" if passed else "FAIL"
        if not passed:
            ok = False
        print(f"  [{status}] {name}: {message}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-loaders", action="store_true",
                        help="Skip dataset loading (static checks only).")
    parser.add_argument("--dataset", default=None,
                        help="Check a single benchmark by name.")
    parser.add_argument("--skip-shell", action="store_true",
                        help="Skip bash -n checks (e.g. on hosts without bash).")
    args = parser.parse_args()

    all_ok = True
    if not args.skip_loaders:
        all_ok &= report("Benchmark loaders", check_benchmarks(args.dataset))
    all_ok &= report("Python compile", check_python_compiles())
    if not args.skip_shell:
        all_ok &= report("Shell syntax", check_shell_syntax())
    all_ok &= report("Documentation and example paths", check_documentation_paths())

    print("\nRESULT:", "OK" if all_ok else "FAILURES DETECTED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
