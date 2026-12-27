"""One-time migration of flat result trees. Run python -m runs.migrate_presets generated/bl [--apply]."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from natural_rag.index_sources import manifest_path, owners
from natural_rag.model_presets import MODEL_PRESETS

PREFIXES = {
    "agent_gpt_6_3_astra_": ("Astra 6.3", "agent_"),
    "agent_gpt_6_2_sol_": ("Sol 6.2", "agent_"),
    "agent_deepseek_4.1_": ("DeepSeek 4.1 Flash", "agent_"),
    "agent_qwen3_5_9b_": ("Qwen 3.5 9B", "agent_"),
    "agent_qwen4_": ("Qwen 4 35B", "agent_"),
    "longcontext_qwen4_": ("Qwen 4 35B", "longcontext_"),
    "longcontext_subq_": ("SubQ Savant 1.5", "longcontext_"),
}
NOCORPUS = {
    "claude_opus_5_5": "Claude Opus 5.5",
    "claude_opus_5_6": "Claude Opus 5.6",
    "gpt_6_2_sol": "Sol 6.2",
    "gpt_6_3_astra": "Astra 6.3",
    "gpt_6_luna": "Luna 6",
    "gemini_4_carbon": "Gemini 4 Carbon",
    "kimi_k3_1_pro": "Kimi K3.1 Pro",
}


def pipeline_name(legacy):
    parts = legacy.split("_")
    if parts[:2] == ["dense", "512"]:
        parts.pop(1)
    if parts[0] == "agent":
        for tool in ("bash", "grep", "python"):
            if tool in parts:
                parts.remove(tool)
                parts[0] += tool[0].upper()
                break
    return " ".join(parts).replace("rocsub", "roc+").replace("comb", "dense+")


def destination(name):
    if name == "reference_answer":
        return Path("None", name)
    if name in {"reference_answer_JudgeAstra", "reference_answer_judgeAstra"}:
        return Path("None", "reference_answer judgeAstra")
    if name.startswith("nocorpus_"):
        return Path(NOCORPUS[name.removeprefix("nocorpus_")], "nocorpus")
    for prefix, (preset, replacement) in PREFIXES.items():
        if name.startswith(prefix):
            return Path(preset, pipeline_name(replacement + name.removeprefix(prefix)))
    return Path("Qwen 3.6 35B", pipeline_name(name))


def plan(dataset):
    if dataset.is_symlink():
        raise ValueError(f"Expected a local dataset directory: {dataset}")
    configs = {f.stem for f in Path("engines").glob("*/configs/*.sh")}
    configs.update({"nano graphrag global", "reference_answer"})
    moves = {}
    edits = {}
    for run in sorted(dataset.iterdir()):
        if run.name == ".runner-incoming":
            continue
        target = dataset / destination(run.name)
        config = target.name.split(" judge")[0]
        if (run.is_symlink() or not run.is_dir() or config not in configs
                or target.parent.name not in {*MODEL_PRESETS, "None"}
                or target in moves.values() or os.path.lexists(target.parent)):
            raise ValueError(f"Unexpected run or conflicting destination: {run} -> {target}")
        moves[run] = target

    for run in moves:
        for folder, dirs, files in run.walk(on_error=raise_error):
            for entry in dirs + files:
                if os.path.islink(os.path.join(folder, entry)):
                    raise ValueError(f"Cannot move symlink safely: {folder / entry}")
        names = owners(run)
        ids = {}
        for name in names:
            source = dataset / name
            if source not in moves or owners(source):
                raise ValueError(f"Missing or indirect index: {source}")
            ids[name] = json.loads(manifest_path(source).read_bytes())["index_id"]
        qualified = {n: str(moves[dataset / n].relative_to(dataset)) for n in names}
        if names:
            edits[run / "use_index.txt"] = "".join(f"{qualified[n]}\n" for n in names)
        answers = run / "answers/run.json"
        if answers.exists():
            data = json.loads(answers.read_bytes())
            for record in (data, data.get("targeted_refresh", {})):
                if not record.get("index_sources"):
                    continue
                updated = {}
                for name, value in record["index_sources"].items():
                    if name == "lightrag":
                        name = "lightrag_hybrid"
                    if name not in ids or ids[name] != value or qualified[name] in updated:
                        raise ValueError(f"Unexpected index {name} in {answers}")
                    updated[qualified[name]] = value
                record["index_sources"] = updated
                edits[answers] = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    return moves, edits


def raise_error(error):
    raise error


def replace(path, content):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(content)
            f.flush()
            os.fchmod(f.fileno(), path.stat().st_mode & 0o777)
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def apply(moves, edits):
    moved = {}
    originals = {}
    created = []
    try:
        for folder in sorted({p.parent for p in moves.values()}):
            folder.mkdir()
            created.append(folder)
        for old, new in moves.items():
            old.rename(new)
            moved[old] = new
        for path, content in edits.items():
            run = next(p for p in moves if path.is_relative_to(p))
            dest = moves[run] / path.relative_to(run)
            originals[dest] = dest.read_bytes()
            replace(dest, content.encode())
            if dest.read_text() != content:
                raise ValueError(f"Failed to verify {dest}")
    except BaseException:
        for path, original in originals.items():
            replace(path, original)
        for old, new in moved.items():
            new.rename(old)
        for folder in created:
            folder.rmdir()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, nargs="+")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    moves, edits = {}, {}
    for dataset in args.datasets:
        print(f"Checking {dataset}", flush=True)
        paths, changes = plan(dataset)
        moves.update(paths)
        edits.update(changes)
    print(f"{len(moves)} runs, {len(edits)} metadata files", flush=True)
    if args.apply:
        apply(moves, edits)
        print("Migration complete")
