"""One-time migration of flat result trees. Run python -m runs.migrate_presets generated/bl [--apply]."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from natural_rag.index_sources import manifest_path, owners
from natural_rag.model_presets import MODEL_PRESETS

PREFIXES = {
    "agent_gpt_6_3_astra_": ("Astra6.3_preset", "agent_"),
    "agent_gpt_6_2_sol_": ("Sol6.2_preset", "agent_"),
    "agent_deepseek_4.1_": ("DeepSeek4.1Flash_preset", "agent_"),
    "agent_qwen3_5_9b_": ("Qwen3.5_9B_preset", "agent_"),
    "agent_qwen4_": ("Qwen4_35B_preset", "agent_"),
    "longcontext_qwen4_": ("Qwen4_35B_preset", "longcontext_"),
    "longcontext_subq_": ("SubQSavant1.5_preset", "longcontext_"),
}
NOCORPUS = {
    "claude_opus_5_5": "ClaudeOpus5.5_preset",
    "claude_opus_5_6": "ClaudeOpus5.6_preset",
    "gpt_6_2_sol": "Sol6.2_preset",
    "gpt_6_3_astra": "Astra6.3_preset",
    "gpt_6_luna": "Luna6_preset",
    "gemini_4_carbon": "Gemini4Carbon_preset",
    "kimi_k3_1_pro": "KimiK3.1Pro_preset",
}


def destination(name):
    if name in {"oracle", "oracle_JudgeAstra", "oracle_judgeAstra"}:
        return Path("None", name.replace("_Judge", "_judge"))
    if name.startswith("nocorpus_"):
        return Path(NOCORPUS[name.removeprefix("nocorpus_")], "nocorpus")
    for prefix, (preset, replacement) in PREFIXES.items():
        if name.startswith(prefix):
            return Path(preset, replacement + name.removeprefix(prefix))
    return Path("Qwen3.6_35B_preset", name)


def plan(dataset):
    if dataset.is_symlink():
        raise ValueError(f"Expected a local dataset directory: {dataset}")
    configs = {f.stem for f in Path("engines").glob("*/configs/*.sh")}
    configs.update({"nano_graphrag_global", "oracle", "oracle_judgeAstra"})
    moves = {}
    edits = {}
    for run in sorted(dataset.iterdir()):
        if run.name == ".runner-incoming":
            continue
        target = dataset / destination(run.name)
        config = target.name.split("_judge")[0]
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
