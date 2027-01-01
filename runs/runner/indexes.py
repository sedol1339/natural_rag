"""Discover configs and select direct index owners for both local and queued runs."""
from graphlib import TopologicalSorter
import os
from pathlib import Path
import re
import shlex
import sys

from natural_rag.index_sources import NAME, RUN_ID, owners
from natural_rag.model_presets import compatible_index_presets, config_models, config_roles
from .results import bases, input_ready

COMPONENT = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*")


def read_catalog(root):
    configs = {}
    for path in sorted((root / "engines").glob("*/configs/*.sh")):
        name, engine = path.stem, path.parents[1].name
        if not re.fullmatch(NAME, name) or not COMPONENT.fullmatch(engine) or name in configs:
            raise ValueError(f"Invalid or duplicate config {path}")
        script = path.read_text()
        match = re.search(r"^USE_INDEX=\(([^)]*)\)$", script, re.M)
        pairs = shlex.split(match[1]) if match else []
        names = [pair.partition(":")[0] for pair in pairs]
        paths = [pair.partition(":")[2] for pair in pairs]
        index_only = bool(re.search(r"^INDEX_ONLY=1$", script, re.M))
        infer_only = re.findall(r"^[ \t]*INFER_ONLY=(.*)$", script, re.M)
        if infer_only and (infer_only != ["1"] or index_only):
            raise ValueError(f"Invalid INFER_ONLY in {path}")
        replace = re.findall(r"^[ \t]*REPLACE_INDEX=(.*)$", script, re.M)
        if replace and (replace != ["1"] or not pairs
                        or any(p == "/output" or p.startswith("/output/") for p in paths)):
            raise ValueError(f"Invalid REPLACE_INDEX in {path}")
        if (("USE_INDEX=" in script and not pairs) or len(re.findall(r"^[ \t]*USE_INDEX=", script, re.M)) > 1
                or len(set(names)) != len(names)
                or len(set(paths)) != len(paths) or "/work" in paths
                or (index_only and pairs and not replace) or any(not re.fullmatch(
                    rf"{NAME}:(?:/{COMPONENT.pattern})+", pair)
                    for pair in pairs)):
            raise ValueError(f"Invalid USE_INDEX in {path}")
        inputs = ",".join(names) or None
        configs[name] = dict(engine=engine, roles=config_roles(script), base=None if replace else inputs,
                             build_base=inputs if replace else None, index_only=index_only,
                             infer_only=bool(infer_only))
    graph = TopologicalSorter()
    for name, info in configs.items():
        inputs = bases(info["base"] or info["build_base"])
        for owner in inputs:
            if owner not in configs or configs[owner]["base"]:
                raise ValueError(f"{name}: {owner} does not own an index")
        graph.add(name, *inputs)
    graph.prepare()  # Reject cycles between configs that both produce their own index.
    return configs


def resolve_config(root, configs, preset, name, *, pinned=None):
    """Return qualified owner IDs. The VPS pins its selection for remote execution."""
    info = configs[name].copy()
    config_models(name, preset, info.pop("roles"))
    run = root / preset / name
    saved = owners(run) if pinned is None else pinned

    def candidates(owner):
        for other in compatible_index_presets(preset, configs[owner]["roles"]):
            yield f"{other}/{owner}"

    def choose(owner):
        options = list(candidates(owner))
        for key in saved:
            if key in options and (pinned is not None or input_ready(root / key)):
                return key
        return next((key for key in options if input_ready(root / key)), options[0])

    # A config with its own index can also consume the same completed build
    # from another preset. A local index always remains independently owned.
    if not info["base"] and not (run / "index").exists():
        other = next((key for key in candidates(name)
                      if key in saved and (pinned is not None or input_ready(root / key))), None)
        if pinned is None and not other:
            other = next((key for key in candidates(name) if input_ready(root / key)), None)
        if other:
            info.update(base=other, build_base=None)
            return info
    for field in ("base", "build_base"):
        if info[field]:
            info[field] = ",".join(choose(owner) for owner in bases(info[field]))
    return info



def warm_dense_consumer(configs, name, inputs):
    """Match the pinned owners of a nonwriting Qwen4 Dense config."""
    info = configs[name]
    pins = bases(inputs)
    return (all(RUN_ID.fullmatch(owner) for owner in pins) and info["engine"] == "shared" and not info["index_only"] and not info["build_base"]
            and info["roles"] == {"INFERENCE_LLM", "EMBEDDER"}
            and info["base"] == ",".join(owner.partition("/")[2] for owner in pins))

def main():
    if sys.argv[1] == "--warm-dense":
        name, inputs = sys.argv[2:]
        sys.exit(0 if warm_dense_consumer(read_catalog(Path.cwd()), name, inputs) else 1)
    dataset, preset, name = sys.argv[1:]
    pinned = os.getenv("RUNNER_INPUTS")
    if pinned is not None:
        pinned = [] if pinned == "-" else bases(pinned)
    configs = read_catalog(Path.cwd())
    info = resolve_config(Path("generated") / dataset, configs, preset, name, pinned=pinned)
    inputs = info["base"] or (info["build_base"] if os.getenv("RUNNER_START_AT") != "infer" else None)
    if pinned is not None and pinned != bases(inputs):
        raise ValueError(f"Unexpected index owners for {name}: {pinned}")
    print(info["engine"], inputs or "-")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Invalid index selection: {exc}")
