"""Experiment model choices shared by Bash, the runner and the dashboard."""
import argparse
from pathlib import Path
import re

import yaml

from natural_rag.index_sources import PRESET_NAME

ROLES = ("INDEXING_LLM", "INDEXING_HEAVY_LLM", "INFERENCE_LLM", "EMBEDDER", "RERANKER")
INDEX_ROLES = frozenset({"INDEXING_LLM", "INDEXING_HEAVY_LLM", "EMBEDDER"})

PRESETS_PATH = Path(__file__).resolve().parents[1] / "engines/model_presets.yaml"


def load_presets(path: Path) -> dict[str, dict[str, str]]:
    catalog = yaml.safe_load(path.read_text(encoding="utf-8"))
    defaults = catalog.get("_default") if isinstance(catalog, dict) else None
    if not isinstance(defaults, dict) or defaults.keys() != set(ROLES):
        raise ValueError(f"Expected all five model roles in _default in {path}")
    if len(catalog) == 1:
        raise ValueError(f"Expected at least one named preset in {path}")
    for name, models in catalog.items():
        if not isinstance(name, str) or not re.fullmatch(PRESET_NAME, name) or name == "None":
            raise ValueError(f"Invalid model preset name in {path}: {name!r}")
        if not isinstance(models, dict) or models.keys() - set(ROLES):
            raise ValueError(f"Invalid model roles for {name} in {path}")
        for role, model in models.items():
            if not isinstance(model, str) or not model.strip() or len(model.splitlines()) != 1:
                raise ValueError(f"Invalid {role} for {name} in {path}")
    return {name: defaults | overrides for name, overrides in catalog.items() if name != "_default"}


MODEL_PRESETS = load_presets(PRESETS_PATH)
RUN_PRESETS = (*MODEL_PRESETS, "None")


def config_roles(script: str) -> frozenset[str]:
    """Read literal USE_<role>=0/1 declarations without executing engine code."""
    flags = {}
    for line in script.splitlines():
        if not re.match(r"^\s*USE_\w+\s*=", line):
            continue
        if line.startswith("USE_INDEX="):
            continue  # Array of index mounts, parsed separately by the runner.
        match = re.fullmatch(r"USE_(\w+)=([01])\s*(?:#.*)?", line)
        if not match or match[1] not in ROLES or match[1] in flags:
            raise ValueError(f"Invalid or duplicate model flag: {line}")
        flags[match[1]] = match[2] == "1"
    return frozenset(role for role, enabled in flags.items() if enabled)


def models_for(preset: str, roles: frozenset[str]) -> dict[str, str]:
    """Partial presets are valid when all requested roles are defined."""
    if preset not in MODEL_PRESETS:
        raise ValueError(f"Unknown model preset: {preset}")
    models = MODEL_PRESETS[preset]
    missing = roles.difference(role for role in ROLES if models.get(role))
    if missing:
        raise ValueError(f"{preset} lacks required models: {', '.join(sorted(missing))}")
    return {role: models[role] for role in ROLES if role in roles}


def config_models(name: str, preset: str, roles: frozenset[str]) -> dict[str, str]:
    if name == "reference_answer":
        if preset != "None" or roles:
            raise ValueError("reference_answer requires the None preset and no model roles")
        return {}
    return models_for(preset, roles)


def compatible_index_presets(preset: str, owner_roles: frozenset[str]) -> list[str]:
    """Prefer the requested preset, then compatible owners in catalog order.

    Pass the roles of the index builder, including any build dependencies.
    Only models contributing to the stored index affect reuse.
    """
    if preset == "None" and not owner_roles:
        return [preset]
    required = models_for(preset, owner_roles & INDEX_ROLES)
    return [preset] + [
        name for name, models in MODEL_PRESETS.items()
        if name != preset and required.items() <= models.items()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Resolve model variables for a Bash config")
    parser.add_argument("preset")
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        roles = config_roles(args.config.read_text())
        models = config_models(args.config.stem, args.preset, roles)
    except (OSError, ValueError) as error:
        parser.error(f"{args.config}: {error}")
    for role in ROLES:
        print(f"{role}={models.get(role, '')}")


if __name__ == "__main__":
    main()
