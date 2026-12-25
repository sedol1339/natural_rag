"""Experiment model choices shared by Bash, the runner and the dashboard."""
import argparse
from pathlib import Path
import re

ROLES = ("INDEXING_LLM", "INDEXING_HEAVY_LLM", "INFERENCE_LLM", "EMBEDDER", "RERANKER")
INDEX_ROLES = frozenset({"INDEXING_LLM", "INDEXING_HEAVY_LLM", "EMBEDDER"})


def _preset(inference: str, indexing: str = "Qwen3.6-35B-A3B") -> dict[str, str]:
    return {
        "INDEXING_LLM": indexing,
        "INDEXING_HEAVY_LLM": "moonshotai/kimi-k3",
        "INFERENCE_LLM": inference,
        "EMBEDDER": "gte-multilingual-base",
        "RERANKER": "Qwen3-Reranker-0.6B",
    }


# These are API model IDs. The engine selects serving options such as thinking.
MODEL_PRESETS = {
    "Qwen3.6_35B_preset": _preset("Qwen3.6-35B-A3B"),
    "Qwen4_35B_preset": _preset("Qwen4-35B-A3B", indexing="Qwen4-35B-A3B"),
    "Astra6.3_preset": _preset("openai/gpt-6.3-astra"),
    "Sol6.2_preset": _preset("openai/gpt-6.2-sol"),
    "Luna6_preset": _preset("openai/gpt-6-luna"),
    "ClaudeOpus5.5_preset": _preset("anthropic/claude-opus-5.5"),
    "ClaudeOpus5.6_preset": _preset("anthropic/claude-opus-5.6"),
    "Gemini4Carbon_preset": _preset("google/gemini-4-carbon"),
    "KimiK3.1Pro_preset": _preset("moonshotai/kimi-k3.1-pro"),
    "DeepSeek4.1Flash_preset": _preset("deepseek/deepseek-v4.1-flash-1017"),
    "Qwen3.5_9B_preset": _preset("qwen/qwen3.5-9b"),
    "SubQSavant1.5_preset": _preset("subquadratic/subq-savant-1.5"),
}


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


def compatible_index_presets(preset: str, owner_roles: frozenset[str]) -> list[str]:
    """Prefer the requested preset, then compatible owners in catalog order.

    Pass the roles of the index builder, including any build dependencies.
    Only models contributing to the stored index affect reuse.
    """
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
        models = models_for(args.preset, roles)
    except (OSError, ValueError) as error:
        parser.error(f"{args.config}: {error}")
    for role in ROLES:
        print(f"{role}={models.get(role, '')}")


if __name__ == "__main__":
    main()
