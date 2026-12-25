"""Judge models and evaluation classes for saved answers."""
from dataclasses import dataclass, fields as dataclass_fields
from pathlib import Path
import re

import yaml

from natural_rag.datasets.data import RAGAnswerAndEvals
from natural_rag.datasets.dataset import EVAL_CLASSES, RAGDataset
from natural_rag.index_sources import NAME

PRESETS_PATH = Path(__file__).resolve().parents[1] / "engines/judge_presets.yaml"


@dataclass(frozen=True)
class JudgePreset:
    llm: str
    eval_class: str
    reasoning: str | None
    display_name_short: str
    display_description: str

    def resolve_class(self, dataset: RAGDataset) -> type[RAGAnswerAndEvals]:
        if self.eval_class == "default_for_dataset":
            return dataset.eval_class
        return EVAL_CLASSES[self.eval_class]


def load_presets(path: Path) -> dict[str, JudgePreset]:
    catalog = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(catalog, dict) or not catalog:
        raise ValueError(f"Expected judge presets in {path}")
    expected = {field.name for field in dataclass_fields(JudgePreset)}
    presets = {}
    for name, fields in catalog.items():
        if not isinstance(name, str) or not re.fullmatch(NAME, name):
            raise ValueError(f"Invalid judge preset name in {path}: {name!r}")
        if not isinstance(fields, dict) or fields.keys() != expected:
            raise ValueError(f"Expected {sorted(expected)} for {name} in {path}")
        preset = JudgePreset(**fields)
        if not isinstance(preset.llm, str) or not re.fullmatch(r"\S+", preset.llm):
            raise ValueError(f"Invalid llm for {name} in {path}")
        if not isinstance(preset.eval_class, str) or (
            preset.eval_class != "default_for_dataset" and preset.eval_class not in EVAL_CLASSES
        ):
            raise ValueError(f"Invalid eval_class for {name} in {path}")
        if preset.reasoning is not None and (
            not isinstance(preset.reasoning, str) or not re.fullmatch(r"\S+", preset.reasoning)
        ):
            raise ValueError(f"Invalid reasoning for {name} in {path}")
        for key in ("display_name_short", "display_description"):
            if not isinstance(fields[key], str) or not fields[key].strip():
                raise ValueError(f"Invalid {key} for {name} in {path}")
        presets[name] = preset
    return presets


JUDGE_PRESETS = load_presets(PRESETS_PATH)


def default_judge() -> str:
    path = PRESETS_PATH.with_name("dashboard_metainfo.yaml")
    name = yaml.safe_load(path.read_text(encoding="utf-8"))["default_judge"]
    if name not in JUDGE_PRESETS:
        raise ValueError(f"Unknown default judge in {path}: {name!r}")
    return name


DEFAULT_JUDGE = default_judge()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Resolve a judge preset for the model proxy")
    parser.add_argument("preset", nargs="?", choices=JUDGE_PRESETS, default=DEFAULT_JUDGE)
    name = parser.parse_args().preset
    print(name)
    print(JUDGE_PRESETS[name].llm)
