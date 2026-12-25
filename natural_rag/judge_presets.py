"""Judge models and evaluation classes for saved answers."""
from dataclasses import dataclass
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

    def resolve_class(self, dataset: RAGDataset) -> type[RAGAnswerAndEvals]:
        if self.eval_class == "default_for_dataset":
            return dataset.eval_class
        return EVAL_CLASSES[self.eval_class]


def load_presets(path: Path) -> dict[str, JudgePreset]:
    catalog = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(catalog, dict) or not catalog:
        raise ValueError(f"Expected judge presets in {path}")
    presets = {}
    for name, fields in catalog.items():
        if not isinstance(name, str) or not re.fullmatch(NAME, name):
            raise ValueError(f"Invalid judge preset name in {path}: {name!r}")
        if not isinstance(fields, dict) or fields.keys() != {"llm", "eval_class"}:
            raise ValueError(f"Expected llm and eval_class for {name} in {path}")
        preset = JudgePreset(**fields)
        if not isinstance(preset.llm, str) or not re.fullmatch(r"\S+", preset.llm):
            raise ValueError(f"Invalid llm for {name} in {path}")
        if not isinstance(preset.eval_class, str) or (
            preset.eval_class != "default_for_dataset" and preset.eval_class not in EVAL_CLASSES
        ):
            raise ValueError(f"Invalid eval_class for {name} in {path}")
        presets[name] = preset
    return presets


JUDGE_PRESETS = load_presets(PRESETS_PATH)
