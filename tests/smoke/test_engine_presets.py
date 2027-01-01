"""Check engine arguments and model registrations without starting containers."""
from pathlib import Path
import subprocess
import unittest

from natural_rag.model_presets import MODEL_PRESETS, ROLES, config_roles, config_models
from natural_rag.serve_models.presets import PRESETS


ROOT = Path(__file__).resolve().parents[2]
CONFIGS = sorted(ROOT.glob("engines/*/configs/*.sh"))
SCRIPT = """
source runs/common.sh
source "$1"
[[ $CONFIG_NAME == "$2" ]]
WIKONTIC_QDRANT_URL=http://mock
prepare_rest_api() { :; }
serve_models() { echo "serve $*"; }
start_engine() { echo "engine $*"; }
INDEX_MODE=own
if [[ -v USE_INDEX ]]; then INDEX_MODE=shared; fi
if [[ -v REPLACE_INDEX ]]; then INDEX_MODE=replace; fi
run_rest_api index
if [[ ${INDEX_ONLY:-0} != 1 ]]; then
  echo '---'
  if [[ $INDEX_MODE == replace ]]; then INDEX_MODE=own; fi
  run_rest_api infer
fi
"""


class EnginePresetsTest(unittest.TestCase):
    def test_reserved_preset(self):
        with self.assertRaises(ValueError):
            config_models("reference_answer", "Qwen 3.6 35B", frozenset())
        with self.assertRaises(ValueError):
            config_models("nocorpus", "None", frozenset({"INFERENCE_LLM"}))

    def test_engine_commands(self):
        for path in CONFIGS:
            source = path.read_text()
            roles = config_roles(source)
            for role in ROLES:
                self.assertIn(f"USE_{role}=", source, path)
            if path.stem == "reference_answer":
                presets = ["None"]
            elif path.stem in {"bl question router", "bl evidence router"}:
                presets = ["Qwen 3.5 4B"]
            else:
                presets = MODEL_PRESETS
            for preset in presets:
                with self.subTest(config=path.stem, preset=preset):
                    models = config_models(path.stem, preset, roles)
                    result = subprocess.run(
                        ["bash", "-euc", SCRIPT, "bash", str(path), path.stem],
                        cwd=ROOT, capture_output=True, text=True,
                        env={"HOME": "/tmp", "DATASET_NAME": "bl_tiny", **models},
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    build, _, infer = result.stdout.partition("---\n")
                    for line in result.stdout.splitlines():
                        if line.startswith("serve vllm "):
                            self.assertIn(("vllm", line.split()[2]), PRESETS)
                    if "INFERENCE_LLM" in roles:
                        self.assertIn(models["INFERENCE_LLM"], infer.split())
                        if "/" in models["INFERENCE_LLM"]:
                            self.assertIn("serve openrouter " + models["INFERENCE_LLM"], infer)
                    elif path.stem == "reference_answer":
                        self.assertEqual(infer.strip(), "engine --answer-input reference_answer")
                        self.assertNotIn("serve ", build)
                    else:
                        self.assertFalse(infer)
                    if "INDEXING_LLM" in roles and ("USE_INDEX=" not in source or "RESTART_FOR_INFERENCE=1" in source):
                        self.assertIn(models["INDEXING_LLM"], build.split())
                    if "RESTART_FOR_INFERENCE=1" in source and "/" in models["INFERENCE_LLM"]:
                        self.assertNotIn(models["INFERENCE_LLM"], build.split())
                        self.assertNotIn(models["INDEXING_LLM"], infer.split())
                    if path.stem in ("roc", "roc+", "llms"):
                        self.assertIn(models["INDEXING_HEAVY_LLM"], build.split())
                    if "RERANKER" in roles:
                        self.assertIn(models["RERANKER"], infer.split())
                    if "EMBEDDER" in roles:
                        self.assertIn(f'serve vllm {models["EMBEDDER"]}-FP16', infer if infer else build)
                    if path.stem == "nocorpus":
                        self.assertIn("--max-completion-tokens 8192", infer)
                    if path.stem == "bl evidence router":
                        self.assertIn("serve vllm Qwen3.5-4B-BF16\n", infer)
                        self.assertIn("--top-k 20 --merge-overlap-from /plain --merge-doc-max-tokens 6500 --route-evidence", infer)
                    if path.stem in ("agentB llms", "agentB llms ND"):
                        self.assertIn("--max-completion-tokens 4096", infer)

    def test_merged_configs(self):
        names = {path.stem for path in CONFIGS}
        self.assertEqual(len(names), len(CONFIGS))
        self.assertEqual({name for name in names if name.startswith("nocorpus")}, {"nocorpus"})
        self.assertTrue({"longcontext pre", "longcontext post", "agentB llms"} <= names)
        for name in names:
            self.assertNotRegex(name, "qwen|gpt_|deepseek|subq_")

    def test_qwen4_tools_without_thinking(self):
        args = PRESETS["vllm", "Qwen4-35B-A3B-FP8-tools"].args()
        self.assertIn("--enable-auto-tool-choice", args)
        self.assertIn('"enable_thinking":false', args[args.index("--default-chat-template-kwargs") + 1])

    def test_gpt_oss_harmony_tool_calls(self):
        args = PRESETS["vllm", "gpt-oss-20b-MXFP4"].args()
        self.assertIn("--enable-auto-tool-choice", args)
        self.assertEqual(args[args.index("--tool-call-parser") + 1], "openai")
