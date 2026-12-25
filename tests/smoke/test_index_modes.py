"""Exercise the actual Bash launcher with no Docker, model service or dataset."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[2]
INPUTS = "USE_INDEX=(plain:/index roc:/roc)"
DERIVED = INPUTS + "\nREPLACE_INDEX=1"

LAUNCH = r"""
configure_llm_proxy() { :; }
curl() { :; }
docker() {
  case $1 in
    create) echo "$@" >> containers ;;
    start) exec sleep 10 ;;
    stop) echo stop >> events ;;
  esac
}
python() {
  case ${3:-} in
    index)
      echo index >> events
      touch "$OUTPUT_DIR/index/.done" ;;
    infer)
      echo infer >> events
      printf '%s\n' "$@" > infer-args
      mkdir -p "$ANSWERS_DIR"
      touch "$ANSWERS_DIR/.done" ;;
  esac
}
run_rest_api() {
  prepare_rest_api mock || return
  start_engine --adapter dense
}
"""


class IndexModesTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("runs", "natural_rag"):
            (self.root / name).symlink_to(ROOT / name)
        self.config = self.root / "engines/test/configs/sample.sh"
        self.config.parent.mkdir(parents=True)
        self.dataset = self.root / "generated/bl_tiny/Qwen 3.6 35B"
        self.output = self.dataset / "sample"
        for name in ("plain", "roc"):
            self.config.with_name(name + ".sh").write_text("INDEX_ONLY=1\n")
            index = self.dataset / name / "index"
            index.mkdir(parents=True)
            (index / ".done").touch()
            (index / "manifest.json").write_text("{}")

    def launch(self, settings, *, start="index", checkpoint=False, error=None, preset="Qwen 3.6 35B", **env):
        self.config.write_text(f"CONFIG_NAME='{self.config.stem}'\n{settings}\n{LAUNCH}")
        result = subprocess.run(
            ["bash", "-c", 'python() { :; }; source runs/all_experiments.sh "$1" "$2" bl_tiny',
             "bash", self.config.stem, preset],
            cwd=self.root, capture_output=True, text=True, timeout=15,
            env={"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin", "HOME": str(self.root),
                 "RUNNER_START_AT": start, "RUNNER_INDEX_ONLY": str(int(checkpoint)), **env},
        )
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_spaces_and_plus_in_names_and_quoted_index_sources(self):
        self.config = self.config.with_name("test dense+.sh")
        self.config.with_name("plain.sh").rename(self.config.with_name("plain index+.sh"))
        (self.dataset / "plain").rename(self.dataset / "plain index+")
        self.launch('USE_INDEX=("plain index+:/index" roc:/roc)')
        sources = self.dataset / "test dense+/use_index.txt"
        self.assertEqual(sources.read_text().splitlines(),
                         [f"{self.dataset.name}/plain index+", f"{self.dataset.name}/roc"])
        self.assertIn("plain index+/index", (self.root / "containers").read_text())

    def test_build_then_reopen_without_inputs(self):
        self.launch(DERIVED)
        self.assertEqual((self.root / "events").read_text().splitlines(), ["index", "stop", "infer", "stop"])
        build, infer = (self.root / "containers").read_text().splitlines()
        self.assertIn('plain/index",dst=/index,readonly', build)
        self.assertIn('roc/index",dst=/roc,readonly', build)
        self.assertIn('sample/index",dst=/output ', build)
        self.assertIn("--index-dir /output", build)
        self.assertIn('sample/index",dst=/index ', infer)
        self.assertNotIn("readonly", infer)
        self.assertNotIn("/output", infer)
        self.assertFalse((self.output / "use_index.txt").exists())

    def test_checkpoint_and_resume_after_removing_inputs(self):
        self.launch(DERIVED, checkpoint=True)
        self.assertTrue((self.output / "index/.done").is_file())
        self.assertFalse((self.output / "answers").exists())
        for name in ("plain", "roc"):
            (self.dataset / name).rename(self.dataset / (name + "_removed"))
        self.launch(DERIVED, start="infer")
        self.assertEqual((self.root / "events").read_text().splitlines(), ["index", "stop", "infer", "stop"])
        self.launch(DERIVED, error="No completed index")

    def test_invalid_build_stops_before_docker(self):
        self.launch("REPLACE_INDEX=1", error="REPLACE_INDEX")
        self.launch(INPUTS + "\nREPLACE_INDEX=2", error="REPLACE_INDEX")
        self.launch(DERIVED.replace("/roc", "/output"), error="Invalid REPLACE_INDEX")
        (self.dataset / "roc/index/.done").unlink()
        self.launch(DERIVED, error="No completed index")
        self.assertFalse((self.root / "containers").exists())
        self.assertFalse(self.output.exists())

    def test_shared_checkpoint_and_ownership_guard(self):
        self.launch(INPUTS, checkpoint=True)
        self.assertEqual((self.output / "use_index.txt").read_text(), "Qwen 3.6 35B/plain\nQwen 3.6 35B/roc\n")
        self.launch(DERIVED, error="belongs to another config")
        self.assertFalse((self.root / "containers").exists())
        self.launch(INPUTS, start="infer")
        self.assertEqual((self.root / "events").read_text().splitlines(), ["infer", "stop"])
        self.assertFalse((self.output / "index").exists())

    def test_ordinary_index_keeps_one_container(self):
        self.launch("")
        self.assertEqual((self.root / "events").read_text().splitlines(), ["index", "infer", "stop"])

    def test_config_inference_arguments(self):
        self.launch(INPUTS + "\nINFER_ARGS=(--continue-on-answer-error)")
        self.assertIn("--continue-on-answer-error", (self.root / "infer-args").read_text().splitlines())

    def test_pinned_cross_preset_inputs_survive_local_alternatives(self):
        other = self.dataset.parent / "Astra 6.3"
        index = other / "plain/index"
        index.mkdir(parents=True)
        (index / ".done").touch()
        (index / "manifest.json").write_text("{}")
        inputs = "Astra 6.3/plain,Qwen 3.6 35B/roc"
        self.launch(INPUTS, checkpoint=True, RUNNER_INPUTS=inputs)
        self.assertEqual((self.output / "use_index.txt").read_text().splitlines(), inputs.split(","))
        self.launch(INPUTS, start="infer")
        self.assertIn("Astra 6.3/plain/index", (self.root / "containers").read_text())

    def test_shared_same_config_skips_build(self):
        index = self.dataset.parent / "Astra 6.3/sample/index"
        index.mkdir(parents=True)
        (index / ".done").touch()
        (index / "manifest.json").write_text("{}")
        self.launch("USE_INDEXING_LLM=1")
        self.assertEqual((self.output / "use_index.txt").read_text(), "Astra 6.3/sample\n")
        self.assertEqual((self.root / "events").read_text().splitlines(), ["infer", "stop"])
        self.assertFalse((self.output / "index").exists())
        self.assertNotIn(str(index), (self.root / "containers").read_text())

    def test_stage_specific_llm_restarts_engine(self):
        self.launch("USE_INDEXING_LLM=1\nUSE_INFERENCE_LLM=1\nRESTART_FOR_INFERENCE=1",
                    preset="Astra 6.3")
        self.assertEqual((self.root / "events").read_text().splitlines(), ["index", "stop", "infer", "stop"])
