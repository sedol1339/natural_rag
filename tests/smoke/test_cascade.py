import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


CASCADE = Path(__file__).resolve().parents[2] / "cascade"


class CascadeTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        self.root = self.work / "project with spaces"
        self.scripts = self.root / "cascade"
        self.scripts.mkdir(parents=True)
        for script in ("submit.sh", "job.sh"):
            shutil.copy(CASCADE / script, self.scripts)
        sbatch = self.work / "sbatch"
        sbatch.write_text("""#!/usr/bin/env bash
set -eu
test -d logs
printf '%s\\0' "$PWD" "$@"
exit "${STUB_STATUS:-0}"
""")
        sbatch.chmod(0o755)

    def submit(self, *args, status=0):
        return subprocess.run(
            ["bash", self.scripts / "submit.sh", *args],
            cwd=self.work, capture_output=True, text=True,
            env={**os.environ, "PATH": f"{self.work}:{os.environ['PATH']}",
                 "STUB_STATUS": str(status)},
        )

    def test_submit_and_run(self):
        resources = ["-p", "a100", "--gres=gpu:1", "--comment=two words"]
        args = ["a b", '{"query": "two words"}', "", "*", "$(echo oops)", "--"]
        command = [sys.executable, "-c",
                   "import sys; print(repr(sys.argv[1:])); sys.exit(17)", *args]
        result = self.submit("light", *resources, "--", *command)
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = result.stdout.split("\0")[:-1]
        self.assertEqual(argv, [
            str(self.root), *resources, "--job-name=light", f"--chdir={self.root}",
            f"--output={self.root}/logs/%x-%j.log",
            f"--error={self.root}/logs/%x-%j.err",
            str(self.scripts / "job.sh"), *command,
        ])
        # Slurm runs a copy of the batch script, with the original arguments.
        spool = self.work / "slurm_script"
        shutil.copy(argv[-len(command) - 1], spool)
        job = subprocess.run(["bash", spool, *argv[-len(command):]],
                             cwd=self.root, capture_output=True, text=True)
        self.assertEqual(job.returncode, 17, job.stderr)
        self.assertEqual(job.stdout, repr(args) + "\n")

    def test_submission_failure(self):
        result = self.submit("demo", "--", "true", status=23)
        self.assertEqual(result.returncode, 23)

    def test_missing_name_separator_or_command(self):
        for args in ([], ["--", "true"], ["demo", "true"], ["demo", "--"]):
            with self.subTest(args=args):
                result = self.submit(*args)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
        self.assertFalse((self.root / "logs").exists())

    def test_job_environment(self):
        names = ["HOME", "HF_HOME", "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE",
                 "TRANSFORMERS_OFFLINE", "PIP_NO_INDEX", "UV_OFFLINE",
                 "VLLM_USE_FLASHINFER_SAMPLER", "PROJECT_ROOT", "CLIENT_PYTHON"]
        env = {**os.environ, **dict.fromkeys(names, "wrong"), "SLURM_JOB_USER": "tester"}
        result = subprocess.run(
            ["bash", self.scripts / "job.sh", "printenv", *names], env=env,
            cwd=self.root, capture_output=True, text=True, check=True,
        )
        self.assertEqual(result.stdout.splitlines(), [
            "/userspace/tester", "/userspace/tester/cache/cascade/huggingface",
            "1", "1", "1", "1", "1", "0", str(self.root), str(self.root / ".venv/bin/python"),
        ])

    def test_lightrag_preset(self):
        # Record the two interpreters independently, without a model or a socket.
        client = self.root / ".venv/bin/python"
        server = self.root / "engines/lightrag/.venv/bin/python"
        for path in (client, server):
            path.parent.mkdir(parents=True)
        client.write_text("""#!/usr/bin/env bash
if [[ $1 == -c ]]; then echo 12345; exit; fi
for i in {1..100}; do [[ -f server ]] && break; sleep 0.01; done
echo "$@" >> client
""")
        server.write_text("""#!/usr/bin/env bash
echo "$LLM_MODEL $EMBED_MODEL $EMBEDDING_DIM $OPENAI_BASE_URL $EMBED_BASE_URL" > server
echo "$@" >> server
exec sleep 10
""")
        for path in (client, server):
            path.chmod(0o755)
        env = {**os.environ, **dict.fromkeys(
            ["CLIENT_PYTHON", "SERVER_PYTHON", "PROJECT_ROOT", "DATASET_PATH",
             "DATASET_NAME", "OUTPUT_DIR", "LLM_MODEL", "EMBED_MODEL", "EMBEDDING_DIM",
             "OPENAI_BASE_URL", "EMBED_BASE_URL", "QUERY_MODE"], "wrong")}
        subprocess.run(["bash", self.scripts / "job.sh", "bash", CASCADE / "lightrag/run.sh"],
                       cwd=self.root, env=env, check=True, capture_output=True, timeout=5)
        calls = (self.root / "client").read_text().splitlines()
        self.assertEqual([line.split()[2] for line in calls], ["index", "infer", "evaluate"])
        for call in calls:
            self.assertIn("--dataset-path datasets/bl_tiny --output-dir generated/light-", call)
        self.assertIn('--params {"query_mode":"hybrid"}', calls[1])
        self.assertIn("--no-judge", calls[2])
        model, args = (self.root / "server").read_text().splitlines()
        self.assertEqual(model, "Qwen2.5-14B-Instruct gte-multilingual-base 768 "
                                "http://127.0.0.1:8000/v1 http://127.0.0.1:8002/v1")
        self.assertIn("engines/lightrag/serve.py --host 127.0.0.1 --port 12345", args)
        self.assertTrue(args.endswith("/bl_tiny/index"))

    def test_wikontic_presets_and_smoke(self):
        folder = self.scripts / "wikontic"
        folder.mkdir()
        source = CASCADE / "wikontic"
        shutil.copy(source / "smoke_index.sh", folder)
        # Stop at environment setup, before Slurm services or storage are touched.
        (self.scripts / "job.sh").write_text("""
echo "$DATASET_NAME $BIG_LLM_NAME $WIKONTIC_MODE $WIKONTIC_SCOPE $DO_INDEX $DO_ANSWER"
echo "$RUN_ID $QDRANT_STORAGE_ID $LIMIT_DOCS"
exit 0
""")
        shutil.copy(source / "run_universal_wikontic.sh", folder)
        for tag, model in [("gpt", "gpt-oss-20b"), ("meno", "meno-lite-0.1"),
                           ("qwen", "Qwen2.5-7B-Instruct")]:
            script = f"launch_wikontic_{tag}.sh"
            # Substitute a local directory for the offline model store.
            text = (source / script).read_text().replace("/userspace/kms/models", str(folder))
            (folder / script).write_text(text)
            (folder / model).mkdir()
            env = {**os.environ, "SCRIPT": script, "SMOKE_DOCS": "3",
                   "SLURM_SUBMIT_DIR": str(self.root), "PROJECT_ROOT": str(self.root),
                   "RUN_ID": "wrong", "QDRANT_STORAGE_ID": "wrong", "LIMIT_DOCS": "100",
                   "DATASET_NAME": "wrong", "WIKONTIC_SCOPE": "per_sample", "DO_INDEX": "0",
                   "BIG_LLM_NAME": "wrong", "BIG_LLM_MODEL": "/wrong", "DO_ANSWER": "1"}
            for smoke in (False, True):
                with self.subTest(script=script, smoke=smoke):
                    target = "smoke_index.sh" if smoke else script
                    result = subprocess.run(["bash", folder / target], cwd=self.root,
                                            env=env, capture_output=True, text=True, check=True)
                    self.assertIn(f"graphrag_bench_medical {model} dynamic corpus 1 0", result.stdout)
                    run = f"wikontic_graphrag_bench_medical_{model}_dynamic_corpus"
                    expected = f"{run}__smoke {run}__smoke 3" if smoke else f"{run}  0"
                    self.assertIn(expected, result.stdout.splitlines())

    def test_legacy_phase_interpreters(self):
        profile = self.root / "miniconda3/etc/profile.d/conda.sh"
        profile.parent.mkdir(parents=True)
        profile.write_text('conda() { [[ $1 == activate && -d $2 ]]; }\n')
        for name in ("gb_hippo", "lightrag"):
            path = self.root / ".conda/envs" / name / "bin/python"
            path.parent.mkdir(parents=True)
            path.write_text('#!/bin/bash\necho "$0"\n')
            path.chmod(0o755)
        script = self.root / "phases.sh"
        script.write_text("""set -eu
source cascade/job.sh
for phase in gb_hippo lightrag; do
    cascade_activate "$phase"
    "$phase_python"
done
cascade_activate missing
""")
        result = subprocess.run(["bash", script], cwd=self.root, text=True, capture_output=True,
                                env={**os.environ, "HOME": str(self.root)})
        self.assertEqual(result.stdout.splitlines(), [
            str(self.root / ".conda/envs/gb_hippo/bin/python"),
            str(self.root / ".conda/envs/lightrag/bin/python"),
        ])
        self.assertEqual(result.returncode, 1)
