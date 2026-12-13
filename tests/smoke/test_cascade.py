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
        for script in ("submit.sh", "job.sh", "services.sh"):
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

    def service_stubs(self):
        # Ускоряем только паузу в цикле ожидания сервисов.
        pause = self.work / "sleep"
        pause.write_text("#!/bin/sh\nexec /bin/sleep 0.05\n")
        pause.chmod(0o755)
        vllm = self.work / "vllm"
        vllm.write_text(f"#!{sys.executable}\n" + """
import os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

assert sys.argv[1] == "serve"
assert sys.argv[3:5] == ["--host", "127.0.0.1"]
model = Path(sys.argv[2]).name
if model == "broken":
    sys.exit(12)
if model == "model with spaces":
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert sys.argv[5:] == ["--json", '{"a": "b c"}']
    print("Starting vLLM API server", flush=True)
    import time
    time.sleep(20)
else:
    class Health(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()

    port = int(sys.argv[sys.argv.index("--port") + 1])
    Path(model).write_text(f"{port} {os.getpid()}")
    HTTPServer(("127.0.0.1", port), Health).serve_forever()
""")
        vllm.chmod(0o755)
        return {**os.environ, "PATH": f"{self.work}:{os.environ['PATH']}"}

    def test_service_startup_failure(self):
        env = self.service_stubs()
        (self.root / "failed.log").write_text("Starting vLLM API server")
        with subprocess.Popen(["/bin/sleep", "15"]) as neighbor:
            try:
                result = subprocess.run(["bash", "-c", r"""
set -eu
source cascade/services.sh
trap stop_services EXIT
CUDA_VISIBLE_DEVICES=2,3 start_vllm good.log 3 log vllm "model with spaces" --json '{"a": "b c"}'
echo "${cascade_pids[0]}" > first
start_vllm failed.log 3 log vllm broken
exit 99
"""], cwd=self.root, env={**env, "JUDGE_PID": str(neighbor.pid)},
                    capture_output=True, text=True, timeout=8)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("exited during startup, see failed.log", result.stderr)
                with self.assertRaises(ProcessLookupError):
                    os.kill(int((self.root / "first").read_text()), 0)
                self.assertIsNone(neighbor.poll())
            finally:
                neighbor.terminate()

    def test_wikontic_cleanup_and_timeout(self):
        (self.scripts / "wikontic").mkdir()
        shutil.copy(CASCADE / "wikontic/cleanup.sh", self.scripts / "wikontic")
        for owner in ("123", "456"):
            with self.subTest(owner=owner):
                marker = self.root / ".owner"
                marker.write_text(owner)
                result = subprocess.run(["bash", "-c", """
source cascade/services.sh
source cascade/wikontic/cleanup.sh
OWNER_FILE=.owner
/bin/sleep 10 &
cascade_pids+=("$!")
wait_for_vllm "$!" .owner 0 log || exit 29
"""], cwd=self.root, env={**os.environ, "SLURM_JOB_ID": "123"},
                    capture_output=True, text=True, timeout=3)
                self.assertEqual(result.returncode, 29)
                self.assertIn("timed out", result.stderr)
                self.assertEqual(marker.exists(), owner != "123")

    def test_lightrag_preset(self):
        env = self.service_stubs()
        preset = self.root / "run.sh"
        preset.write_text((CASCADE / "lightrag/run.sh").read_text().replace(
            "$HOME/.conda/envs/lightrag/bin/vllm", str(self.work / "vllm")))
        client = self.root / ".venv/bin/python"
        server = self.root / "engines/lightrag/.venv/bin/python"
        for path in (client, server):
            path.parent.mkdir(parents=True)
        client.write_text("""#!/usr/bin/env bash
if [[ $1 == - ]]; then exec "$TEST_PYTHON" "$@"; fi
for i in {1..100}; do [[ -f server ]] && break; sleep 0.01; done
echo "$@" >> client
""")
        server.write_text("""#!/usr/bin/env bash
echo "$LLM_MODEL $EMBED_MODEL $EMBEDDING_DIM $OPENAI_BASE_URL $EMBED_BASE_URL" > server
echo "$@" >> server
exec /bin/sleep 10
""")
        for path in (client, server):
            path.chmod(0o755)
        env = {**env, "TEST_PYTHON": sys.executable, **dict.fromkeys(
            ["CLIENT_PYTHON", "SERVER_PYTHON", "PROJECT_ROOT", "DATASET_PATH",
             "DATASET_NAME", "OUTPUT_DIR", "LLM_MODEL", "EMBED_MODEL", "EMBEDDING_DIM",
             "OPENAI_BASE_URL", "EMBED_BASE_URL", "QUERY_MODE"], "wrong")}
        subprocess.run(["bash", self.scripts / "job.sh", "bash", preset],
                       cwd=self.root, env=env, check=True, capture_output=True, timeout=10)
        calls = (self.root / "client").read_text().splitlines()
        self.assertEqual([line.split()[2] for line in calls], ["index", "infer", "evaluate"])
        for call in calls:
            self.assertIn("--dataset-path datasets/bl_tiny --output-dir generated/light-", call)
        self.assertIn('--params {"query_mode":"hybrid"}', calls[1])
        self.assertIn("--no-judge", calls[2])
        model, args = (self.root / "server").read_text().splitlines()
        urls = []
        for name in ("Qwen2.5-14B-Instruct", "gte-multilingual-base"):
            port, pid = (self.root / name).read_text().split()
            urls.append(f"http://127.0.0.1:{port}/v1")
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pid), 0)
        self.assertEqual(model, "Qwen2.5-14B-Instruct gte-multilingual-base 768 " + " ".join(urls))
        port = args.split("--port ")[1].split()[0]
        self.assertIn(f"--url http://127.0.0.1:{port}", calls[0])
        self.assertIn("engines/lightrag/serve.py --host 127.0.0.1", args)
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


class PresetTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "project with spaces"
        scripts = self.root / "cascade"
        scripts.mkdir(parents=True)
        for script in ("cli_with_judge.sh", "graphbench.sh",
                       "wikontic/musique.sh", "wikontic/cleanup.sh"):
            dest = scripts / script
            dest.parent.mkdir(exist_ok=True)
            dest.write_text((CASCADE / script).read_text().replace("/userspace/sse", str(self.root)))
        (scripts / "job.sh").write_text(r"""
cascade_cache() {
    FLASHINFER_WORKSPACE_DIR=$1 VLLM_CACHE_ROOT=$1 VLLM_CACHE_DIR=$1
    TORCH_HOME=$1 XDG_CACHE_HOME=$1 TRITON_CACHE_DIR=$1 PIP_CACHE_DIR=$1
}
cascade_environment() { HOME=$project_root; }
cascade_activate() { phase_python=record_phase; echo "env $1" >> "$TRACE"; }
record_phase() {
    printf '%s\t' "$@" >> "$TRACE"
    echo >> "$TRACE"
    if [[ ${1##*/} == "$FAIL_AT" ]]; then return 19; fi
}
conda() { :; }
sleep() { :; }
nvidia-smi() { :; }
curl() { :; }
""")
        (scripts / "services.sh").write_text("""
cascade_pids=()
start_vllm() { echo "start ${1##*/} $*" >> "$TRACE"; }
find_free_port() { echo "$2"; }
stop_services() {
    echo stop >> "$TRACE"
    for pid in "${cascade_pids[@]}"; do kill "$pid"; wait "$pid" || true; done
}
""")
        self.trace = self.root / "trace"
        self.env = {
            "PATH": os.defpath, "SLURM_SUBMIT_DIR": str(self.root), "TRACE": str(self.trace),
            "BASE_DIR": str(self.root / "index"), "RESULTS_DIR": str(self.root / "results"),
            "GRAPHBENCH_ROOT": str(self.root / "bench"), "EMBED_MODEL": str(self.root / "bge"),
            "RAG_ENGINE": "wrong", "WIKONTIC_MODE": "wrong", "DATASET_NAME": "demo",
        }

    def preset(self, path, status=0, **env):
        self.trace.write_text("")
        spool = self.root.parent / "slurm_script"
        shutil.copy(CASCADE / path, spool)
        result = subprocess.run(["bash", spool], env={**self.env, **env}, cwd=self.root,
                                capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        return self.trace.read_text().splitlines()

    def test_cli_with_judge(self):
        for engine in ("lightrag", "fast_graphrag"):
            with self.subTest(engine=engine):
                calls = self.preset(f"{engine}/run_cli.sh")
                self.assertEqual(calls[0], f"env {engine}")
                self.assertEqual(calls[3].strip(), f"engines/{engine}/{engine}_run.py")
                self.assertIn(f"{engine}_demo_Qwen2.5-14B-Instruct/demo/answers", calls[4])
                self.assertEqual(calls[5:7], ["stop", "env lightrag"])
                self.assertTrue(calls[7].startswith("start vllm_judge.log"))
                self.assertIn("jsonl_llm_judge_evaluate.py", calls[8])
                self.assertEqual(calls[9], "stop")
        for failure in ("lightrag_run.py", "convert_answers.py"):
            calls = self.preset("lightrag/run_cli.sh", 19, FAIL_AT=failure)
            self.assertEqual(calls[-1], "stop")
            self.assertNotIn("vllm_judge", str(calls))

    def test_graphbench(self):
        examples = self.root / "bench/Examples"
        examples.mkdir(parents=True)
        (self.root / "bge").mkdir()
        for engine, runner, flag in [
            ("hipporag", "run_hipporag2.py", "--embed_model_path"),
            ("lightrag", "run_lightrag.py", "--embed_model"),
            ("ragu", "run_ragu.py", "--embed_model"),
        ]:
            with self.subTest(engine=engine):
                (examples / runner).touch()
                calls = self.preset(f"{engine}/graphbench_{engine}.sh", 19, SAMPLE="3",
                                    PHASE="query", FAIL_AT="time_phase.py")
                self.assertEqual(sum(c.startswith("start ") for c in calls), 2 if engine == "ragu" else 1)
                args = calls[-3].split("\t")
                self.assertIn(f"harness=Examples/{runner}", args)
                self.assertIn(f"Examples/{runner}", args)
                self.assertEqual(args[args.index("--phase") + 1], "query")
                self.assertEqual(args[args.index("--sample") + 1], "3")
                if engine == "ragu":
                    self.assertEqual(args[args.index(flag) + 1], "bge-large-en-v1.5")
                    self.assertIn("http://localhost:8002/v1", args)
                    self.assertEqual(args[args.index("--embedder_token_limit") + 1], "500")
                    self.assertIn("--icl_enabled", args)
                else:
                    self.assertEqual(args[args.index(flag) + 1], self.env["EMBED_MODEL"])
                    self.assertNotIn("--embed_base_url", args)
                self.assertIn("index_stats.py", calls[-2])
                self.assertEqual(calls[-1], "stop")

    def test_musique(self):
        (self.root / "models/contriever").mkdir(parents=True)
        qdrant = self.root / "qdrant/qdrant"
        qdrant.parent.mkdir()
        qdrant.write_text("#!/bin/sh\nexec /bin/sleep 10\n")
        qdrant.chmod(0o755)
        storage = self.root / "qdrant_storage"
        structured = "wikontic/musique_wikontic_structured.sh"
        self.assertEqual(self.preset(structured, 1), ["env wikontic", "stop"])
        (storage / "_ontology_base/collections").mkdir(parents=True)
        for mode, port in [("dynamic", 8010), ("structured", 8000)]:
            calls = self.preset(f"wikontic/musique_wikontic_{mode}.sh")
            self.assertIn(f"--port {port} ", calls[1])
            args = calls[2].split("\t")
            run = f"wikontic_musique_{mode}"
            self.assertEqual(args[args.index("--collection-prefix") + 1], run)
            self.assertEqual(args[args.index("--mode") + 1], mode)
            self.assertTrue({"--resume", "--short-answers", "--answer", "--build-index"} <= set(args))
            self.assertEqual((storage / run / "collections").exists(), mode == "structured")
            self.assertFalse((storage / run / ".owner").exists())
        (storage / "_ontology_base").rename(storage / "offline")
        self.preset(structured)  # Resume from the existing storage.
