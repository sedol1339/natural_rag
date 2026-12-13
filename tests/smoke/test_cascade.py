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
