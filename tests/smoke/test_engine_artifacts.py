import re
from pathlib import Path
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[2]
ENGINES = (
    "lightrag",
    "fast_graphrag",
    "hipporag",
    "nano_graphrag",
    "ragu",
    "baseline",
    "wikontic",
)


class EngineArtifactsTest(unittest.TestCase):
    def test_isolated_runtime_artifacts(self):
        for name in ENGINES:
            with self.subTest(engine=name):
                engine = ROOT / "engines" / name
                for filename in ("Dockerfile", "pyproject.toml", "uv.lock", "serve.py", "README.md"):
                    path = engine / filename
                    self.assertTrue(path.is_file(), path)
                    self.assertGreater(path.stat().st_size, 0, path)

                project = tomllib.loads((engine / "pyproject.toml").read_text(encoding="utf-8"))
                requirement = project["project"]["requires-python"]
                match = re.fullmatch(r"==(\d+\.\d+)\.\*", requirement)
                self.assertIsNotNone(match, requirement)
                dockerfile = (engine / "Dockerfile").read_text(encoding="utf-8")
                self.assertRegex(dockerfile, rf"(?m)^FROM python:{re.escape(match[1])}\.\d+-slim")
                self.assertIn("serve.py", dockerfile)

    def test_readme_documents_server_volume_and_operation_params(self):
        for name in ENGINES:
            with self.subTest(engine=name):
                readme = (ROOT / "engines" / name / "README.md").read_text(encoding="utf-8")
                self.assertIn(f"engines/{name}/serve.py", readme)
                volume_example = readme
                if name == "lightrag":
                    volume_example += (ROOT / "examples/lightrag.sh").read_text(encoding="utf-8")
                self.assertRegex(volume_example, r"docker run[\s\S]*?(?::/index|dst=/index)")
                self.assertIn("POST /v1/index", readme)
                self.assertIn("POST /v1/answer", readme)
                self.assertIn("debug", readme)


if __name__ == "__main__":
    unittest.main()
