import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]


class AgentTest(unittest.TestCase):
    def test_agent_contract(self):
        # Isolate the engine's top-level "components" package from other adapters.
        pythonpath = os.pathsep.join([str(ROOT), str(ROOT / "engines/shared")])
        subprocess.run(
            [sys.executable, "-m", "unittest", "test_agent_engine", "test_roc"],
            cwd=ROOT / "tests/shared",
            env=dict(os.environ, PYTHONPATH=pythonpath),
            check=True,
        )
