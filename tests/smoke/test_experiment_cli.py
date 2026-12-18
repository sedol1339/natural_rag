import unittest
from pathlib import Path
from unittest.mock import patch

from natural_rag_evals.__main__ import main


class ExperimentCLITest(unittest.TestCase):
    def test_registered_dataset_and_default_url(self):
        for command in ("index", "infer"):
            with self.subTest(command=command), patch("natural_rag_evals.__main__.run_http_command") as run:
                argv = [command, "--dataset", "bl_medium"]
                if command == "infer":
                    argv.extend(["--answers", "output/answers"])
                self.assertEqual(main(argv), 0)
                args = run.call_args.args[0]
                self.assertEqual(args.dataset_path, Path("datasets/bl_medium"))
                self.assertEqual(args.url, "http://127.0.0.1:8080")
                if command == "infer":
                    self.assertEqual(args.answers_dir, Path("output/answers"))

    def test_index_timeout_can_be_disabled(self):
        with patch("natural_rag_evals.__main__.run_http_command") as run:
            self.assertEqual(main(["index", "--dataset", "bl_medium", "--index-timeout", "0"]), 0)
            self.assertEqual(run.call_args.args[0].index_timeout, 0)

    def test_evaluate_named_dataset(self):
        with patch("natural_rag_evals.__main__.evaluate", return_value=0) as evaluate:
            self.assertEqual(main(["evaluate", "--dataset", "bl_tiny", "--answers", "answers",
                                   "--out", "evals", "--base-url", "http://127.0.0.1:8100/v1"]), 0)
            args = evaluate.call_args.args[0]
            self.assertEqual(args.dataset_path, Path("datasets/bl_tiny"))
            self.assertEqual(args.answers_dir, Path("answers"))
            self.assertEqual(args.out, Path("evals"))
            self.assertEqual(args.base_url, "http://127.0.0.1:8100/v1")
