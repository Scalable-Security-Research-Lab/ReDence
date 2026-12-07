import csv
import io
import json
import os
import sys
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import evaluate


class EvaluationCLITest(unittest.TestCase):
    def run_cli(self, *args):
        out = io.StringIO()
        with (
            patch.object(sys, "argv", ["evaluate.py", *args]),
            redirect_stdout(out),
            redirect_stderr(io.StringIO()),
        ):
            evaluate.main()
        return out.getvalue()

    def test_batch_and_single_use_the_same_worker_contract(self):
        with (
            TemporaryDirectory() as folder,
            chdir(folder),
            patch.object(evaluate, "Worker") as workers,
        ):
            for role in ("investigator", "decider"):
                Path(role).mkdir()
                (Path(role) / "redence.json").write_text("{}")
            adapters = ["--investigator", "investigator", "--decider", "decider"]
            worker = workers.return_value
            worker.investigate.side_effect = lambda url, pos: (
                {"url": url, "status": "completed", "verdict": "Benign"},
                1.25,
            )
            with Path("urls.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.writer(stream)
                writer.writerows(
                    [
                        ("url_id", "url"),
                        ("001", "https://example.org/"),
                        ("site, two", "https://example.com/"),
                    ]
                )
            self.assertEqual(self.run_cli("--csv", "urls.csv", *adapters), "")
            rows = [
                json.loads(line)
                for line in Path("results.jsonl").read_text().splitlines()
            ]
            self.assertEqual([r["url_id"] for r in rows], ["001", "site, two"])
            self.assertEqual(worker.investigate.call_count, 2)
            workers.assert_called_once()
            with self.assertRaises(SystemExit):
                self.run_cli("--csv", "urls.csv", *adapters)
            self.assertEqual(worker.investigate.call_count, 2)
            os.remove("urls.csv")
            row = json.loads(self.run_cli("-i", "https://example.org/", *adapters))
            self.assertEqual(
                (row["url_id"], row["url"], row["seconds"]),
                ("single", "https://example.org/", 1.25),
            )
            self.assertEqual(worker.close.call_count, 2)

    def test_defaults_use_the_release_files_from_another_working_directory(self):
        release = Path(evaluate.__file__).resolve().parent
        with (
            TemporaryDirectory() as folder,
            chdir(folder),
            patch.object(evaluate, "read_targets", return_value=[]) as read,
            patch.object(evaluate, "evaluate") as run,
        ):
            self.run_cli()
            read.assert_called_once_with(release / "framework" / "urls.csv")
            _, config, output = run.call_args.args
            self.assertEqual(config.investigator, release / "models" / "investigator")
            self.assertEqual(config.decider, release / "models" / "decider")
            self.assertEqual(output, Path("results.jsonl"))

    def test_invalid_csv_fails_before_model_loading(self):
        with (
            TemporaryDirectory() as folder,
            chdir(folder),
            patch.object(evaluate, "Worker") as workers,
        ):
            for data in [
                "id,url\n1,https://example.org/\n",
                "url_id,url\n1,https://example.org/\n1,https://example.com/\n",
                "url_id,url\n1,file:///tmp/content\n",
                "url_id,url\n",
            ]:
                with self.subTest(data=data):
                    Path("urls.csv").write_text(data)
                    with self.assertRaises(SystemExit) as exc:
                        self.run_cli("--csv", "urls.csv")
                    self.assertEqual(exc.exception.code, 2)
                    self.assertFalse(Path("results.jsonl").exists())
            workers.assert_not_called()


if __name__ == "__main__":
    unittest.main()
