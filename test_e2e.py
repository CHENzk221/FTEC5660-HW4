"""Offline end-to-end tests of the teacher runner and the external experiment launcher."""
import ast
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_ablation as ab


def simulated_answer(question):
    return "SIMULATED-" + hashlib.sha256(question.encode()).hexdigest()[:16]


def simulate(source, folder, csv_path, fault):
    # This worker never participates in a live run.
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    sys.addaudithook(ab.offline_guard)
    hw = ab.load_candidate(source.read_bytes())
    questions = hw.load_json(folder / "questions.json")
    first_group = threading.Barrier(8, timeout=5)
    threads = set()
    lock = threading.Lock()

    class Responses:
        calls = 0

        def invoke(self, prompt):
            with lock:
                self.calls += 1
                position = self.calls
                threads.add(threading.get_ident())
            if position <= 8:
                first_group.wait()
            if fault == "one" and position == 1:
                raise RuntimeError("SIMULATED service error")
            question = prompt.rsplit("\nQuestion: ", 1)[1].split("\n\nRules:", 1)[0]
            message = SimpleNamespace(content=simulated_answer(question),
                                      usage_metadata={"input_tokens": 10, "output_tokens": 2})
            hw.GENERATOR_USAGE.on_llm_end(SimpleNamespace(generations=[[SimpleNamespace(message=message)]]))
            return message

    hw._generator = Responses()
    print("SIMULATION ONLY: no network, no real tokens")
    if fault == "fatal":
        raise RuntimeError("SIMULATED fatal startup error")
    sys.argv = [str(source), "--data-folder", str(folder), "--output", str(csv_path)]
    hw.main()
    assert len(questions) == 60 and len(threads) == 8
    print("SIMULATION ONLY: eight simultaneous workers confirmed")


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        import run_e2e
        self.runner = run_e2e
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name) / "SIMULATION_ONLY"
        self.version = os.getenv("HW4_REHEARSAL_VERSION", "B0")
        self.source = self.runner.prepare(self.run, self.version)
        self.csv = self.run / "SIMULATED_predictions.csv"
        self.questions = json.loads((ab.ROOT / "public_test/questions.json").read_text())

    def start_worker(self, fault):
        command = [sys.executable, "-u", __file__, "--simulate", str(self.source),
                   str(ab.ROOT / "public_test"), str(self.csv), fault]
        return self.runner.run_once(self.run, command, mode="SIMULATION_ONLY")

    def test_sixty_concurrent_answers_and_usage(self):
        self.start_worker("none")
        records = self.runner.validate_csv(self.csv, self.questions)
        count = sum(bool(r["retrieved"]) for r in records)
        if not ab.load_candidate(self.source.read_bytes()).EXPERIMENT_CONFIG["abstention"]:
            self.assertEqual(count, 60)
        self.assertEqual([r["answer"] for r in records],
                         [simulated_answer(r["question"]) if r["retrieved"] else "NOT_FOUND" for r in records])
        log = (self.run / "runner.log").read_text()
        usage = ast.literal_eval(log.split("Generator usage: ")[1].splitlines()[0])
        self.assertEqual((usage["llm_calls"], usage["llm_input_tokens"], usage["llm_output_tokens"]), (count, count * 10, count * 2))
        self.assertIn("eight simultaneous workers confirmed", log)
        self.assertIn("Total", log)
        self.assertEqual(ab.protected(self.source.read_bytes()), ab.protected((ab.ROOT/"hw4.py").read_bytes()))
        evidence = os.getenv("HW4_SIMULATION_EVIDENCE")
        if evidence:
            shutil.copytree(self.run, Path(evidence) / "simulated-success")

    def test_single_api_exception_preserves_all_rows(self):
        self.start_worker("one")
        records = self.runner.validate_csv(self.csv, self.questions)
        self.assertEqual(sum(r["answer"] == "" for r in records), 1)
        self.assertIn("SIMULATED service error", (self.run / "runner.log").read_text())
        expected = sum(bool(r["retrieved"]) for r in records) - 1
        log = (self.run / "runner.log").read_text()
        self.assertEqual(ast.literal_eval(log.split("Generator usage: ")[1].splitlines()[0])["llm_calls"], expected)

    def test_existing_directory_and_second_launch_are_rejected(self):
        with self.assertRaises(FileExistsError):
            self.runner.prepare(self.run, self.version)
        self.start_worker("none")
        original = self.csv.read_bytes()
        with self.assertRaises(FileExistsError):
            self.start_worker("none")
        self.assertEqual(self.csv.read_bytes(), original)

    def test_failing_post_run_check_preserves_csv_and_log(self):
        self.start_worker("none")
        original = self.csv.read_bytes()
        with patch.object(self.runner, "validate_csv", side_effect=FileExistsError("SIMULATED observer failure")):
            with self.assertRaises(FileExistsError):
                self.runner.finish(self.run, self.csv, self.questions)
        self.assertIn("FileExistsError", (self.run / "review_error.txt").read_text())
        self.assertEqual(self.csv.read_bytes(), original)
        self.assertEqual(len(self.runner.validate_csv(self.csv, self.questions)), 60)
        self.assertIn("Generator usage:", (self.run / "runner.log").read_text())

    def test_fatal_process_failure_keeps_diagnostics(self):
        with self.assertRaises(RuntimeError):
            self.start_worker("fatal")
        self.assertFalse(self.csv.exists())
        self.assertIn("SIMULATED fatal startup error", (self.run / "runner.log").read_text())
        self.assertNotEqual(json.loads((self.run / "execution.json").read_text())["returncode"], 0)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--simulate"]:
        simulate(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5])
    else:
        unittest.main()
