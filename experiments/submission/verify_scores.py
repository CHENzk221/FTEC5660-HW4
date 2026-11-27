"""Recompute all ten retrieval runs and grade the saved model answers without an API key."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check(ok, message):
    if not ok:
        raise ValueError(message)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for offline ranks and independent reviews")
    dest = parser.parse_args().output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    pins = read(HERE / "provenance.json")
    env = dict(os.environ, PYTHON_DOTENV_DISABLED="1", PYTHONDONTWRITEBYTECODE="1")
    def run(script, *args):
        subprocess.run([sys.executable, "-B", str(ROOT / script), *map(str, args)], cwd=ROOT, env=env, check=True)
    with (HERE / "official_scores.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    check(len(rows) == len(pins) == len({r["version"] for r in rows}) == 10, "Version inventory differs")
    for row in rows:
        v = row["version"]
        stored = HERE / "evidence" / v
        run_dir = dest / pins[v]["original_directory"]
        check(digest(stored / "results.csv") == pins[v]["results_sha256"], f"{v} result digest")
        check(digest(stored / "runner.log") == pins[v]["portable_log_sha256"], f"{v} log digest")
        run_dir.mkdir()
        for name in ("results.csv", "runner.log", "execution.json", "freeze.json"):
            shutil.copyfile(stored / name, run_dir / name)
        offline = dest / (v + ("-offline-02" if v == "V8" else "-offline-01"))
        run("run_ablation.py", "--version", v, "--materialize", run_dir / "hw4.py")
        run("run_ablation.py", "--version", v, "--output-dir", offline)
        ranking = offline / "offline_top5.jsonl"
        check(digest(ranking) == pins[v]["ranking_sha256"], f"{v} ordered chunks differ")
        run("review_e2e.py", run_dir, "--offline-reference", ranking)
        rev = read(run_dir / "independent_review.json")
        off = read(offline / "offline_summary.json")
        check(rev["config"].get("parent") == (row["parent"] or None), f"{v} parent")
        check(rev["source_sha256"] == pins[v]["full_sha256"], f"{v} source")
        fields = {**{"task_" + k: x for k, x in rev["points"].items()},
                  "total_75": rev["total_out_of_75"], "correct": rev["correct"], "hits": off["hits"],
                  "recall": rev["recall_at_5"], "accuracy": rev["accuracy"], "chunks": off["chunks"],
                  "kept": rev["kept"], "rejected": rev["rejected"], "questions": rev["questions"],
                  "wall_seconds": rev["execution"]["wall_seconds"], "student_calls": rev["usage"]["student"]["llm_calls"],
                  **{k + "_correct": value["correct"] for k, value in rev["by_category"].items()}}
        usage = rev["usage"]["generator"]
        fields.update(generator_calls=usage["llm_calls"], input_tokens=usage["llm_input_tokens"],
                      output_tokens=usage["llm_output_tokens"], estimated_usd=usage["cost_usd"])
        for key, value in fields.items():
            check(abs(float(row[key])-value) < 1e-8, f"{v} {key} disagrees")
    print("Verified ten archived runs and 600 saved predictions. No live generation.")

if __name__ == "__main__":
    main()
