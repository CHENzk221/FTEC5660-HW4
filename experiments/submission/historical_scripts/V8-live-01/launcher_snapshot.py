"""Run one frozen public-set experiment. Offline rehearsals precede the direct teacher process."""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import run_ablation as ab


def prepare(directory, version):
    source = ab.materialize(version)
    if ab.public_digest(ab.ROOT / "public_test") != ab.PUBLIC_SHA:
        raise ValueError("Public data fingerprint mismatch")
    directory.mkdir(parents=True, exist_ok=False)
    script = directory / "hw4.py"
    script.write_bytes(source)
    pins = dict(version=version, teacher_commit=ab.TEACHER_COMMIT, teacher_sha256=ab.TEACHER_SHA,
                protected_sha256=ab.digest(ab.protected(source)), protected_bytes=len(ab.protected(source)),
                assembled_sha256=ab.digest(source), student_sha256=ab.VERSIONS[version],
                public_data_sha256=ab.PUBLIC_SHA, launcher_sha256=ab.digest(Path(__file__).read_bytes()))
    (directory / "freeze.json").write_text(json.dumps(pins, indent=2)+"\n")
    return script


def safe_log(data):
    safe = re.sub(rb"(?i)\b(?:sk-[a-z0-9_-]{8,}|bearer\s+[a-z0-9._-]{6,})", b"[REDACTED]", data)
    return re.sub(rb"(?im)^.*(?:authorization\s*[:=]|api[_-]?key\s*[:=]).*$",
                  b"[Sensitive diagnostic omitted]", safe)


def run_once(directory, command, mode):
    with (directory / "started.json").open("x") as f:
        json.dump(dict(mode=mode, started_utc=datetime.now(timezone.utc).isoformat(), command=command), f)
    started = time.perf_counter()
    reason = "exited"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    with subprocess.Popen(command, cwd=ab.ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as proc:
        while True:
            try:
                data, _ = proc.communicate(timeout=0.5)
                break
            except subprocess.TimeoutExpired as exc:
                if time.perf_counter()-started >= 1800:
                    reason = "wall-time limit"
                elif (exc.output or b"").count(b"Generator failed on ") >= 3:
                    reason = "repeated generator errors"
                else:
                    continue
                proc.kill()
                data, _ = proc.communicate()
                break
    elapsed = time.perf_counter()-started
    cleaned = safe_log(data)
    (directory / "runner.log").write_bytes(cleaned)
    execution = dict(mode=mode, returncode=proc.returncode, reason=reason, wall_seconds=elapsed,
                     finished_utc=datetime.now(timezone.utc).isoformat(), log_redacted=cleaned!=data)
    (directory / "execution.json").write_text(json.dumps(execution, indent=2)+"\n")
    if proc.returncode or elapsed > 1800:
        raise RuntimeError(f"Runner did not finish successfully; see {directory / 'runner.log'}")
    return execution


def validate_csv(path, questions):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if [(r["id"], r["question"]) for r in rows] != list(questions.items()):
        raise ValueError("CSV is missing, duplicates, or reorders public questions")
    if any(r["correct"] not in ("True", "False") for r in rows):
        raise ValueError("Missing correctness field")
    return rows


def finish(directory, csv_path, questions):
    # Only after the teacher process exits. Analysis can be retried without generation.
    try:
        return validate_csv(csv_path, questions)
    except Exception as exc:
        (directory / "review_error.txt").write_text(type(exc).__name__+"\n")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=ab.VERSIONS, required=True)
    parser.add_argument("--live-dir", type=Path, required=True, help="New directory for one paid run")
    args = parser.parse_args()
    directory = args.live_dir.resolve()
    script = prepare(directory, args.version)
    evidence = directory / "SIMULATION_ONLY"
    evidence.mkdir()
    env = dict(os.environ, PYTHON_DOTENV_DISABLED="1", PYTHONDONTWRITEBYTECODE="1",
               HW4_REHEARSAL_VERSION=args.version, HW4_SIMULATION_EVIDENCE=str(evidence))
    tests = subprocess.run([sys.executable, "-m", "unittest", "-v", "test_b0", "test_v1", "test_v2", "test_v3a", "test_v3b", "test_v4", "test_v5", "test_v6", "test_v7", "test_v8", "test_e2e"],
                           cwd=ab.ROOT, env=env, capture_output=True, timeout=300)
    (evidence / "tests.log").write_bytes(safe_log(tests.stdout+tests.stderr))
    tests.check_returncode()
    # The paid subprocess has no test-only environment or callbacks.
    data = ab.ROOT / "public_test"
    if script.read_bytes() != ab.materialize(args.version) or ab.public_digest(data) != ab.PUBLIC_SHA:
        raise RuntimeError("Frozen inputs changed during rehearsal")
    csv_path = directory / "results.csv"
    run_once(directory, [sys.executable, "-u", str(script), "--data-folder", str(data),
                         "--output", str(csv_path)], mode="live")
    finish(directory, csv_path, json.loads((data / "questions.json").read_text()))
    print(f"Teacher CSV verified: {csv_path}")


if __name__ == "__main__":
    main()
