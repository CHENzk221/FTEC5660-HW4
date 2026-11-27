"""One launch only. Preserve unbuffered output and enforce the 30-minute wall-time limit."""
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

here = Path(__file__).resolve().parent
run = Path(sys.argv[1]).resolve()
clock = lambda: datetime.now(ZoneInfo("Asia/Hong_Kong")).isoformat()
with (run / "started.json").open("x") as f:
    json.dump({"start_hkt":clock(), "max_wall_seconds":1800}, f)
start = time.perf_counter()
err = threading.Event()
raw_redacted = False
with (run / "runner.log").open("xb") as log:
    proc = subprocess.Popen([sys.executable, "-u", str(here / "observe.py"), str(run)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    def capture():
        global raw_redacted
        errors = 0
        for line in proc.stdout:
            if b"Generator failed on" in line:
                errors += 1
                if errors >= 3 or any(p in line.lower() for p in (b"authentication",b"insufficient balance",b"unauthorized")):
                    err.set()
            safe = re.sub(rb"(?i)(?:sk-[a-z0-9_-]{8,}|bearer\s+[a-z0-9._-]{6,})",b"[REDACTED]",line)
            if b"authorization:" in safe.lower() or b"api_key=" in safe.lower():
                safe=b"[Sensitive diagnostic omitted]\n"
            raw_redacted |= safe!=line
            log.write(safe)
            log.flush()
    thread = threading.Thread(target=capture)
    thread.start()
    reason = "completed"
    path = run / "transport.jsonl"
    while proc.poll() is None:
        statuses=[]
        if path.exists():
            for line in path.read_bytes().splitlines():
                try:
                    ev=json.loads(line)
                except ValueError:
                    continue
                if ev["event"]=="http_response":
                    statuses.append(ev["status"])
        if time.perf_counter()-start>=1800:
            reason="timeout"
        elif err.is_set() or any(s in (401,402,403) for s in statuses) or (len(statuses)>=8 and all(s>=400 for s in statuses[-8:])):
            reason="persistent or definitive API errors"
        if reason!="completed":
            os.killpg(proc.pid,signal.SIGKILL)
            break
        time.sleep(.15)
    proc.wait()
    thread.join()
    if proc.returncode and reason=="completed":
        reason="runner exited with error"
result=dict(end_hkt=clock(),wall_seconds=time.perf_counter()-start,returncode=proc.returncode,reason=reason,
            runner_log_redacted=raw_redacted)
(run/"execution.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result))
