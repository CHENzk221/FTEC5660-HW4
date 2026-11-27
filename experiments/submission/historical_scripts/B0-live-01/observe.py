"""Read-only observation of the frozen original runner. Never invokes a model directly."""
import importlib.util
import json
import os
import sys
import threading
from pathlib import Path
from time import monotonic

import httpx

run = Path(sys.argv[1]).resolve()
source = run / "hw4.py"
spec = importlib.util.spec_from_file_location("frozen_b0", source)
hw = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = hw
spec.loader.exec_module(hw)
sys.argv = [str(source), "--data-folder", str(run.parent.parent / "public_test"),
            "--output", str(run / "results.csv")]
target_line = next(i for i, line in enumerate(source.read_text().splitlines(), 1)
                   if line.lstrip().startswith("with ThreadPoolExecutor("))
monitor = sys.monitoring
tool_id = 3
monitor.use_tool_id(tool_id, "read_only_b0_observer")
lock = threading.Lock()
event_file = (run / "transport.jsonl").open("x", buffering=1)
start = monotonic()
transport_code = httpx.HTTPTransport.handle_request.__code__


def event(kind, **fields):
    with lock:
        event_file.write(json.dumps(dict(t=monotonic()-start, event=kind, **fields))+"\n")


def before_generation(code, line):
    if line != target_line:
        return
    loc = sys._getframe(1).f_locals
    ordinals = {id(c): i for chunks in loc["chunks_by_file"].values() for i, c in enumerate(chunks)}
    with (run / "live_top5.jsonl").open("x", encoding="utf-8") as f:
        for qid, question in loc["questions"].items():
            chunks = loc["retrieved"][qid]
            record = dict(id=qid, question=question, valid=loc["valid"][qid],
                          top_chunks=[dict(rank=i, chunk_in_source=ordinals[id(c)], metadata=c.metadata,
                                           page_content=c.page_content) for i, c in enumerate(chunks, 1)])
            f.write(json.dumps(record, ensure_ascii=False)+"\n")
    return monitor.DISABLE


def request_event(code, offset):
    if code is transport_code:
        request = sys._getframe(1).f_locals["request"]
        if request.method == "POST" and request.url.host == "api.deepseek.com":
            event("http_attempt", thread=threading.get_ident())
    else:
        event("generator_entry")


def status_event(code, offset, value):
    if code is transport_code and isinstance(value, httpx.Response):
        event("http_response", status=value.status_code, thread=threading.get_ident())


monitor.register_callback(tool_id, monitor.events.LINE, before_generation)
monitor.register_callback(tool_id, monitor.events.PY_START, request_event)
monitor.register_callback(tool_id, monitor.events.PY_RETURN, status_event)
monitor.set_local_events(tool_id, hw.main.__code__, monitor.events.LINE)
monitor.set_local_events(tool_id, hw.generate.__code__, monitor.events.PY_START)
monitor.set_local_events(tool_id, transport_code, monitor.events.PY_START | monitor.events.PY_RETURN)
hw.main()
event_file.close()
