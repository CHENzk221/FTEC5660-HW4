"""Task 5. Default: offline evaluation. --materialize only writes a standalone runner."""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import defaultdict
from importlib import metadata
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import ModuleType

ROOT = Path(__file__).resolve().parent
START = b"# Your code: add imports, constants and helper functions here.\n# " + b"=" * 77 + b"\n\n\n"
BOUNDARY = b"# " + b"=" * 77 + b"\n# Provided code below. Do not change it."
TEACHER_COMMIT = "89141195ffc63004dec6e8cac1d6ad19e7c862a4"
TEACHER_SHA = "355aa56d2fe21fc4e96d99232fbbdeb889baf52e059561003a6c7ba879b8d980"
PREFIX_SHA = "aebd59e3678d8cf877f0ba483ef470e146f0214cfa03e1c4ed2f41ce5b2d20e8"
PROTECTED_SHA = "0b580fdabae5fe69324d3bef62d82f418e8fe17b7155659c92bc198680fa0b2d"
PUBLIC_SHA = "3ee2990df2afe7a5684eab68576e544e165884a779ca6b3f74047aca3088e03a"
VERSIONS = {
    "V8": "1890b022e29da6d3e1a79a36d62d3a699ce6cd709b6d58a457c5f3e6da13418b",
    "V7": "5ee6ae10e8ff8964bd906302dfd7ffd5e25c35987b571603dd001b2ef6097e94",
    "V6": "1648dbafb412f71e1ffdb80b4ea06e9abf0f9e99f17aa99f11b18d44b08112d9",
    "V5": "f237f1a475193e0dadb43ed618d94754574c538bf539301087db98a4963c37d8",
    "V4": "336ced65de3e50359f8f5c6ebb04f3cb058b8eb6fb4f97ec1103f8bb0062b27b",
    "V3b": "8a540206321568a456b56be4871b68cfbc12896311e1b2fbcf6a4a28dde87875",
    "V3a": "6d14621617b0acfa876621ae60a661e21df6d67447776f83947ed668fb6f7791",
    "B0": "acf094ae66b7fb32dc8ac31ef20dd642e264e892d4796fe135d986ba05561d4c",
    "V1": "cfbc968193cbc17eff2a2ad13ca813c6668dd06355bee69cd97899cd75a23897",
    "V2": "4f34b29daeaf5894cb8eec71110ab11788b5c75913eb42ad5763677d92c8ab87",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def protected(source):
    if source.count(BOUNDARY) != 1:
        raise ValueError("Missing or duplicate teacher boundary")
    return source[source.index(BOUNDARY):]


def verify_shell(source):
    prefix, marker, _ = source.partition(START)
    if not marker or digest(prefix + marker) != PREFIX_SHA or digest(protected(source)) != PROTECTED_SHA:
        raise ValueError("Teacher prefix or protected code changed")
    return prefix + marker


def materialize(version):
    source = (ROOT / "hw4.py").read_bytes()
    prefix = verify_shell(source)
    snapshot = (ROOT / "experiments" / f"{version}.py").read_bytes()
    if digest(snapshot) != VERSIONS[version]:
        raise ValueError(f"{version} snapshot differs from the registered digest")
    assembled = prefix + snapshot + protected(source)
    verify_shell(assembled)
    return assembled


def offline_guard(event, args):
    if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo",
                 "subprocess.Popen", "os.system", "os.posix_spawn"}:
        raise PermissionError(f"Offline evaluation blocked {event}")
    if event == "open" and isinstance(args[0], (str, bytes)):
        if os.path.basename(os.fsdecode(args[0])) == ".env":
            raise PermissionError("Offline evaluation does not read .env")


def prediction_guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        if os.path.basename(os.fsdecode(args[0])) in {"docs.json", "tables.json", "ground_truth.json"}:
            raise PermissionError("Labels are only available after prediction")


def public_digest(folder):
    h = hashlib.sha256()
    inputs = list((folder / "corpus").glob("*.html"))
    inputs.extend(folder / name for name in ("questions.json", "docs.json", "tables.json", "ground_truth.json"))
    for path in sorted(inputs):
        h.update(path.relative_to(folder).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def canonical(result, by_text, limit):
    # Same validity and source disambiguation as the teacher runner, before grading.
    if not isinstance(result, (list, tuple)):
        return False, []
    valid = len(result) <= limit
    kept = []
    for chunk in result:
        matches = by_text.get(getattr(chunk, "page_content", None))
        if not matches:
            valid = False
            continue
        source = (getattr(chunk, "metadata", None) or {}).get("source")
        kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
    return valid, kept[:limit]


def predict(hw, corpus, questions):
    # Only raw inputs enter this stage. An implementation exception invalidates the run.
    by_file = {name: hw.chunk_document(name, corpus[name]) for name in sorted(corpus)}
    chunks = [c for group in by_file.values() for c in group
              if isinstance(c, hw.Document) and len(c.page_content) <= hw.MAX_CHUNK_CHARS]
    by_text = defaultdict(list)
    for c in chunks:
        by_text[c.page_content].append(c)
    parsed = {qid: hw.parse_query(q) for qid, q in questions.items()}
    start = perf_counter()
    index = hw.build_index(chunks)
    built = perf_counter()
    valid, rankings = {}, {}
    for qid, q in questions.items():
        valid[qid], rankings[qid] = canonical(hw.retrieve(index, q), by_text, hw.MAX_RETRIEVED)
    return dict(by_file=by_file, parsed=parsed, valid=valid, rankings=rankings,
                index_seconds=built-start, retrieval_seconds=perf_counter()-built)


def evaluate(hw, folder, questions, pred):
    gold = hw.load_json(folder / "ground_truth.json")
    docs = hw.load_json(folder / "docs.json")
    tables = hw.load_json(folder / "tables.json")
    by_file = pred["by_file"]
    if questions.keys() != gold.keys() or by_file.keys() != docs.keys():
        raise ValueError("Evaluation input/label keys differ")
    table_scores = [hw.table_score(hw.table_to_text(t["html"]), t) for t in tables]
    problems = {f: hw.document_problems(by_file[f], None, meta, f) for f, meta in docs.items()}
    chunk_ids = {id(c): i for group in by_file.values() for i, c in enumerate(group)}
    traces = []
    prompt_chars = 0
    for qid, q in questions.items():
        chunks = pred["rankings"][qid]
        label = gold[qid]
        groups = label["evidence"]
        parsed = pred["parsed"][qid]
        if chunks:
            prompt_chars += len(hw.GENERATOR_PROMPT.format(question=q, context=hw.format_context(chunks)))
        ranked = [dict(rank=i, chunk_in_source=chunk_ids[id(c)], metadata=c.metadata,
                       page_content=c.page_content) for i, c in enumerate(chunks, 1)]
        traces.append(dict(id=qid, question=q, category=label["category"], parsed=parsed,
                           parse_score=round(hw.parse_score(parsed, label), 3), valid=pred["valid"][qid],
                           answerable=bool(groups), retrieval_hit=hw.retrieval_hit(chunks, label) if groups else None,
                           evidence_group_hits=[hw.retrieval_hit(chunks, {"evidence": [g]}) for g in groups],
                           top_chunks=ranked))
    yes = [r for r in traces if r["answerable"]]
    no = [r for r in traces if not r["answerable"]]
    kept = mean(bool(r["top_chunks"]) for r in yes)
    rejected = mean(not r["top_chunks"] for r in no)
    recall = mean(r["retrieval_hit"] for r in yes)
    valid = mean(bool(r["top_chunks"]) and r["valid"] for r in yes)
    passed = mean(not p for p in problems.values())
    fractions = {"1.1": mean(table_scores), "1.2": passed, "2.1": valid,
                 "2.2": mean(r["parse_score"] for r in traces),
                 "2.3": hw.clip((recall-hw.RECALL_ZERO)/(hw.RECALL_FULL-hw.RECALL_ZERO)),
                 "3": hw.clip(kept+rejected-1)}
    lengths = [len(c.page_content) for items in by_file.values() for c in items]
    summary = dict(mode="offline", config=hw.EXPERIMENT_CONFIG,
                   documents=len(by_file), chunks=len(lengths), mean_chunk_chars=mean(lengths),
                   max_chunk_chars=max(lengths), questions=len(questions), answerable=len(yes),
                   hits=sum(r["retrieval_hit"] for r in yes), kept=kept, rejected=rejected, recall_at_5=recall,
                   parse_component="enabled" if hw.EXPERIMENT_CONFIG["parse_enabled"] else "N/A (disabled)",
                   table_scores=table_scores, document_problems={f:p for f,p in problems.items() if p},
                   points={**{k:hw.POINTS[k]*v for k,v in fractions.items()}, "4": None},
                   answer_accuracy=None, generator_status="not run", student_usage=hw.USAGE.summary(),
                   generator_usage=hw.GENERATOR_USAGE.summary(), prompt_characters=prompt_chars,
                   nonempty_requests_if_live=sum(bool(r["top_chunks"]) for r in traces),
                   index_seconds=pred["index_seconds"], retrieval_seconds=pred["retrieval_seconds"])
    return summary, traces


def load_candidate(source):
    hw = ModuleType("ablation_candidate")
    hw.__file__ = str(ROOT / "hw4.py")
    sys.modules[hw.__name__] = hw
    exec(compile(source, hw.__file__, "exec"), hw.__dict__)
    return hw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=VERSIONS, default="B0")
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--output-dir", type=Path, help="New directory for offline results")
    dest.add_argument("--materialize", type=Path, help="Write standalone source to a new file (no execution)")
    args = parser.parse_args()
    source = materialize(args.version)
    if args.materialize:
        if public_digest(ROOT / "public_test") != PUBLIC_SHA:
            raise ValueError("Public inputs or labels differ from the pinned data")
        args.materialize.parent.mkdir(parents=True, exist_ok=True)
        with args.materialize.open("xb") as f:
            f.write(source)
        return
    out = args.output_dir.resolve()
    if out.exists():
        parser.error("Use a new output directory")
    started = perf_counter()
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    sys.addaudithook(offline_guard)
    predicting = True

    def restrict_labels(event, args):
        if predicting:
            prediction_guard(event, args)

    sys.addaudithook(restrict_labels)
    hw = load_candidate(source)
    folder = ROOT / "public_test"
    questions = hw.load_json(folder / "questions.json")
    pred = predict(hw, hw.load_corpus(folder / "corpus"), questions)
    predicting = False
    if public_digest(folder) != PUBLIC_SHA:
        raise ValueError("Public inputs or labels differ from the pinned data")
    summary, traces = evaluate(hw, folder, questions, pred)
    direct_deps = (ROOT / "requirements.txt").read_text().splitlines()
    summary.update(teacher_commit=TEACHER_COMMIT, teacher_sha256=TEACHER_SHA,
                   protected_sha256=PROTECTED_SHA, public_data_sha256=PUBLIC_SHA,
                   snapshot_sha256=VERSIONS[args.version], assembled_sha256=digest(source),
                   python=sys.version, dependencies={p:metadata.version(p) for p in direct_deps if p},
                   numpy=metadata.version("numpy"), offline_seconds=perf_counter()-started)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        bundle = Path(staging) / "run"
        bundle.mkdir()
        (bundle / "offline_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        with (bundle / "offline_top5.jsonl").open("w", encoding="utf-8") as f:
            for record in traces:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        bundle.rename(out)
    print(f"{args.version} offline: {summary['hits']}/{summary['answerable']} hits; {out}")


if __name__ == "__main__":
    main()
