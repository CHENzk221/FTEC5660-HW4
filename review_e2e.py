"""Independently score an existing teacher CSV using the frozen, deterministic retrieval version."""
import argparse
import ast
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import run_ablation as ab
from run_e2e import validate_csv


def review(run, reference):
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    sys.addaudithook(ab.offline_guard)
    pins = json.loads((run / "freeze.json").read_text())
    source = (run / "hw4.py").read_bytes()
    data = ab.ROOT / "public_test"
    assert source == ab.materialize(pins["version"])
    assert ab.digest(source) == pins["assembled_sha256"] and ab.public_digest(data) == ab.PUBLIC_SHA
    hw = ab.load_candidate(source)
    questions = hw.load_json(data/"questions.json")
    pred = ab.predict(hw, hw.load_corpus(data/"corpus"), questions)
    rows = validate_csv(run/"results.csv", questions)
    gold = hw.load_json(data/"ground_truth.json")
    tables = hw.load_json(data/"tables.json")
    docs = hw.load_json(data/"docs.json")
    by_file = pred["by_file"]
    all_chunks = [c for group in by_file.values() for c in group]
    chunk_no = {id(c):i for cs in by_file.values() for i,c in enumerate(cs)}
    old = {r["id"]:r for r in map(json.loads,reference.read_text().splitlines())}
    assert old.keys() == questions.keys() == gold.keys() and docs.keys() == by_file.keys()
    by_category = defaultdict(Counter)
    confusion, causes = Counter(), Counter()
    audits, ranks, parser_scores = [], [], []
    log = (run/"runner.log").read_text()
    failed = set(re.findall(r"Generator failed on (\S+):", log))
    for row in rows:
        k = row["id"]
        g = gold[k]
        chunks = pred["rankings"][k]
        ordered = [dict(rank=i, chunk_in_source=chunk_no[id(c)], metadata=c.metadata,
                        page_content=c.page_content) for i,c in enumerate(chunks,1)]
        assert ordered == old[k]["top_chunks"]
        ranks.append(dict(id=k, top_chunks=ordered))
        assert row["retrieved"] == ";".join(sorted({c.metadata["source"] for c in chunks}))
        assert row["valid"] == str(pred["valid"][k])
        parsed = json.loads(row["parsed"])
        assert parsed == pred["parsed"][k]
        parser_scores.append(round(hw.parse_score(parsed,g),3))
        assert parser_scores[-1] == float(row["parse_score"])
        groups = g["evidence"]
        hit = hw.retrieval_hit(chunks,g) if groups else None
        assert row["retrieval_hit"] == (str(hit) if groups else "")
        correct = hw.answer_correct(row["answer"],g)
        assert row["correct"] == str(correct) and row["category"] == g["category"]
        if not correct:
            assert row["expected"] == str(g["answer"])
        group_hits = [hw.retrieval_hit(chunks, {"evidence":[grp]}) for grp in groups]
        group_available = [hw.retrieval_hit(all_chunks, {"evidence":[grp]}) for grp in groups]
        if k in failed:
            cause = "generator_exception"
        elif not groups:
            cause = "unanswerable_correct" if correct else "unsupported_answer"
        elif hit:
            cause = "hit_correct" if correct else "hit_wrong_answer"
        elif correct:
            cause = "miss_correct_answer"
        else:
            cause = "evidence_missing_from_chunks" if not all(group_available) else "evidence_outside_top5"
        confusion[f"{hit}/{correct}"] += 1
        causes[cause] += 1
        counts = by_category[g["category"]]
        counts["questions"] += 1
        counts["correct"] += int(correct)
        counts["hits"] += int(bool(hit))
        counts["answerable"] += int(bool(groups))
        audits.append(dict(id=k,question=row["question"],category=g["category"],prediction=row["answer"],
                           expected=g["answer"],correct=correct,hit=hit,group_hits=group_hits,
                           group_available=group_available,api_error=k in failed,diagnosis=cause))
    answerable = [r for r in rows if gold[r["id"]]["evidence"]]
    unanswerable = [r for r in rows if not gold[r["id"]]["evidence"]]
    recall = mean(r["retrieval_hit"]=="True" for r in answerable)
    kept = mean(bool(r["retrieved"]) for r in answerable)
    rejected = mean(not r["retrieved"] for r in unanswerable)
    accuracy = mean(r["correct"] for r in audits)
    fractions = {"1.1":mean(hw.table_score(hw.table_to_text(t["html"]),t) for t in tables),
                 "1.2":mean(not hw.document_problems(by_file[f],None,m,f) for f,m in docs.items()),
                 "2.1":mean(r["valid"]=="True" and bool(r["retrieved"]) for r in answerable),
                 "2.2":mean(parser_scores),
                 "2.3":hw.clip((recall-hw.RECALL_ZERO)/(hw.RECALL_FULL-hw.RECALL_ZERO)),
                 "3":hw.clip(kept+rejected-1), "4":accuracy}
    points = {k:hw.POINTS[k]*v for k,v in fractions.items()}
    for k,v in points.items():
        assert re.search(rf"^  Task {re.escape(k)}\s+{v:.2f} /",log,re.M)
    assert re.search(rf"^  Total\s+{sum(points.values()):.2f} / 75$",log,re.M)
    for counts in by_category.values():
        counts["accuracy"] = counts["correct"]/counts["questions"]
    usage = {name:ast.literal_eval(re.search(rf"^{label} usage: (.*)$",log,re.M)[1])
             for name,label in (("student","Your"),("generator","Generator"))}
    summary = dict(version=pins["version"],source_sha256=ab.digest(source),public_sha256=ab.PUBLIC_SHA,
                   config=hw.EXPERIMENT_CONFIG,questions=len(rows),unique_ids=len({r["id"] for r in rows}),
                   points=points,total_out_of_75=sum(points.values()),correct=sum(r["correct"] for r in audits),
                   accuracy=accuracy,recall_at_5=recall,kept=kept,rejected=rejected,by_category=by_category,
                   evidence_by_correctness=confusion,diagnosis_counts=causes,usage=usage,
                   logical_generator_calls=sum(bool(r["retrieved"]) for r in rows),http_attempts=None,
                   teacher_max_retries=3,api_error_question_ids=sorted(failed),
                   empty_answers=[r["id"] for r in rows if not r["answer"]],
                   reconstructed_rank_positions=sum(len(r["top_chunks"]) for r in ranks),
                   csv_sources_and_hit_flags_verified=len(rows),
                   ranking_provenance="Offline frozen-source reconstruction; teacher CSV only stores sorted unique sources.",
                   results_sha256=ab.digest((run/"results.csv").read_bytes()),
                   reference_ranking_sha256=ab.digest(reference.read_bytes()),
                   execution=json.loads((run/"execution.json").read_text()))
    for filename, items in (("offline_reconstructed_top5.jsonl",ranks),("per_question_review.jsonl",audits)):
        (run/filename).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in items))
    (run/"independent_review.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(f"Verified {len(rows)} rows, {summary['correct']} correct, {sum(points.values()):.2f}/75.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--offline-reference",type=Path,required=True)
    args=parser.parse_args()
    review(args.run, args.offline_reference)
