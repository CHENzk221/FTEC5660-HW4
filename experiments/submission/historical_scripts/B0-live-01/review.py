"""Offline review of the captured retrieval. Leaves absent live measures as JSON null."""
import hashlib
import importlib.util
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
run = Path(sys.argv[1]).resolve()
root = run.parent.parent
sys.path.insert(0, str(root))
import run_ablation as ab
sys.addaudithook(ab.offline_guard)
hw = ab.load_candidate((run / "hw4.py").read_bytes())
assert ab.materialize("B0") == (run/"hw4.py").read_bytes() == (root/"hw4.py").read_bytes()
assert ab.public_digest(root / "public_test") == ab.PUBLIC_SHA
load = lambda p: json.loads(p.read_text())
rows = lambda p: [json.loads(s) for s in p.read_text().splitlines()]
out = run / "independent_review.json"
assert not out.exists()
folder = root / "public_test"
corpus = hw.load_corpus(folder/"corpus")
questions = load(folder/"questions.json")
by_file = {f:hw.chunk_document(f, h) for f,h in corpus.items()}
all_chunks = [c for cs in by_file.values() for c in cs]
gold = load(folder/"ground_truth.json")
tables = load(folder/"tables.json")
docs = load(folder/"docs.json")
table_scores = [hw.table_score(hw.table_to_text(t["html"]), t) for t in tables]
doc_issues = {f:hw.document_problems(by_file[f], None, m, f) for f,m in docs.items()}
previous = {r["id"]:r for r in rows(root / "runs/B0-offline-01/offline_top5.jsonl")}
actual = {r["id"]:r for r in rows(run/"live_top5.jsonl")}
assert len(actual)==len(questions)==60 and actual.keys()==previous.keys()==questions.keys()==gold.keys()
categories = defaultdict(Counter)
comparisons = Counter()
availability = Counter()
seen = []
for k,q in questions.items():
    r=actual[k]
    assert r["question"]==q and r["top_chunks"]==previous[k]["top_chunks"] and r["valid"]==previous[k]["valid"]
    hits = r["top_chunks"]
    assert [c["rank"] for c in hits]==list(range(1,6))
    selected=[]
    for c in hits:
        chunk=by_file[c["metadata"]["source"]][c["chunk_in_source"]]
        assert chunk.page_content==c["page_content"] and chunk.metadata==c["metadata"]
        selected.append(chunk)
    g=gold[k]
    groups=g["evidence"]
    group_hit=[hw.retrieval_hit(selected,{"evidence":[group]}) for group in groups]
    possible=[hw.retrieval_hit(all_chunks,{"evidence":[group]}) for group in groups]
    score=round(hw.parse_score(hw.parse_query(q),g),3)
    hit=hw.retrieval_hit(selected,g) if groups else None
    assert hit==previous[k]["retrieval_hit"] and score==previous[k]["parse_score"]
    cat=g["category"]
    counts=categories[cat]
    counts["questions"]+=1
    counts["answered_by_nonempty_retrieval"]+=bool(selected)
    if groups:
        counts["hits"]+=int(hit)
    if len(groups)>1:
        comparisons[str(sum(group_hit))+"_groups_retrieved"]+=1
        sources={c.metadata["source"] for c in selected}
        coverage=sum(any(f in sources for f,v in group) for group in groups)
        comparisons[str(coverage)+"_groups_with_an_eligible_source"]+=1
    basis=("unanswerable_nonempty" if not groups else
           "all_evidence_in_top5" if hit else "evidence_unavailable_in_chunks" if not all(possible) else
           "evidence_available_outside_top5")
    availability[basis]+=1
    seen.append(dict(id=k,category=cat,question=q,retrieval_hit=hit,parse_score=score,
                     evidence_groups_in_top5=group_hit,evidence_groups_anywhere_in_chunks=possible,
                     evidence_diagnosis=basis,answer=None,correct=None))
positive=[r for r in seen if r["retrieval_hit"] is not None]
negative=[r for r in seen if r["retrieval_hit"] is None]
valid=mean(actual[r["id"]]["valid"] and bool(actual[r["id"]]["top_chunks"]) for r in positive)
kept=mean(bool(actual[r["id"]]["top_chunks"]) for r in positive)
rejected=mean(not actual[r["id"]]["top_chunks"] for r in negative)
recall=mean(x["retrieval_hit"] for x in positive)
points={"1.1": hw.POINTS["1.1"]*mean(table_scores),
        "1.2": hw.POINTS["1.2"]*mean(not v for v in doc_issues.values()),
        "2.1": hw.POINTS["2.1"]*valid, "2.2": hw.POINTS["2.2"]*mean(x["parse_score"] for x in seen),
        "2.3": hw.POINTS["2.3"]*hw.clip((recall-hw.RECALL_ZERO)/(hw.RECALL_FULL-hw.RECALL_ZERO)),
        "3": hw.POINTS["3"]*hw.clip(kept+rejected-1), "4": None}
events=Counter(e["event"] for e in rows(run/"transport.jsonl"))
assert events["generator_entry"]==60 and not (run/"results.csv").exists()
report=dict(status="incomplete; observer failed after generation pool and before CSV",
            execution=load(run/"execution.json"),counts=dict(events),max_client_retries=3,
            student_llm_calls=0,student_input_tokens=0,student_output_tokens=0,student_cost_usd=0,
            generator_logic_entries=60,http_attempts=None,successful_generator_responses=None,
            generator_input_tokens=None,generator_output_tokens=None,generator_cost_usd=None,
            runner_csv_available=False,points_reviewed=points,known_subtotal_out_of_55=sum(x for x in points.values() if x is not None),
            total_out_of_75=None,answer_accuracy=None,recall_at_5=recall,kept=kept,rejected=rejected,
            source_and_content_rank_agreement={"questions":60,"rank_positions":300,"mismatches":0},
            corpus_documents=len(docs),chunks=len(all_chunks),per_table_scores=table_scores,
            per_doc_failures={k:v for k,v in doc_issues.items() if v},categories={k:{**v,"correct":None,"accuracy":None} for k,v in categories.items()},
            comparison_coverage=comparisons,retrieval_diagnosis=availability,
            caveat="HTTP attempts were not successfully observed. Absence of events is not zero usage.")
out.write_text(json.dumps(report,indent=2)+"\n")
(run/"evidence_diagnosis.jsonl").write_text("".join(json.dumps(s,ensure_ascii=False)+"\n" for s in seen))
print(json.dumps(report,indent=1))
