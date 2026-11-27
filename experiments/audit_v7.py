"""Audit an offline abstention run. No scoring labels are available while predicting."""
import argparse
from collections import Counter
from pathlib import Path
import csv
import json
import os
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_ablation as ab


def traces(path):
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}


def period_details(hw, chunks, question, parsed, scope):
    """Describe the frozen period gate's witnesses and conservative vetoes for offline diagnosis."""
    year = parsed["fiscal_year"]
    if not scope or len(scope) != 1 or not isinstance(year, int):
        return {}
    own = [c for c in chunks if c.metadata["company"] in scope]
    pattern = hw._issuer_pattern(parsed["companies"][0])
    peers = {c.metadata["source"] for c in chunks if c.metadata["company"] not in scope and pattern.search(c.page_content)}
    relevant = [c for c in chunks if c in own or c.metadata["source"] in peers]
    request = hw._year_request(question, parsed)
    target = re.compile(rf"(?<!\d){year}(?!\d)")
    printed = []
    contextual = []
    series = {}
    for c in relevant:
        for line in c.page_content.splitlines():
            if target.search(line) and not hw._GATE_BACKGROUND.fullmatch(line.strip()):
                printed.append([c.metadata["source"],line])
            match = hw._GATE_RELATIVE.search(line)
            if match:
                contextual.append([c.metadata["source"], match[0], line])
    if request:
        for c in own:
            for observed, regime, terms, strength, passage in hw._local_periods(c.page_content):
                if strength==1 and regime=="actual" and terms and terms<=request[2]:
                    series.setdefault(passage.partition("|")[0].strip(),set()).add(observed)
    return dict(peer_sources=sorted(peers),body_year_examples=printed[:2],relative_examples=contextual[:2],
                printed_metric_years={k:sorted(v) for k,v in series.items()})


def audit(output):
    os.environ["PYTHON_DOTENV_DISABLED"]="1"
    sys.addaudithook(ab.offline_guard)
    predicting = True
    def guard(event,args):
        if predicting:
            ab.prediction_guard(event,args)
    sys.addaudithook(guard)
    root=ab.ROOT
    data=root/"public_test"
    versions=["V6","V7"]
    h6,h7=[ab.load_candidate(ab.materialize(v)) for v in versions]
    corpus=h6.load_corpus(data/"corpus")
    pools=[[c for source in sorted(corpus) for c in h.chunk_document(source,corpus[source])] for h in (h6,h7)]
    assert len(pools[0])==330 and max(len(c.page_content) for c in pools[0])<=1500
    assert [(c.page_content,c.metadata) for c in pools[0]]==[(c.page_content,c.metadata) for c in pools[1]]
    indexes=[h.build_index(cs) for h,cs in zip((h6,h7),pools)]
    questions=h6.load_json(data/"questions.json")
    ids=[{id(c):i for i,c in enumerate(cs)} for cs in pools]
    records={}
    for key,q in questions.items():
        parsed=h7.parse_query(q)
        scope,mode=h7._issuer_scope(pools[1],q)
        found=[h.retrieve(index,q) for h,index in zip((h6,h7),indexes)]
        reason=h7._abstention(pools[1],q)
        numbers=[[by_id[id(c)] for c in docs] for by_id,docs in zip(ids,found)]
        rejected = reason not in {"KEEP","UNCERTAIN"}
        assert (not numbers[1])==rejected
        prompts=[h.GENERATOR_PROMPT.format(context=h.format_context(docs),question=q).encode() if docs else None
                 for h,docs in zip((h6,h7),found)]
        if not rejected:
            assert numbers[0]==numbers[1] and prompts[0]==prompts[1]
        records[key]=dict(question=q,reason=reason,rejected=rejected,parsed=parsed,scope_mode=mode,
                          scope_subjects=sorted(scope or []),V6_ids=numbers[0],V7_ids=numbers[1],
                          V6_prompt_sha256=ab.digest(prompts[0]),V7_prompt_sha256=ab.digest(prompts[1]) if prompts[1] else None,
                          period=period_details(h7,pools[1],q,parsed,scope))
    predicting=False
    saved=[traces(root/f"runs/{v}-offline-01/offline_top5.jsonl") for v in versions]
    missed=[]
    for k,row in records.items():
        for v,s,pool in zip(versions,saved,pools):
            y=s[k]
            assert [(pool[i].page_content,pool[i].metadata) for i in row[v+"_ids"]]==[(c["page_content"],c["metadata"]) for c in y["top_chunks"]]
            row[v+"_hit"]=y["retrieval_hit"]
            row["category"]=y["category"]
            row["answerable"]=y["answerable"]
        if row["V7_hit"] is False:
            missed.append(k)
    output.mkdir(exist_ok=False)
    (output/"decisions.json").write_text(json.dumps(records,indent=2,ensure_ascii=False))
    # V6's source-ranked diagnoses apply only when the complete original top five is identical.
    prior=root/"runs/V6-live-01/comparison/remaining_misses.csv"
    with prior.open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        assert not records[r["id"]]["rejected"] and records[r["id"]]["V6_ids"]==records[r["id"]]["V7_ids"]
    assert set(missed)=={r["id"] for r in rows}
    (output/"remaining_misses.csv").write_bytes(prior.read_bytes())
    print(Counter(r["reason"] for r in records.values()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    audit(parser.parse_args().output)
