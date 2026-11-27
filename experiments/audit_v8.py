"""Rebuild both frozen rankings before opening any labelled trace or evidence file."""
from collections import Counter
from pathlib import Path
import argparse
import json
import os
from statistics import quantiles
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_ablation as ab


def audit(destination, offline_run):
    os.environ["PYTHON_DOTENV_DISABLED"]="1"
    sys.addaudithook(ab.offline_guard)
    predicting=True
    def guard(event,args):
        if predicting:
            ab.prediction_guard(event,args)
    sys.addaudithook(guard)
    root=ab.ROOT
    data=root/"public_test"
    versions=("V7","V8")
    modules=[ab.load_candidate(ab.materialize(v)) for v in versions]
    parent,child=modules
    corpus=parent.load_corpus(data/"corpus")
    pools=[[c for name in sorted(corpus) for c in h.chunk_document(name,corpus[name])] for h in modules]
    chunks=pools[1]
    assert len(chunks)==330 and max(len(c.page_content) for c in chunks)<=1500
    assert [(c.page_content,c.metadata) for c in chunks]==[(c.page_content,c.metadata) for c in pools[0]]
    indexes=[h.build_index(cs) for h,cs in zip(modules,pools)]
    lookup=[{id(c):i for i,c in enumerate(cs)} for cs in pools]
    records={}
    for k,q in parent.load_json(data/"questions.json").items():
        parsed=child.parse_query(q)
        assert parsed==parent.parse_query(q)
        scope,mode=child._issuer_scope(chunks,q)
        assert (scope,mode)==parent._issuer_scope(pools[0],q)
        reason=child._abstention(chunks,q)
        assert reason==parent._abstention(pools[0],q)
        rejected=reason not in {"KEEP","UNCERTAIN"}
        candidates=[i for i,c in enumerate(chunks) if scope is None or c.metadata["company"] in scope]
        raw=[model.get_scores(q.lower().split()) for _,model in indexes]
        assert (raw[0]==raw[1]).all()
        quant=quantiles([raw[1][i] for i in candidates],n=10,method="inclusive")
        spread=quant[-1]-quant[0]
        intent=child._row_intent(q,parsed) if scope and not rejected else None
        request=child._year_request(q,parsed)
        scores=[]
        strengths={}
        matched=set()
        for i in candidates:
            c=chunks[i]
            parent_terms=parent._year_match(c.page_content,request)
            strength,_=child._year_match(c.page_content,request)
            assert parent_terms[0]==strength
            strengths[i]=strength
            wt=child.TYPE_WEIGHTS.get(parsed["doc_type"],0) if parsed["companies"] and c.metadata["doc_type"]==parsed["doc_type"] else 0
            base=(raw[1][i]+wt*spread)+child.YEAR_WEIGHT*spread*strength
            witness=child._row_witness(c.page_content,intent)
            if witness:
                matched.add(i)
            bonus=child._ROW_WEIGHT*spread if witness else 0.
            scores.append(dict(id=i,company=c.metadata["company"],source=c.metadata["source"],bm25=raw[1][i],
                         type_bonus=wt*spread,year_bonus=child.YEAR_WEIGHT*spread*strength,parent_score=base,
                         row_bonus=bonus,row_witness=witness,score=base+bonus))
        orders=[sorted(scores,key=lambda s:s[name],reverse=True) for name in ("parent_score","score")]
        ids=[[s["id"] for s in order] for order in orders]
        assert ids[0]==parent._type_order(chunks,candidates,raw[0],parsed,strengths)
        assert ids[1]==child._type_order(chunks,candidates,raw[1],parsed,strengths,matched)
        pair=mode=="union" and len(scope)==2 and parent._two_issuer_choice(q,parsed["companies"])
        tops=[]
        prompts=[]
        for v,h,cs,index,by_id,order in zip(versions,modules,pools,indexes,lookup,orders):
            seats=Counter()
            for rank,s in enumerate(order,1):
                seats[s["company"]]+=1
                s[v+"_rank"]=rank
                s[v+"_issuer_rank"]=seats[s["company"]]
            selected=[s["id"] for s in order]
            if pair:
                selected=h._allocate_pair(cs,selected)
            found=h.retrieve(index,q)
            top=[by_id[id(c)] for c in found]
            assert top==([] if rejected else selected[:5])
            tops.append(top)
            prompts.append(ab.digest(h.GENERATOR_PROMPT.format(question=q,context=h.format_context(found)).encode()) if found else None)
        records[k]=dict(question=q,parsed=parsed,scope=mode,decision=reason,rejected=rejected,quota=pair,
                        intent=([*intent[:3],sorted(intent[3]),*intent[4:]] if intent else None),spread=spread,
                        scores=scores,V7_ids=tops[0],V8_ids=tops[1],prompt_sha256=prompts)
    predicting=False
    historical=json.loads((root/"runs/V6-offline-01/audit.json").read_text())
    gold=parent.load_json(data/"ground_truth.json")
    for ver in versions:
        path=(offline_run if ver=="V8" else root/"runs/V7-offline-01")/"offline_top5.jsonl"
        for t in map(json.loads,path.read_text().splitlines()):
            k=t["id"];r=records[k]
            ids=r[ver+"_ids"]
            assert [(chunks[i].metadata,chunks[i].page_content) for i in ids]==[(c["metadata"],c["page_content"]) for c in t["top_chunks"]]
            r[ver+"_hit"]=t["retrieval_hit"]
            r["category"]=t["category"]
    for k,r in records.items():
        old={z["chunk_id"]:z for z in historical[k]["scores"]}
        assert old.keys()=={s["id"] for s in r["scores"]}
        for s in r["scores"]:
            z=old[s["id"]]
            assert (s["bm25"],s["type_bonus"],s["year_bonus"],s["parent_score"])==(z["raw_bm25"],z["V4_type_bonus"],z["V5_year_bonus"],z["V5_score"])
        r["groups"]=[]
        for group in gold[k]["evidence"]:
            good=[s for s in r["scores"] if child.retrieval_hit([chunks[s["id"]]],{"evidence":[group]})]
            g=dict(evidence=group)
            for ver in versions:
                best=min(good,key=lambda s:s[ver+"_rank"])
                g[ver]=dict(best_rank=best[ver+"_rank"],issuer_rank=best[ver+"_issuer_rank"],source=best["source"],
                            selected=[s["id"] for s in good if s["id"] in r[ver+"_ids"]])
            r["groups"].append(g)
        if r["groups"]:
            for ver in versions:
                assert r[ver+"_hit"]==all(g[ver]["selected"] for g in r["groups"])
    with destination.open("x") as f:
        json.dump(records,f,ensure_ascii=False,indent=2)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--offline-run",type=Path,default=ab.ROOT/"runs/V8-offline-02")
    args=parser.parse_args()
    audit(args.destination,args.offline_run)
