"""Audit frozen public runs. Run from the project root with a fresh output folder."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
from statistics import quantiles
import sys

sys.path.insert(0,str(Path.cwd()))
import run_ablation as ab


def traces(path):
    return {r["id"]: r for r in map(json.loads,path.read_text().splitlines())}


def cross_year_cell(hw, chunk, printed, asked):
    if chunk.metadata["fiscal_year"] == asked or asked is None:
        return False
    for line in chunk.page_content.splitlines():
        for cell in line.split("|")[1:]:
            col, sep, val = cell.partition(":")
            if sep and re.search(rf"(?<!\d){asked}(?:[AE])?(?!\d)", col, re.I) and hw.contains(val,printed):
                return True
    return False


def audit(new_folder):
    os.environ["PYTHON_DOTENV_DISABLED"]="1"
    sys.addaudithook(ab.offline_guard)
    root=ab.ROOT
    parent,hw=[ab.load_candidate(ab.materialize(v)) for v in ("V4","V5")]
    corpus=parent.load_corpus(root/"public_test/corpus")
    pools=[[c for f in sorted(corpus) for c in h.chunk_document(f,corpus[f])] for h in (parent,hw)]
    before,chunks=pools
    assert [(c.page_content,c.metadata) for c in before]==[(c.page_content,c.metadata) for c in chunks]
    assert len(chunks)==330 and max(len(c.page_content) for c in chunks)<=1500
    models=[h.build_index(cs)[1] for h,cs in zip((parent,hw),pools)]
    question_map=parent.load_json(root/"public_test/questions.json")
    frozen= [traces(root/"runs"/(v+"-offline-01")/"offline_top5.jsonl") for v in ("V4","V5")]
    prior_diag=json.loads((root/"runs/V4-offline-01/V4_diagnosis.json").read_text())["questions"]
    predictions={}
    for k,q in question_map.items():
        p=hw.parse_query(q)
        assert p==parent.parse_query(q)
        scope,mode=hw._issuer_scope(chunks,q)
        assert (scope,mode)==parent._issuer_scope(before,q)
        allowed=[i for i,c in enumerate(chunks) if scope is None or c.metadata["company"] in scope]
        assert allowed==prior_diag[k]["scope_ids"]
        s1,s2=[m.get_scores(q.lower().split()) for m in models]
        assert (s1==s2).all()
        quant=quantiles([float(s2[i]) for i in allowed],n=10,method="inclusive")
        spread=quant[-1]-quant[0]
        request=hw._year_request(q,p)
        measures={i:hw._year_match(chunks[i].page_content,request) for i in allowed}
        detailed=[]; strengths={}
        for i in allowed:
            c=chunks[i];strength,witness=measures[i];strengths[i]=strength
            wt=parent.TYPE_WEIGHTS.get(p["doc_type"],0) if p["companies"] and c.metadata["doc_type"]==p["doc_type"] else 0
            base=float(s1[i])+spread*wt
            bump=hw.YEAR_WEIGHT*spread*strength
            detailed.append(dict(chunk_id=i,source=c.metadata["source"],report_year=c.metadata["fiscal_year"],
                       subject=c.metadata["company"],doc_type=c.metadata["doc_type"],raw_bm25=float(s1[i]),
                       V4_type_bonus=spread*wt,V4_score=base,strength=strength,V5_year_bonus=bump,
                       V5_score=base+bump,witness=witness))
        order=[sorted(detailed,key=lambda x:x[f"{v}_score"],reverse=True) for v in ("V4","V5")]
        ord_ids=[[x["chunk_id"] for x in items] for items in order]
        assert ord_ids[0]==parent._type_order(before,allowed,s1,p)==hw._type_order(chunks,allowed,s2,p)
        assert ord_ids[1]==hw._type_order(chunks,allowed,s2,p,strengths if request else None)
        for ids,ref in zip(ord_ids,frozen):
            assert [(chunks[i].page_content,chunks[i].metadata) for i in ids[:5]]==[(z["page_content"],z["metadata"]) for z in ref[k]["top_chunks"]]
        for version,order_items in zip(("V4","V5"),order):
            for rank,z in enumerate(order_items,1):z[version+"_rank"]=rank
        predictions[k]=dict(question=q,parsed=p,query_regime=request[1] if request else None,
                            scope=mode,candidates=detailed,top_ids=[a[:5] for a in ord_ids])
    # All rankings are fixed before loading the answer key; the following only annotates them.
    gold=hw.load_json(root/"public_test/ground_truth.json")
    questions={}
    for k,pred in predictions.items():
        g=gold[k];year=pred["parsed"]["fiscal_year"]; facts=[]
        for group in g["evidence"]:
            matched=[]
            for z in pred["candidates"]:
                i=z["chunk_id"];c=chunks[i]
                for f,val in group:
                    if c.metadata["source"]==f and hw.contains(c.page_content,val):
                        matched.append(dict(chunk_id=i,source=f,report_year=c.metadata["fiscal_year"],printed=val,
                          V4_rank=z["V4_rank"],V5_rank=z["V5_rank"],
                          direct_cross_year_cell=cross_year_cell(hw,c,val,year),
                          original_lines=[l for l in c.page_content.splitlines() if hw.contains(l,val)]))
                        break
            facts.append(matched)
        qs=dict(category=g["category"],question=pred["question"],parsed=pred["parsed"],facts=facts,
                V4_hits=frozen[0][k]["evidence_group_hits"],V5_hits=frozen[1][k]["evidence_group_hits"],
                V4_hit=frozen[0][k]["retrieval_hit"],V5_hit=frozen[1][k]["retrieval_hit"])
        for j,v in enumerate(("V4","V5")):
            top=sorted(pred["candidates"],key=lambda z:z[v+"_rank"])[:5]
            qs[v+"_top"]=top
            qs[v+"_cross_groups"]=[any(c["direct_cross_year_cell"] and c[v+"_rank"]<=5 for c in group) for group in facts]
            qs[v+"_best"]=[min(c[v+"_rank"] for c in group) for group in facts]
        questions[k]=qs
    new_folder.mkdir(exist_ok=False)
    for name,value in (("year_scores",predictions),("evidence",questions)):
        (new_folder/(name+".json")).write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n")
    hits=Counter((r["V4_hit"],r["V5_hit"]) for r in questions.values())
    print(hits,"; paired chunk and score checks passed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_folder",type=Path)
    audit(parser.parse_args().new_folder)
