"""Offline field- and candidate-level checks on saved V3 retrieval records."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_ablation as ab


def read_lines(path):
    return {r["id"]: r for r in map(json.loads,path.read_text().splitlines())}


def audit(version):
    os.environ["PYTHON_DOTENV_DISABLED"]="1"
    sys.addaudithook(ab.offline_guard)
    hw = ab.load_candidate(ab.materialize(version))
    runs = ab.ROOT/"runs"
    parent = hw.EXPERIMENT_CONFIG["parent"]
    folder = runs/(version+"-offline-01")
    reference = read_lines(runs/(parent+"-offline-01")/"offline_top5.jsonl")
    current = read_lines(folder/"offline_top5.jsonl")
    corpus = hw.load_corpus(ab.ROOT/"public_test/corpus")
    chunks = [c for f in sorted(corpus) for c in hw.chunk_document(f,corpus[f])]
    gold = hw.load_json(ab.ROOT/"public_test/ground_truth.json")
    whole = {hw.company_key(c.metadata["company"]) for c in chunks}
    assert gold.keys() == current.keys() == reference.keys()
    counts = Counter()
    details=[]
    for qid,row in current.items():
        before=reference[qid]
        p=row["parsed"]; expected=gold[qid]["query"]
        names={hw.company_key(n) for n in expected["companies"]}
        actual={hw.company_key(n) for n in p["companies"]}
        fields={"companies":actual==names,"fiscal_year":p["fiscal_year"]==expected["fiscal_year"],
                "doc_type":p["doc_type"]==expected["doc_type"]}
        assert round(sum(fields.values())/3,3)==row["parse_score"]==round(hw.parse_score(p,gold[qid]),3)
        counts.update({k:int(v) for k,v in fields.items()})
        counts["all_fields"]+=all(fields.values())
        counts["identical_positions"]+=sum(x==y for x,y in zip(row["top_chunks"],before["top_chunks"]))
        groups=gold[qid]["evidence"]
        outsiders=[c["metadata"]["company"] for c in row["top_chunks"] if hw.company_key(c["metadata"]["company"]) not in names]
        counts["wrong_company_positions"]+=len(outsiders)
        counts["queries_with_wrong_company"]+=bool(outsiders)
        if groups:
            counts["answerable_wrong_company_positions"]+=len(outsiders)
            counts["answerable_with_wrong_company"]+=bool(outsiders)
        detail=dict(id=qid,question=row["question"],category=row["category"],parsed=p,expected=expected,
                    fields=fields,unknown_expected=sorted(names-whole),before_hit=before["retrieval_hit"],
                    after_hit=row["retrieval_hit"],wrong_company_positions=len(outsiders))
        if version=="V3a":
            assert row["top_chunks"]==before["top_chunks"] and row["retrieval_hit"]==before["retrieval_hit"]
        else:
            assert p==before["parsed"]
            scope,reason=hw._issuer_scope(chunks,row["question"])
            candidates=chunks if scope is None else [c for c in chunks if c.metadata.get("company") in scope]
            detail.update(scope=sorted(scope or ()),decision=reason,candidate_chunks=len(candidates),
                          candidate_documents=len({c.metadata["source"] for c in candidates}))
            counts["decision_"+reason]+=1
            if names-whole:
                counts["unknown_expected_questions"]+=1
                counts["unknown_filtered"]+=scope is not None
                counts["unknown_parsed_as_known"]+=bool(actual) and actual<=whole
            excluded=[]; blocked=[]
            for i,g in enumerate(groups):
                sources={f for f,value in g if any(c.metadata["source"]==f and hw.contains(c.page_content,value) for c in chunks)}
                kept_sources={f for f,value in g if any(c.metadata["source"]==f and hw.contains(c.page_content,value) for c in candidates)}
                excluded.extend(sorted(sources-kept_sources))
                if sources and not kept_sources: blocked.append(i)
            detail.update(excluded_evidence_sources=excluded,fully_excluded_groups=blocked)
            counts["questions_with_excluded_evidence_source"]+=bool(excluded)
            counts["questions_with_fully_excluded_group"]+=bool(blocked)
        details.append(detail)
    (folder/"query_audit.json").write_text(json.dumps(dict(summary=counts,questions=details),indent=2)+"\n")
    print(dict(counts))
    for d in details:
        errors={k:(d['parsed'][k],d['expected'][k]) for k,v in d['fields'].items() if not v}
        if errors:print(d['id'],d['question'],errors)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("version",choices=["V3a","V3b"])
    audit(parser.parse_args().version)
