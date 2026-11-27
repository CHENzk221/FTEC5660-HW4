"""Explain saved public rankings after prediction. No model access or label-based ranking."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from statistics import quantiles
import sys

# The project is the working directory when running the audit.
sys.path.insert(0, str(Path.cwd()))
import run_ablation as ab


def traces(path):
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}


def diagnose(version, destination):
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    sys.addaudithook(ab.offline_guard)
    hw = ab.load_candidate(ab.materialize(version))
    data = ab.ROOT / "public_test"
    corpus = hw.load_corpus(data / "corpus")
    chunks = [c for f in sorted(corpus) for c in hw.chunk_document(f, corpus[f])]
    info = [(c.page_content, c.metadata) for c in chunks]
    chunk_hash = ab.digest(json.dumps(info, sort_keys=True, ensure_ascii=False).encode())
    index = hw.build_index(chunks)
    labels = hw.load_json(data / "ground_truth.json")
    saved = traces(ab.ROOT / "runs" / (version+"-offline-01") / "offline_top5.jsonl")
    questions = {}
    for qid, r in saved.items():
        q = r["question"]
        p = hw.parse_query(q)
        scope, mode = hw._issuer_scope(chunks, q)
        allowed = [i for i,c in enumerate(chunks) if scope is None or c.metadata["company"] in scope]
        scores = index[1].get_scores(q.lower().split())
        order = sorted(allowed, key=scores.__getitem__, reverse=True)
        deciles = quantiles([float(scores[i]) for i in allowed], n=10, method="inclusive")
        if version == "V4":
            order = hw._type_order(chunks, allowed, scores, p)
        top = order[:5]
        assert [(chunks[i].page_content, chunks[i].metadata) for i in top] == [
            (t["page_content"], t["metadata"]) for t in r["top_chunks"]]
        ranks = [(j, i, chunks[i].metadata["doc_type"]) for j,i in enumerate(order,1)]
        target = p["doc_type"]
        # At this point the full production ranking is fixed. Labels only annotate it.
        facts = []
        for group in labels[qid]["evidence"]:
            by_kind = defaultdict(list)
            dup = defaultdict(set)
            for j,i,k in ranks:
                c=chunks[i]
                for f,value in group:
                    if f == c.metadata["source"] and hw.contains(c.page_content, value):
                        by_kind[k].append(j)
                        dup[(c.metadata["company"], hw.squash(value))].add(k)
                        break
            facts.append(dict(ranks_by_type=dict(by_kind),
                              same_subject_fact_across_types=any(len(types)>1 for types in dup.values())))
        questions[qid] = dict(question=q,category=r["category"],target=target,scope=mode,
          subject_candidates=len(allowed),scope_ids=allowed,target_ranks=[j for j,i,k in ranks if k==target],
          top_ids=top,top_types=[chunks[i].metadata["doc_type"] for i in top],
          top_companies=[chunks[i].metadata["company"] for i in top],
          facts=facts,group_hits=r["evidence_group_hits"],hit=r["retrieval_hit"],
          raw_min=float(min(scores[i] for i in allowed)),raw_max=float(max(scores[i] for i in allowed)),
          p10=deciles[0],p90=deciles[-1],raw_top5_scores=[float(scores[i]) for i in top])
    result=dict(version=version,chunk_sha256=chunk_hash,chunks=len(chunks),questions=questions)
    with destination.open("x", encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version",choices=["V3b","V4"])
    parser.add_argument("new_output_file",type=Path)
    args=parser.parse_args()
    out=diagnose(args.version,args.new_output_file)
    misses=[r for r in out["questions"].values() if r["hit"] is False]
    print(len(misses),"misses; first target rank distribution:",dict(Counter(r["target_ranks"][0] for r in misses)))
