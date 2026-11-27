"""Recompute V5/V6 scores without labels, then diagnose the two saved retrieval runs."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from statistics import quantiles
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_ablation as ab


def read(path):
    return json.loads(path.read_text())


def audit(output):
    os.environ['PYTHON_DOTENV_DISABLED'] = '1'
    sys.addaudithook(ab.offline_guard)
    versions = ['V5', 'V6']
    modules = [ab.load_candidate(ab.materialize(v)) for v in versions]
    parent, child = modules
    root = ab.ROOT
    corpus = parent.load_corpus(root/'public_test/corpus')
    pools = [[c for f in sorted(corpus) for c in h.chunk_document(f, corpus[f])] for h in modules]
    chunks = pools[0]
    assert len(chunks) == 330 and max(len(c.page_content) for c in chunks) <= 1500
    assert [(c.metadata,c.page_content) for c in chunks] == [(c.metadata,c.page_content) for c in pools[1]]
    models = [h.build_index(cs)[1] for h,cs in zip(modules,pools)]
    queries = read(root/'public_test/questions.json')
    saved = read(root/'runs/V5-offline-01/audit/year_scores.json')
    lookup = [{id(c):i for i,c in enumerate(pool)} for pool in pools]
    records = {}
    for k,q in queries.items():
        parsed = parent.parse_query(q)
        assert parsed == child.parse_query(q)
        scope,mode = parent._issuer_scope(chunks,q)
        assert (scope,mode) == child._issuer_scope(pools[1],q)
        candidates = [i for i,c in enumerate(chunks) if scope is None or c.metadata['company'] in scope]
        bm = [model.get_scores(q.lower().split()) for model in models]
        assert (bm[0] == bm[1]).all()
        deciles = quantiles([bm[0][i] for i in candidates], n=10, method='inclusive')
        spread = deciles[-1]-deciles[0]
        detail = []
        history = saved[k]['candidates']
        assert candidates == [z['chunk_id'] for z in history]
        for i,prior in zip(candidates,history):
            awards = []
            for h,pool in zip(modules,pools):
                c = pool[i]
                strength,_ = h._year_match(c.page_content,h._year_request(q,parsed))
                type_weight = h.TYPE_WEIGHTS[parsed['doc_type']] if parsed['companies'] and c.metadata['doc_type']==parsed['doc_type'] else 0
                awards.append((spread*type_weight,spread*h.YEAR_WEIGHT*strength))
            assert awards[0] == awards[1] == (prior['V4_type_bonus'],prior['V5_year_bonus'])
            assert bm[0][i] == prior['raw_bm25']
            score = (bm[0][i]+awards[0][0])+awards[0][1]
            assert score == prior['V5_score']
            detail.append(dict(prior))
        order = sorted(detail,key=lambda z:z['V5_rank'])
        assert order == sorted(detail,key=lambda z:z['V5_score'], reverse=True)
        counts = Counter()
        for z in order:
            counts[z['subject']] += 1
            z['within_company_rank'] = counts[z['subject']]
        tops = []
        prompts = []
        for h,pool,model,ids in zip(modules,pools,models,lookup):
            found = h.retrieve((pool,model),q)
            tops.append([ids[id(c)] for c in found])
            prompts.append(h.GENERATOR_PROMPT.format(context=h.format_context(found),question=q).encode())
        pair = mode=='union' and len(scope)==2 and child._two_issuer_choice(q,parsed['companies'])
        reserved = {z['chunk_id'] for z in order if z['within_company_rank'] <= 2} if pair else set()
        for z in order:
            if len(reserved) >= 5:
                break
            reserved.add(z['chunk_id'])
        assert tops[0] == [z['chunk_id'] for z in order[:5]]
        assert tops[1] == [z['chunk_id'] for z in order if z['chunk_id'] in reserved]
        if not pair:
            assert tops[0] == tops[1] and prompts[0]==prompts[1]
        records[k] = dict(question=q,parsed=parsed,quota_enabled=pair,scope_mode=mode,
            candidates_by_company=counts,V5_ids=tops[0],V6_ids=tops[1],
            V5_seats=Counter(chunks[i].metadata['company'] for i in tops[0]),
            V6_seats=Counter(chunks[i].metadata['company'] for i in tops[1]),
            identical_prompt=prompts[0]==prompts[1],prompt_sha256=list(map(ab.digest,prompts)),
            scores=order)
    # At this point all 120 rankings are fixed. Add teacher evidence and category only for diagnosis.
    gold = read(root/'public_test/ground_truth.json')
    for v in versions:
        path = root/f'runs/{v}-offline-01/offline_top5.jsonl'
        for trace in map(json.loads,path.read_text().splitlines()):
            k = trace['id']
            row = records[k]
            ids = row[v+'_ids']
            assert [(chunks[i].metadata,chunks[i].page_content) for i in ids] == [(c['metadata'],c['page_content']) for c in trace['top_chunks']]
            row[v+'_hit'] = trace['retrieval_hit']
    for k,row in records.items():
        row['category'] = gold[k]['category']
        by_id = {z['chunk_id']:z for z in row['scores']}
        row['groups'] = []
        for group in gold[k]['evidence']:
            matches = [i for i,c in enumerate(chunks) if child.retrieval_hit([c],{'evidence':[group]})]
            ranked = [z for z in row['scores'] if z['chunk_id'] in matches]
            assert ranked
            row['groups'].append(dict(allowed_evidence=group,
                best_global_rank=ranked[0]['V5_rank'], best_within_company=ranked[0]['within_company_rank'],
                best_source=ranked[0]['source'],best_doc_type=ranked[0]['doc_type'],best_report_year=ranked[0]['report_year'],
                qualified=[{'id':z['chunk_id'],'rank':z['V5_rank'],'within_company':z['within_company_rank'],
                    'subject':z['subject'],'source':z['source'],'fiscal_year':z['report_year']} for z in ranked],
                outside_scope=[i for i in matches if i not in by_id],
                selected={v:[i for i in row[v+'_ids'] if i in matches] for v in versions}))
        if row['groups']:
            for v in versions:
                assert row[v+'_hit']==all(g['selected'][v] for g in row['groups'])
    with output.open('x') as f:
        json.dump(records,f,ensure_ascii=False,indent=2)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    audit(parser.parse_args().output)
