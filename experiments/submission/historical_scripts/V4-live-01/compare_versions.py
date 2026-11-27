"""Reconcile the two public runs after the teacher CSV is complete."""
import csv
import json
import os
from pathlib import Path
import sys
from collections import Counter

sys.path.insert(0,str(Path.cwd()))
import run_ablation as ab
os.environ['PYTHON_DOTENV_DISABLED']='1'
sys.addaudithook(ab.offline_guard)
root=Path('runs')
off=root/'V4-offline-01'
live=root/'V4-live-01'
hw=ab.load_candidate(ab.materialize('V4'))


def load(path):
    return json.loads(path.read_text())


def records(path):
    return {r['id']:r for r in map(json.loads,path.read_text().splitlines())}


def write_csv(path, rows):
    with path.open('x',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prompt(record):
    cs=[hw.Document(page_content=c['page_content'],metadata=c['metadata']) for c in record['top_chunks']]
    return hw.GENERATOR_PROMPT.format(context=hw.format_context(cs),question=record['question'])


def first_per_type(facts):
    return [{t:min(positions) for t,positions in f['ranks_by_type'].items()} for f in facts]


versions=['V3b','V4']
diag=[load(off/(v+'_diagnosis.json'))['questions'] for v in versions]
reviews=[records(root/(v+'-live-01')/'per_question_review.jsonl') for v in versions]
ranks=[records(root/(v+'-offline-01')/'offline_top5.jsonl') for v in versions]
pairs=[];misses=[]
for k,a in diag[0].items():
    b=diag[1][k]
    prev,now=[data[k] for data in reviews]
    prompts=[prompt(data[k]) for data in ranks]
    old_fact_ids={a['top_ids'][rank-1] for f in a['facts'] for positions in f['ranks_by_type'].values() for rank in positions if rank<=5}
    missing=sorted(old_fact_ids-set(b['top_ids']))
    pairs.append(dict(id=k,category=a['category'],question=a['question'],target_type=a['target'],
        V3b_first_target=a['target_ranks'][0],V4_first_target=b['target_ranks'][0],
        V3b_target_slots=a['top_types'].count(a['target']),V4_target_slots=b['top_types'].count(b['target']),
        V3b_hits=a['group_hits'],V4_hits=b['group_hits'],V3b_full_hit=a['hit'],V4_full_hit=b['hit'],
        displaced_evidence_chunk_ids=missing,V3b_answer=prev['prediction'],V4_answer=now['prediction'],expected=now['expected'],
        V3b_correct=prev['correct'],V4_correct=now['correct'],identical_prompt=prompts[0]==prompts[1],
        V3b_prompt_sha256=ab.digest(prompts[0].encode()),V4_prompt_sha256=ab.digest(prompts[1].encode())))
    if a['hit'] is False:
        misses.append(dict(id=k,question=a['question'],category=a['category'],target=a['target'],
             candidate_count=a['subject_candidates'],V3b_target_ranks=a['target_ranks'],
             V3b_top_types=a['top_types'],V3b_best_evidence_ranks_by_type=first_per_type(a['facts']),
             V3b_evidence_repeated_across_types=[f['same_subject_fact_across_types'] for f in a['facts']],
             V3b_top_companies=a['top_companies'],V4_first_target=b['target_ranks'][0],
             V4_top_types=b['top_types'],V4_best_evidence_ranks_by_type=first_per_type(b['facts']),
             V4_repaired=b['hit']))
write_csv(live/'paired_questions.csv',pairs)
write_csv(off/'V3b_misses.csv',misses)
s=load(live/'independent_review.json');o=load(off/'offline_summary.json');gen=s['usage']['generator']
assert s['unique_ids']==s['logical_generator_calls']==gen['llm_calls']==60 and not s['api_error_question_ids'] and not s['empty_answers']
assert s['usage']['student']['llm_calls']==0 and s['reconstructed_rank_positions']==300 and s['csv_sources_and_hit_flags_verified']==60
baseline=list(csv.DictReader((root/'V3b-live-01/ablation.csv').open(encoding='utf-8-sig')))
v3b=next(r for r in baseline if r['version']=='V3b')
# Query fields are frozen; compare all parsed records before carrying forward their field counts.
assert all(ranks[0][k]['parsed']==ranks[1][k]['parsed'] for k in ranks[0])
baseline.append(dict(version='V4',parent='V3b',change='文档类型软排序',**{'task_'+k:z for k,z in s['points'].items()},
    total_75=s['total_out_of_75'],hits=o['hits'],answerable=46,recall=s['recall_at_5'],correct=s['correct'],questions=60,accuracy=s['accuracy'],
    kept=s['kept'],rejected=s['rejected'],parse_enabled=True,**{k:v for k,v in v3b.items() if k.startswith('parse_') and k.endswith('_correct')},
    **{k+'_correct':s['by_category'][k]['correct'] for k in ('fact','table','comparison','unanswerable')},
    **{k+'_hits':s['by_category'][k]['hits'] for k in ('fact','table','comparison')},
    chunks=o['chunks'],generator_calls=gen['llm_calls'],student_calls=s['usage']['student']['llm_calls'],
    input_tokens=gen['llm_input_tokens'],output_tokens=gen['llm_output_tokens'],estimated_usd=gen['cost_usd'],
    wall_seconds=s['execution']['wall_seconds'],logged_api_errors=len(s['api_error_question_ids'])))
write_csv(live/'ablation.csv',baseline)
print('Matched prompts:',sum(r['identical_prompt'] for r in pairs),'with changed text:',sum(r['identical_prompt'] and r['V3b_answer']!=r['V4_answer'] for r in pairs))
for i,version in enumerate(versions):
    types=Counter(t for row in diag[i].values() for t in row['top_types'])
    print(version,types,'gold-containing chunks displaced:',sum(bool(r['displaced_evidence_chunk_ids']) for r in pairs) if i else '')
