import json,csv,hashlib,os,subprocess,sys
from collections import Counter
from pathlib import Path
import run_ablation as ab
work=Path(sys.argv[1]); out=Path('runs/V3b-live-01');base=Path('runs')
def read(path):return json.loads(path.read_text())
def ids(path):return {r['id']:r for r in map(json.loads,path.read_text().splitlines())}
def csvout(path,rows):
 with path.open('x',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
history=read(work/'history.json')
assert all(ab.digest(Path(n).read_bytes())==v for n,v in history.items())
assert ab.materialize('V1')==Path('hw4.py').read_bytes()
teacher=subprocess.check_output(['git','show',ab.TEACHER_COMMIT+':hw4.py'])
assert ab.digest(teacher)==ab.TEACHER_SHA and ab.PUBLIC_SHA==ab.public_digest(Path('public_test'))
os.environ['PYTHON_DOTENV_DISABLED']='1';sys.addaudithook(ab.offline_guard)
rows=[]; each={};rank={};legends={'B0':'指定基线','V1':'表格序列化','V2':'结构感知切块（独立负面实验）','V3a':'问题解析（与检索解耦）','V3b':'文档主体身份过滤'}
for v in legends:
 live=base/('B0-live-02' if v=='B0' else v+'-live-01');off=base/(v+'-offline-01')
 s=read(live/'independent_review.json'); o=read(off/'offline_summary.json');each[v]=ids(live/'per_question_review.jsonl');rank[v]=ids(off/'offline_top5.jsonl')
 gen=s['usage']['generator'];cfg=s['config'];source=ab.materialize(v); hw=ab.load_candidate(source)
 assert source==(live/'hw4.py').read_bytes() and ab.protected(source)==ab.protected(teacher)
 if v.startswith('V3'):
  q=read(off/'query_audit.json')['summary'];test=(live/'SIMULATION_ONLY/tests.log').read_text();n=52 if v=='V3a' else 61
  assert f'Ran {n} tests' in test and '\nOK' in test
  assert not s['api_error_question_ids'] and not s['empty_answers'] and gen['llm_calls']==60 and s['unique_ids']==60
  assert s['usage']['student']['llm_calls']==0 and cfg==o['config'] and o['points']['4'] is None
  assert cfg['splitter']==read(base/'V1-live-01/preflight.json')['config']['splitter']
  freeze=read(live/'freeze.json')
  launcher=Path('run_e2e.py').read_bytes()
  if v=='V3a':launcher=launcher.replace(b'"test_v3a", "test_v3b",',b'"test_v3a",')
  assert ab.digest(launcher)==freeze['launcher_sha256']
  (live/'launcher_snapshot.py').write_bytes(launcher)
  simulation=live/'SIMULATION_ONLY/simulated-success/SIMULATED_predictions.csv'
  assert len(list(csv.DictReader(simulation.open())))==60
  checks=dict(version=v,parent=cfg['parent'],config=cfg,canonical_config_sha256=ab.digest(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()),
              protected_bytes=len(ab.protected(source)),teacher_sha256=ab.TEACHER_SHA,teacher_commit=ab.TEACHER_COMMIT,protected_sha256=ab.PROTECTED_SHA,
              public_sha256=ab.PUBLIC_SHA,student_sha256=ab.VERSIONS[v],assembled_sha256=ab.digest(source),historical_files_verified=len(history),
              original_results_sha256=ab.digest((live/'results.csv').read_bytes()),dependencies=o['dependencies'],numpy=o['numpy'],python=o['python'],
              preflight=dict(key_present=True,env_tracked=False,pip_check='passed',tls='TLSv1.3; unauthenticated HEAD returned 401 before V3a'),
              tests=n,simulation_rows=60,reconstructed_ranks=300,http_attempts=None,invoice=None,teacher_max_retries=3)
  (live/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')
 else:
  assert all(z['parsed']=={} for z in rank[v].values())
  q=dict.fromkeys(['companies','fiscal_year','doc_type','all_fields'],0)
 rows.append(dict(version=v,parent=cfg.get('parent'),change=legends[v],**{'task_'+k:v for k,v in s['points'].items()},
                  total_75=s['total_out_of_75'],hits=o['hits'],answerable=46,recall=s['recall_at_5'],correct=s['correct'],questions=60,accuracy=s['accuracy'],
                  kept=s['kept'],rejected=s['rejected'],parse_enabled=cfg['parse_enabled'],**{f'parse_{k}_correct':q[k] for k in ('companies','fiscal_year','doc_type','all_fields')},
                  **{f'{k}_correct':s['by_category'][k]['correct'] for k in ('fact','table','comparison','unanswerable')},
                  **{f'{k}_hits':s['by_category'][k]['hits'] for k in ('fact','table','comparison')},
                  chunks=o['chunks'],generator_calls=gen['llm_calls'],student_calls=s['usage']['student']['llm_calls'],input_tokens=gen['llm_input_tokens'],output_tokens=gen['llm_output_tokens'],
                  estimated_usd=gen['cost_usd'],wall_seconds=s['execution']['wall_seconds'],logged_api_errors=len(s['api_error_question_ids'])))
csvout(out/'ablation.csv',rows)
for v,prior in [('V3a','V1'),('V3b','V3a')]:
 paired=[];aligned=0
 for k,r in each[v].items():
  prev=each[prior][k]
  def prompt(ver):
   record=rank[ver][k];chunks=[hw.Document(page_content=c['page_content'],metadata=c['metadata']) for c in record['top_chunks']]
   return hw.GENERATOR_PROMPT.format(question=record['question'],context=hw.format_context(chunks))
  p1,p2=prompt(prior),prompt(v)
  aligned+=p1==p2
  paired.append(dict(id=k,category=r['category'],question=r['question'],expected=r['expected'],parent=prior,current=v,parent_answer=prev['prediction'],current_answer=r['prediction'],
     parent_correct=prev['correct'],current_correct=r['correct'],parent_hit=prev['hit'],current_hit=r['hit'],parent_group_hits=prev['group_hits'],current_group_hits=r['group_hits'],
     identical_generator_prompt=p1==p2,parent_prompt_sha256=ab.digest(p1.encode()),current_prompt_sha256=ab.digest(p2.encode())))
 csvout(base/(v+'-live-01')/'paired_questions.csv',paired)
 print(v,'identical prompts',aligned)
 if v=='V3a': assert aligned==60
assert ab.protected(ab.materialize('V3b'))==ab.protected(teacher) and len(ab.protected(teacher))==20449
# Retain the selected experiment as the normal submission entry point.
p=Path('hw4.py'); tmp=Path('hw4.py.selecting')
with tmp.open('xb') as f:f.write(ab.materialize('V3b'))
os.replace(tmp,p)
print('root selected',ab.digest(p.read_bytes()))
