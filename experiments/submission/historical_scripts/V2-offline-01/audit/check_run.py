"""Local provenance and freeze checks, plus an unauthenticated HTTPS HEAD."""
import json, os, subprocess, sys, ssl
from pathlib import Path
from collections import Counter
from dotenv import load_dotenv
from bs4 import BeautifulSoup, NavigableString, CData
import httpx
sys.path.insert(0,str(Path.cwd()))
import run_ablation as ab
out=Path(sys.argv[1])
ref=json.loads((out/'history.json').read_text())
assert all(ab.digest(Path(p).read_bytes())==v for p,v in ref.items())
original=subprocess.check_output(['git','show',ab.TEACHER_COMMIT+':hw4.py'])
assert ab.digest(original)==ab.TEACHER_SHA
f=Path('public_test')
assert ab.public_digest(f)==ab.PUBLIC_SHA
assert not subprocess.check_output(['git','ls-files','--','.env','.venv'])
assert subprocess.run(['git','check-ignore','-q','.env']).returncode==0
env_hidden=not bool(os.getenv('PYTHON_DOTENV_DISABLED'))
assert env_hidden
load_dotenv('.env')
assert bool(os.getenv('DEEPSEEK_API_KEY','').strip())
assert not any(os.getenv(n,'').lower() in ('1','true') for n in ('LANGCHAIN_TRACING_V2','LANGSMITH_TRACING','LANGCHAIN_TRACING','LANGSMITH_TRACING_V2'))
assert not any(os.getenv(n) for n in ('DEEPSEEK_API_BASE','DEEPSEEK_BASE_URL','OPENAI_API_BASE','OPENAI_BASE_URL','SSLKEYLOGFILE'))
assert sys.version_info[:3]==(3,12,10)
assert Path(sys.prefix).resolve()==(ab.ROOT/'.venv').resolve()
subprocess.run([sys.executable,'-m','pip','check'],check=True,stdout=subprocess.DEVNULL)
handshake=ssl.create_default_context()
assert handshake.verify_mode==ssl.CERT_REQUIRED and handshake.check_hostname
with httpx.Client(timeout=12) as c:
 with c.stream('HEAD','https://api.deepseek.com/') as r:
  tls=dict(method='unauthenticated HEAD',host='api.deepseek.com',protocol=r.extensions['network_stream'].get_extra_info('ssl_object').version(),status=r.status_code)
assert tls['status']<500
os.environ['PYTHON_DOTENV_DISABLED']='1'
sys.addaudithook(ab.offline_guard)
corpus=None; sets={}; details={}; stats=Counter()
for v in ('B0','V1','V2'):
 source=ab.materialize(v)
 assert len(ab.protected(source))==20449 and ab.protected(source)==ab.protected(original)
 if v!='V2':
  old=(Path('runs')/('B0-live-02' if v=='B0' else 'V1-live-01')/'hw4.py')
  assert source==old.read_bytes()
 hw=ab.load_candidate(source)
 folder=Path('runs')/(v+'-offline-01')
 if corpus is None:
  corpus=hw.load_corpus(f/'corpus'); qs=hw.load_json(f/'questions.json')
 pred=ab.predict(hw,corpus,qs)
 summary,traces=ab.evaluate(hw,f,qs,pred)
 rows=[json.loads(l) for l in (folder/'offline_top5.jsonl').read_text().splitlines()]
 assert rows==traces
 orig_summary=hw.load_json(folder/'offline_summary.json')
 assert summary['points']==orig_summary['points'] and summary['hits']==orig_summary['hits']
 sets[v]=pred['by_file']
 details[v]=dict(rebuilt_rank_positions=sum(len(x['top_chunks']) for x in traces),hits=summary['hits'],lengths=sorted(len(x.page_content) for cs in pred['by_file'].values() for x in cs))
 if v=='V2':
  assert (ab.ROOT/'hw4.py').read_bytes()==source
  assert hw.LLM_MODEL=='deepseek-v4-flash'
  ref_deps=hw.load_json(Path('runs/V1-live-01/preflight.json'))
  assert all(orig_summary[k]==ref_deps[k] for k in ('python','dependencies','numpy'))
  cfg=hw.EXPERIMENT_CONFIG
  assert all(cfg[k]==ref_deps['config'][k] for k in cfg.keys()-{'version','parent','splitter'})
for name,html in corpus.items():
 cs=sets['V2'][name]
 assert all(c.metadata==sets['V1'][name][0].metadata for c in cs)
 bodies=[c.page_content for c in cs]; assert all(0<len(t)<=1500 for t in bodies)
 s=BeautifulSoup(html,'lxml')
 for tb in s.find_all('table'):
  tb.replace_with(NavigableString('\n'+hw.table_to_text(str(tb))+'\n'))
 universe=s.get_text()
 for line in (l.strip() for text in bodies for l in text.splitlines() if l.strip()):
  stats['chunk_lines_verified']+=1
  assert line in universe,(name,line)
 for n in s.find_all(string=True):
  if type(n) not in (NavigableString,CData) or any(p.name in ('script','style','template') for p in n.parents):continue
  for line in (l.strip() for l in str(n).splitlines() if l.strip()):
   stats['source_text_fragments_verified']+=1
   assert any(line in t for t in bodies),(name,line)
structure=json.loads((out/'V2_structure.json').read_text())
assert all(all(g['available']) for g in structure['questions']) and len(structure['questions'])==46
assert structure['counts']['missing_probes']==structure['counts']['missing_table_strings']==0
result=dict(historical_files_verified=len(ref),config=cfg,config_sha256=ab.digest(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()),
 protected_bytes=len(ab.protected(original)),teacher_commit=ab.TEACHER_COMMIT,teacher_sha256=ab.TEACHER_SHA,
 protected_sha256=ab.PROTECTED_SHA,public_sha256=ab.PUBLIC_SHA,assembled_sha256=ab.digest(source),student_sha256=ab.VERSIONS['V2'],
 dependencies=orig_summary['dependencies'],python=sys.version,numpy=orig_summary['numpy'],pip_check=True,key_present=True,env_tracked=False,tls=tls,teacher_max_retries=3,
 coverage=stats,builds=details)
(out/'preflight.json').write_text(json.dumps(result,indent=2)+'\n')
print(tls,stats,len(ref))
