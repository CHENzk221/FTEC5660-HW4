"""Read-only, post-retrieval diagnosis. Run from repository root with output folder."""
import json, csv, os, sys, re
from collections import Counter
from pathlib import Path
from statistics import mean, median
from bs4 import BeautifulSoup, NavigableString
sys.path.insert(0,str(Path.cwd()))
import run_ablation as ab
os.environ['PYTHON_DOTENV_DISABLED']='1'
sys.addaudithook(ab.offline_guard)
out=Path(sys.argv[1])
def load(path): return json.loads(Path(path).read_text())
def traces(path):return {r['id']:r for r in map(json.loads,Path(path).read_text().splitlines())}
def writecsv(name,rows):
 with (out/name).open('w',newline='',encoding='utf-8-sig') as f:
  writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
d=Path('public_test');qs=load(d/'questions.json');g=load(d/'ground_truth.json')
structures={v:load(out/(v+'_structure.json')) for v in ['V1','V2']}
cases={}; full_ranks={}; reviews={}; by_ver=[]; counts=Counter()
for v,live in [('B0','B0-live-02'),('V1','V1-live-01'),('V2','V2-live-01')]:
 hw=ab.load_candidate(ab.materialize(v)); corpus=hw.load_corpus(d/'corpus')
 by_file={f:hw.chunk_document(f,corpus[f]) for f in sorted(corpus)}
 chunks=[c for group in by_file.values() for c in group]; sizes=[len(c.page_content) for c in chunks]
 rr=Path('runs')/live
 rev=load(rr/'independent_review.json');reviews[v]=traces(rr/'per_question_review.jsonl')
 off=load(Path('runs')/(v+'-offline-01')/'offline_summary.json')
 gen=rev['usage']['generator']
 by_ver.append(dict(version=v,parent={'B0':'','V1':'B0','V2':'V1'}[v],change={'B0':'naive RAG','V1':'table serialization','V2':'chunking boundaries and in-document context'}[v],
       **{'task_'+k:round(x,6) for k,x in rev['points'].items()},total_75=round(rev['total_out_of_75'],6),recall_hits=off['hits'],answerable=46,
       recall=rev['recall_at_5'],correct=rev['correct'],questions=60,accuracy=rev['accuracy'],kept=rev['kept'],rejected=rev['rejected'],
       chunks=len(sizes),min_chars=min(sizes),mean_chars=mean(sizes),median_chars=median(sizes),max_chars=max(sizes),generator_calls=gen['llm_calls'],
       input_tokens=gen['llm_input_tokens'],output_tokens=gen['llm_output_tokens'],student_calls=rev['usage']['student']['llm_calls'],
       wall_seconds=rev['execution']['wall_seconds'],estimated_usd=gen['cost_usd']))
 if v=='B0':continue
 if v=='V1':
  for f,html in corpus.items():
   soup=BeautifulSoup(html,'lxml')
   table_ids={}
   for i,tb in enumerate(soup.find_all('table')):
    frag=NavigableString('\n'+hw.table_to_text(str(tb))+'\n')
    tb.replace_with(frag);table_ids[id(frag)]=i
   cursor=0; sec=None; spans=[]; parts=[]
   for n in soup.strings:
    st=str(n);parts.append(st)
    if n.parent.name in {'h1','h2','h3','h4','h5','h6'}:sec=id(n.parent)
    if st.strip():spans.append((cursor,cursor+len(st),sec,table_ids.get(id(n))))
    cursor+=len(st)
   text=''.join(parts); assert text==soup.get_text()
   last=-1
   for c in by_file[f]:
    a=text.index(c.page_content,last+1);b=a+len(c.page_content);last=a
    secs=set();tabs=set()
    for lo,hi,section,tab in spans:
     if lo<b and a<hi and text[max(lo,a):min(hi,b)].strip():
      if section is not None:secs.add(section)
      if tab is not None:tabs.add(tab)
    counts['V1_exact_mixed_sections']+=len(secs)>1;counts['V1_exact_multiple_tables']+=len(tabs)>1
 stats={r['id']:r for r in structures[v]['questions']};cases[v]=stats
 _,model=hw.build_index(chunks);full_ranks[v]={}
 for k,r in stats.items():
  terms=qs[k].lower().split();scores=model.get_scores(terms)
  order=sorted(range(len(chunks)),key=scores.__getitem__,reverse=True);groups=[]
  for grp in g[k]['evidence']:
   first=next((i,chunks[ix]) for i,ix in enumerate(order,1) if hw.retrieval_hit([chunks[ix]],{'evidence':[grp]}))
   pos,c=first
   words=set(c.page_content.lower().split())
   groups.append(dict(rank=pos,source=c.metadata['source'],query_tokens_found=sorted(set(terms)&words),query_tokens_absent=sorted(set(terms)-words)))
  assert all(x['rank']<=5 for x in groups)==r['hit']
  full_ranks[v][k]=groups
writecsv('ablation.csv',by_ver)
allpairs=[];misses=[]
for k,q in qs.items():
 a,b=(reviews[v][k] for v in ['V1','V2'])
 t1,t2=a['correct'],b['correct'];h1,h2=a['hit'],b['hit']
 pair=dict(id=k,category=b['category'],question=q,V1_hit=h1,V2_hit=h2,V1_group_hits=a['group_hits'],V2_group_hits=b['group_hits'],
           V1_correct=t1,V2_correct=t2,V1_answer=a['prediction'],V2_answer=b['prediction'],expected=b['expected'],V2_diagnosis=b['diagnosis'])
 allpairs.append(pair)
 if h1 is not False:continue
 s=cases['V1'][k];top=s['ranked_meta'][0]
 tags=[]
 if not any(top['company'].lower().startswith(company.lower()) for company in s['companies']):tags.append('首位公司非目标')
 if s['wanted_type'] and top['doc_type']!=s['wanted_type']:tags.append('首位类型与问题字段不同')
 if s['year'] and top['fiscal_year']!=s['year']:tags.append('首位报告年与提问期间不同')
 if any(ok and not hit for ok,hit in zip(s['eligible_source'],s['group_hits'])):tags.append('允许来源入选但未选到该证据块')
 if len(s['group_hits'])>1:tags.append('比较题命中'+str(sum(s['group_hits']))+'方')
 if not any(s['eligible_source']):tags.append('五块均非允许来源')
 for tag in tags:counts[tag]+=1
 misses.append(dict(id=k,category=s['category'],question=q,companies=' / '.join(s['companies']),asked_year=s['year'],asked_type=s['wanted_type'],
                   V1_diagnostic_observations='；'.join(tags),V1_eligible_source=s['eligible_source'],V1_group_hits=s['group_hits'],
                   V1_top5_sources=' '.join(x['source'] for x in s['ranked_meta']),V1_best_ranks=[x['rank'] for x in full_ranks['V1'][k]],
                   V1_evidence_query_tokens_absent=[x['query_tokens_absent'] for x in full_ranks['V1'][k]],V2_best_ranks=[x['rank'] for x in full_ranks['V2'][k]],V2_hit=h2))
writecsv('paired_questions.csv',allpairs); writecsv('V1_misses.csv',misses)
(out/'rank_diagnostics.json').write_text(json.dumps(dict(counts=counts,evidence_ranks=full_ranks),indent=2)+'\n')
print(counts)
for label, src in [('answer',[(r['V1_correct'],r['V2_correct'],r['id']) for r in allpairs]),('hit',[(r['V1_hit'],r['V2_hit'],r['id']) for r in allpairs if r['V1_hit'] is not None])]:
 for flags in [(True,True),(False,False),(True,False),(False,True)]:
  qq=[k for x,y,k in src if (x,y)==flags];print(label,flags,len(qq),qq)
print(by_ver)
