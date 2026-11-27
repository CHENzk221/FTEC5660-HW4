"""Offline, two-phase audit of the frozen candidate. Call with hw4.py and a new evidence directory."""
import csv,hashlib,importlib.util,json,os,re,sys,time,tempfile
from collections import Counter
from pathlib import Path
from statistics import mean
from bs4 import BeautifulSoup
src=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve();out.mkdir(exist_ok=True)
kit=Path(__file__).resolve().parent;fixture=kit/'fixture';pair=kit/'pair_control'
def read(p):return json.loads(p.read_text())
def save(name,data):
    with (out/name).open('x') as f:json.dump(data,f,indent=2,ensure_ascii=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
pins=read(fixture/'freeze.json')['sha256']
assert all(sha(fixture/k)==v for k,v in pins.items())
assert all(sha(pair/k)==v for k,v in read(pair/'freeze.json').items())
assert sha(src)=='46bfb286cecf39237648e89ae1cb571ba4441af9a6db04ced524ea696e23d5b9'
phase='predict'
def guard(event,args):
    if event in {'socket.connect','socket.getaddrinfo','socket.sendto','subprocess.Popen','os.system','os.posix_spawn'}:raise PermissionError(event)
    if event=='open' and isinstance(args[0],(str,bytes)):
        n=Path(os.fsdecode(args[0])).name
        if n=='.env' or (phase=='predict' and n in {'expected.json','table_probes.json','doc_probes.json','ground_truth.json','docs.json','tables.json','protocol.json'}):raise PermissionError(n)
sys.addaudithook(guard);os.environ['PYTHON_DOTENV_DISABLED']='1'
s=importlib.util.spec_from_file_location('candidate',src);h=importlib.util.module_from_spec(s);s.loader.exec_module(h)
def chunks_from(folder):
    return {p.name:h.chunk_document(p.name,p.read_text()) for p in sorted(folder.glob('*.html'))}
byfile=chunks_from(fixture/'corpus');chunks=sum(byfile.values(),[]);ids={id(c):i for i,c in enumerate(chunks)}
start=time.monotonic();index=h.build_index(chunks);build=time.monotonic()-start;questions=read(fixture/'questions.json')
rank={};raw={};timings=[]
for qid,q in questions.items():
    s=time.monotonic();top=h.retrieve(index,q);timings.append(time.monotonic()-s)
    assert len(top)<=5 and all(id(c) in ids for c in top) and len({id(c) for c in top})==len(top)
    parsed=h.parse_query(q);scope,mode=h._issuer_scope(chunks,q)
    cand=[i for i,c in enumerate(chunks) if scope is None or c.metadata['company'] in scope]
    intent=h._row_intent(q,parsed) if scope else None;request=h._year_request(q,parsed)
    scores=index[1].get_scores(q.lower().split());yr={i:h._year_match(chunks[i].page_content,request) for i in cand}
    row={i:h._row_witness(chunks[i].page_content,intent) for i in cand}
    ranked=h._type_order(chunks,cand,scores,parsed,{i:v[0] for i,v in yr.items()} if request else None,{i for i in cand if row[i]})
    rank[qid]=[ids[id(c)] for c in top]
    raw[qid]=dict(parsed=parsed,mode=mode,scope=sorted(scope or []),gate=h._abstention(chunks,q),top=rank[qid],ordered=ranked,candidates=cand,signals=[dict(chunk=i,bm25=float(scores[i]),year=yr[i],row=row[i]) for i in cand])
allids=set(ids)
assert all(id(c) in allids for c in chunks)
pcs=sum(chunks_from(pair).values(),[]);pq='Which company had higher inspection expenditure in FY2040: Cinder Lute or Cinder Flute?'
ptop=h.retrieve(h.build_index(pcs),pq)
assert rank=={k:[ids[id(c)] for c in h.retrieve(index,q)] for k,q in questions.items()}
edge={}
def edge_test(key,fn):
    try:edge[key]=dict(result=fn())
    except Exception as e:edge[key]=dict(exception=type(e).__name__,detail=str(e))
edge_test('empty corpus',lambda:len(h.retrieve(h.build_index([]),'What is revenue?')))
edge_test('empty question',lambda:len(h.retrieve(index,'')))
edge_test('None question',lambda:len(h.retrieve(index,None)))
edge_test('missing h1',lambda:len(h.chunk_document('blank.html','<p>FY2040</p>')))
edge_test('unrecognised subtitle',lambda:len(h.chunk_document('other.html','<h1>Mint Rill</h1><p>For the twelve months ended June 2044</p>')))
edge_test('empty table',lambda:h.table_to_text('<table></table>'))
phase='evaluate'
protocol=read(pair/'protocol.json');assert pq==protocol['question']
def keyed(c):return dict(source=c.metadata['source'],text=c.page_content)
pairhits=[any(c.metadata['source']==f and v in c.page_content for c in ptop) for f,v in protocol['groups']]
save('pair_result.json',dict(top=[keyed(c) for c in ptop],evidence=pairhits,all_available=all(any(c.metadata['source']==f and v in c.page_content for c in pcs) for f,v in protocol['groups']),scope=h._issuer_scope(pcs,pq)[1],quota_active=h._two_issuer_choice(pq,h.parse_query(pq)['companies'])))
save('edge.json',edge)
gold=read(fixture/'expected.json');docmeta=read(fixture/'doc_probes.json');tables=read(fixture/'table_probes.json')
def origin(folder,byfile):
    problems=[];num_tokens_checked=0
    for file,cs in byfile.items():
        soup=BeautifulSoup((folder/file).read_text(),'lxml')
        for t in soup.find_all('table'):
            if t.parent is not None and t.find_parent('table') is None:
                transformed=h.table_to_text(str(t));original=t.get_text(' ')
                # Number substrings can adjoin HTML tags, use individual original texts.
                for v in re.findall(r'\d+(?:[.,]\d+)*',transformed):
                    num_tokens_checked+=1
                    if v not in original:problems.append([file,'number',v])
                t.replace_with('\n'+transformed+'\n')
        body=soup.get_text()
        for c in cs:
            if c.page_content not in body or c.metadata['source']!=file or len(c.page_content)>1500:problems.append([file,'chunk'])
    return dict(files=len(byfile),chunks=sum(map(len,byfile.values())),numbers_checked=num_tokens_checked,problems=problems)
proof=origin(fixture/'corpus',byfile)
if len(sys.argv)>3:
    pf=Path(sys.argv[3]);pc=chunks_from(pf);public_proof=origin(pf,pc);save('public_provenance.json',public_proof)
save('chunks.json',[dict(metadata=c.metadata,text=c.page_content) for c in chunks])
save('retrieval_raw.json',raw)
dp={f:h.document_problems(cs,None,docmeta[f],f) for f,cs in byfile.items()}
tab=[]
for n,t in enumerate(tables):
    serial=h.table_to_text(t['html']);score=h.table_score(serial,t)
    # cell count with all rival row labels present in the exclusion check
    labels={h.squash(x[0]) for x in t['cells']}
    lines=[h.squash(v) for v in serial.splitlines() if len(h.squash(v))<=400]
    kept=lambda r,c,v:any(all(x in line for x in (r,c,v)) and not any(other in line for other in labels if other not in r) for line in lines)
    hit=sum(kept(*map(h.squash,cell)) for cell in t['cells'])
    tab.append(dict(index=n,source=t['source'],caption=t['caption'],score=score,cell_hits=hit,cells=len(t['cells']),max_line=max(map(len,serial.splitlines()),default=0)))
save('table_results.json',tab)
def covered(group,indices,strict=False):
    return any(chunks[i].metadata['source']==f and (any(h.contains(line,v) and h.squash(label) in h.squash(line) for line in chunks[i].page_content.splitlines()) if strict else h.contains(chunks[i].page_content,v)) for i in indices for f,v,label in group)
records=[]
for k,g in gold.items():
    r=raw[k];groups=g['groups'];t=r['top'];p=r['parsed'];scores=[{h.company_key(n) for n in p['companies']}=={h.company_key(n) for n in g['companies']},p['fiscal_year']==g['year'],p['doc_type']==g['doc_type']]
    rec=dict(id=k,question=questions[k],case=g['case'],category=g['category'],answerable=bool(groups),expected=g['answer'],parser_ok=scores,predicted=p,expected_companies=g['companies'],expected_type=g['doc_type'],expected_year=g['year'],gate=r['gate'],top=t,groups=len(groups),coverage=[covered(group,range(len(chunks))) for group in groups],candidate_coverage=[covered(group,r['candidates']) for group in groups],group_hits=[covered(group,t) for group in groups],strict_hits=[covered(group,t,True) for group in groups],group_rank=[next((rank for rank,i in enumerate(r['ordered'],1) if covered(group,[i])),None) for group in groups],subjects_top=dict(Counter(chunks[i].metadata['company'] for i in t)))
    records.append(rec)
save('questions_scored.json',records)
yes=[r for r in records if r['answerable']];no=[r for r in records if not r['answerable']]
summary=dict(questions=len(records),docs=len(byfile),chunks=len(chunks),maximum=max(len(c.page_content) for c in chunks),provenance=proof,documents_failed={k:v for k,v in dp.items() if v},tables=len(tab),table_average=mean(t['score'] for t in tab),table_hits=sum(t['cell_hits'] for t in tab),cells=sum(t['cells'] for t in tab),parse=[sum(r['parser_ok'][j] for r in records) for j in range(3)],all_fields=sum(all(r['parser_ok']) for r in records),answerable=len(yes),unanswerable=len(no),coverage=sum(all(r['coverage']) for r in yes),kept=sum(bool(r['top']) for r in yes),rejected=sum(not r['top'] for r in no),hits=sum(all(r['group_hits']) for r in yes),strict_hits=sum(all(r['strict_hits']) for r in yes),false_rejects=[r['id'] for r in yes if not r['top']],filtered=[r['id'] for r in yes if not all(r['candidate_coverage'])],by_category={c:[sum(all(r['group_hits']) for r in yes if r['category']==c),sum(r['category']==c for r in yes)] for c in ('fact','table','comparison')},gate=dict(Counter(r['gate'] for r in records)),index_seconds=build,retrieval_seconds=sum(timings),real_accuracy=None,real_calls=0)
assert all(sha(fixture/k)==v for k,v in pins.items())
save('stress_summary.json',summary)
print(summary)
