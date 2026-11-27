"""Additional preregistered minimal counterexamples, analysed separately from the frozen 60."""
import hashlib,importlib.util,json,os,sys
from pathlib import Path
kit=Path(__file__).resolve().parent
cases=dict(false_reject=dict(q="What was Calyx Dial's operating income in FY2029, in USD millions?",html='<h1>Calyx Dial Ltd.</h1>\n<p>Annual Report 2035</p>\n<p>In the fiscal year twenty twenty-nine, operating income was USD 147.36 million.</p>\n<table><caption>Consolidated income statement (USD millions)</caption><tr><th>Item</th><th>FY2035</th><th>FY2034</th></tr><tr><td>Operating income</td><td>281.21</td><td>270.68</td></tr></table>',expected='keep',printed='147.36'),year=dict(q="What was Calyx Dial's operating income in FY2031?",text='Operating income was USD 439.73 million, with a margin of 18.5% in FY2031. The amount above applies to FY2032.',expected='no FY2031 amount witness'),indirect_lower=dict(q='Reading these accounts, whose inventory was higher: calyx dial or calyx glade?',expected=['Calyx Dial','Calyx Glade']),four_digit=dict(q="What was Calyx Dial's cash balance in FY2031?",text='Cash balance | FY2034: 2031',expected='no FY2031 witness'),quarterly=dict(q="What was Calyx Dial's operating income for FY2034?",text='Consolidated income statement (quarter ended June; USD millions)\nMeasure | FY2034\nOperating income | FY2034: 17.84',expected='no full-year metric witness'))
def dump(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
if sys.argv[1]=='freeze':
    p=kit/'mechanisms.json';assert not p.exists();dump(p,cases);(kit/'mechanisms.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest());sys.exit()
src=Path(sys.argv[1]);out=Path(sys.argv[2]);p=kit/'mechanisms.json'
assert hashlib.sha256(p.read_bytes()).hexdigest()==(kit/'mechanisms.sha256').read_text()
assert cases==json.loads(p.read_text())
cases=json.loads(p.read_text())
os.environ['PYTHON_DOTENV_DISABLED']='1'
def guard(e,a):
    if e in ['socket.connect','socket.sendto','socket.getaddrinfo'] or (e=='open' and isinstance(a[0],str) and Path(a[0]).name=='.env'):raise PermissionError(e)
sys.addaudithook(guard);s=importlib.util.spec_from_file_location('candidate',src);h=importlib.util.module_from_spec(s);s.loader.exec_module(h)
c=cases['false_reject'];cs=h.chunk_document('f.html',c['html']);res=dict(false_reject=dict(in_corpus=any(c['printed'] in x.page_content for x in cs),gate=h._abstention(cs,c['q']),returned=len(h.retrieve(h.build_index(cs),c['q']))))
for k in ['year','four_digit','quarterly']:
    c=cases[k];pa=h.parse_query(c['q'])
    res[k]=dict(year=h._year_match(c['text'],h._year_request(c['q'],pa)),row=h._row_witness(c['text'],h._row_intent(c['q'],pa)))
res['indirect_lower']=h.parse_query(cases['indirect_lower']['q'])
dump(out/'mechanism_results.json',res)
