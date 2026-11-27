"""Construct the preregistered fixture from invented facts, without importing the candidate."""
import hashlib, json
from pathlib import Path
from html import escape
from datetime import datetime, timezone

root = Path(__file__).resolve().parent / 'fixture'
root.mkdir(exist_ok=False)
(root/'corpus').mkdir()
def save(name, obj):
    (root/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
annual, call, broker = 'annual_report','earnings_call','research_report'
names = ['Vellum Pike','Vellum Prism','Rook-7 Aeroworks',"O'Vale Instruments"]
legal = [names[0]+' Ltd.',names[1]+' Inc.',names[2]+' PLC',names[3]+' LLC']
cfo = ['Nelia Hush','Sorin Bract','Iona Skein','Lio Cress']
audit = ['Obsidian Lantern LLP','Runnel Slate LLP','Viridian Chime LLP','Hearthglass LLP']
metrics = ['Sales','Gross profit','Gross margin','Operating income','Operating margin','Net income','Total assets','Current assets','Inventories','Cash and cash equivalents','Net cash from operating activities','Basic earnings per share','Warranty reserve','Customer advances']
docs,tables,facts,questions,gold = {},[],{},{},{}
def fact(i,key,year,source,value,label):
    facts.setdefault((i,key,year),[]).append([source,str(value),label])
def val(i,y,k):
    n=metrics.index(k)
    if k in ['Gross margin','Operating margin']:return f'{16+i*2+n+(y-2032)*0.7:.1f}%'
    if k=='Basic earnings per share':return f'{2+i+(y-2032)*0.11:.2f}'
    return f'{2780+i*297+n*71+(y-2032)*41+0.37:,.2f}'
def table(source,cap,cols,rows,multi=False,group=None):
    th=lambda s:'<th>'+escape(s)+'</th>'
    td=lambda s:'<td>'+escape(s)+'</td>'
    h=('<tr><th rowspan="2">Line item</th><th colspan="'+str(len(cols))+'">Fiscal periods</th></tr><tr>'+''.join(map(th,cols))+'</tr>') if multi else '<tr>'+''.join(map(th,['Line item']+cols))+'</tr>'
    gr='<tr><th colspan="'+str(1+len(cols))+'">'+group+'</th></tr>' if group else ''
    s='<table>'+('<caption>'+escape(cap)+'</caption>' if cap else '')+'<thead>'+h+'</thead><tbody>'+gr+''.join('<tr><th scope="row">'+escape(k)+'</th>'+''.join(map(td,vs))+'</tr>' for k,vs in rows)+'</tbody></table>'
    tables.append(dict(source=source,caption=cap,html=s,cells=[[k,c,v] for k,vs in rows for c,v in zip(cols,vs) if v]))
    return s
def make(source,i,year,kind,title,items,probes):
    heading=legal[i]+(' (QX: L9)' if kind!=annual else '')
    text='<!doctype html><html><body>\n<h1>'+escape(heading)+'</h1>\n<p>'+title+'</p>\n'+'\n'.join(items)+'\n</body></html>'
    (root/'corpus'/source).write_text(text)
    docs[source]=dict(company=legal[i],fiscal_year=year,doc_type=kind,probes=probes)
def para(s):return '<p>'+escape(s)+'</p>'
def risk(i,section):
    return para(('The '+section+' team of '+names[i]+' monitors inventory risk, funding, customer concentration and future sales. Reviews distinguish balance sheet exposure from operating cash flow and rate sensitivity. ')*9)
for i,name in enumerate(names):
    for y in [2033,2034]:
        source=f'ledger-{i}-{y}.html'; years=[y,y-1] if i%2==0 else [y-1,y]
        cols=[f'FY{j}A' for j in years]; items=[para('Founded in 2011.'),para('Publication date: 12 March 2035.'),para('The treasurer has served since 2013.')]
        items += [risk(i,'controls'),'<h2>Governance</h2>',para(f'For FY{y} the independent auditor was {audit[i]}. The chief financial officer was {cfo[i] if y==2034 else "Moss Vale"}.')]
        fact(i,'auditor',y,source,audit[i],'independent auditor')
        fact(i,'cfo',y,source,cfo[i] if y==2034 else 'Moss Vale','chief financial officer')
        probes=[audit[i]]
        for title,keys in [('Income statement',metrics[:6]),('Balance sheet',metrics[6:10]+metrics[12:]),('Cash flow statement',[metrics[10]]),('Per-share data',[metrics[11]])]:
            cap='Consolidated '+title.lower()+(' (USD millions)' if title!='Per-share data' else ' (USD per share)')
            rows=[]
            for k in keys:
                vs=[val(i,j,k) for j in years];rows.append((k,vs));probes+=vs
                for j,v in zip(years,vs):fact(i,k,j,source,v,k)
            items.extend(['<h2>'+title+'</h2>',table(source,cap,cols,rows,multi=(i==2),group='Assets' if title=='Balance sheet' else None),risk(i,title)])
        for axis,labels in [('segment',['Prism Mills','Echo Spindles']),('region',['Eastern Reach','Western Reach']),('customer',['Tarn Guild','Wren Trust'])]:
            rows=[]
            for j,label in enumerate(labels):
                vs=[f'{220+i*34+j*27+(a-2032)*3+len(axis)*11+.91:,.2f}' for a in years]
                rows.append((label,vs))
                for a,v in zip(years,vs):fact(i,label,a,source,v,label)
            items.extend([table(source,'Revenue by '+axis+' (GBP thousands)',cols,rows)])
        items+= [table(source,'Revenue share by segment (%)',cols,[('Prism Mills',['32.7%','31.3%'])]),table(source,'Sales growth rates (%)',cols,[('Prism Mills',['8.4%','7.9%'])])]
        if i==0 and y==2034:
            items+= [risk(i,'treasury'),para('In the fiscal year twenty thirty, operating income was USD 713.84 million.'),para('Operating income was USD 574.85 million in FY2034, while operating margin was 20.4% in FY2031. This sentence concerns the satellite branch only.')]
            fact(i,'spelled year',2030,source,'713.84','operating income')
            items += [table(source,'Consolidated income statement (US cents per share)',['FY2034'],[('Operating income',['17.61'])])]
        if i==1 and y==2034:
            rows=[('Furnace loss',['(7,143.59)','']),('Plant reference count',['2031','2048'])]
            items+= [table(source,'',['FY2034','FY2033'],rows),table(source,'Long qualitative schedules',['FY2034'],[('Reserve methodology',['segregated obligation '*92+'quartz-end'])])]
            fact(i,'loss',2034,source,'(7,143.59)','Furnace loss')
        make(source,i,y,annual,'Annual Report '+str(y),items,probes)
    src=f'brief-{i}.html'
    cols=['FY2034A','FY2035E previous','FY2035E revised','FY2036E']
    vs=[val(i,2034,'Sales'),f'{4100+i*118+.13:,.2f}',f'{4120+i*118+.29:,.2f}',f'{4410+i*118+.73:,.2f}']
    items=[para('Report date: 9 March 2035.'),risk(i,'valuation'),table(src,'Financial summary (USD millions)',cols,[('Sales',vs)]),risk(i,'pricing')]
    for key,y,v in [('previous',2035,vs[1]),('revised',2035,vs[2]),('forecast',2036,vs[3])]:fact(i,key,y,src,v,'Sales')
    if i==2:
        items+=[table(src,'Peer capacity (tonnes)',['FY2034'],[(names[0],['6,974.26']),('Aurum Trellis',['8,152.68'])])]
        fact(0,'peer capacity',2034,src,'6,974.26',names[0]);fact(4,'peer capacity',2034,src,'8,152.68','Aurum Trellis')
    make(src,i,2034,broker,'FY2034 results review — Tallow Quay Securities',items,[vs[1],vs[2],vs[3]])
    src=f'call-{i}.html'; v=f'{5.109+i*.072:.3f}'
    items=[risk(i,'outlook'),para(f'During the earnings call management gave FY2035 revenue guidance of EUR {v} billion.'),risk(i,'liquidity')]
    fact(i,'guidance',2035,src,v,'revenue guidance')
    make(src,i,2034,call,'Fourth Quarter and Full Year 2034 Earnings Conference Call',items,[v])
def q(text,companies,year,kind,refs=(),tag='table',ans=None,case=''):
    qid=f'S{len(questions)+1:02}';questions[qid]=text
    groups=[facts[r] for r in refs]
    gold[qid]=dict(companies=companies,year=year,doc_type=kind,category=tag,groups=groups,answer=(ans if ans is not None else groups[0][0][1] if groups else 'NOT_FOUND'),case=case)
a,b,c,d=names
for i,(word,key) in enumerate([('revenue','Sales'),('gross profit','Gross profit'),('gross margin','Gross margin'),('operating profit','Operating income'),('operating margin','Operating margin'),('net profit','Net income'),('total assets','Total assets'),('current assets','Current assets'),('inventory','Inventories'),('cash balance','Cash and cash equivalents'),('operating cash flow',metrics[10]),('basic earnings per share',metrics[11]),('warranty reserve',metrics[12]),('customer advances',metrics[13])]):
    j=i%4;y=2032+i%3
    q(f"What was {names[j]}'s {word} for FY{y}?",[names[j]],y,annual,[(j,key,y)],case='semantic contrast / year')
for j,label,expr in [(0,'Prism Mills','Prism Mills segment'),(0,'Echo Spindles','Echo Spindles segment'),(1,'Eastern Reach','Eastern Reach region'),(1,'Western Reach','Western Reach region'),(2,'Tarn Guild','customer Tarn Guild'),(3,'Wren Trust','customer Wren Trust')]:
    q(f"How much revenue did {names[j]} generate from its {expr} in FY2033, in GBP thousands?",[names[j]],2033,annual,[(j,label,2033)],case='attribution / GBP thousands')
for name,expr,key in [(a,a.lower(),'Sales'),(b,'VeLlUm PrIsM','Inventories'),(a,a+' Limited','Sales'),(c,c,'Net income'),(d,d,'Total assets')]:
    j=names.index(name);q(f"What was {expr}'s {key.lower()} for FY2034?",[name],2034,annual,[(j,key,2034)],case='name syntax')
q(f"Could you find the firm signing the FY2034 accounts of {a}, in the material discussed by Tallow Quay Securities?",[a],2034,annual,[(0,'auditor',2034)],'fact',case='indirect / broker')
q(f"Which chief financial officer served {d} during FY2034, when {audit[3]} audited the accounts?",[d],2034,annual,[(3,'cfo',2034)],'fact',case='auditor distractor')
q(f"Who held the CFO position at {c} in FY2033?",[c],2033,annual,[(2,'cfo',2033)],'fact')
for i,key,year,phrase in [(0,'previous',2035,'previous forecast'),(1,'revised',2035,'revised estimate'),(2,'forecast',2036,'forecast'),(3,'forecast',2036,'forecast')]:
    q(f"According to Tallow Quay Securities, what was the {phrase} for {names[i]}'s sales in FY{year}?",[names[i]],year,broker,[(i,key,year)],case='forecast / vintage')
for j in [0,3]:
    q(f"What revenue guidance did {names[j]} give on its earnings call for fiscal year 2035, in EUR billions?",[names[j]],2035,call,[(j,'guidance',2035)],'fact')
q(f"What was {a}'s operating income in FY2030, in USD millions?",[a],2030,annual,[(0,'spelled year',2030)],case='written-out evidence period')
q(f"How large was the furnace loss at {b} for FY2034?",[b],2034,annual,[(1,'loss',2034)],case='captionless / parentheses')
for j,k,key,y,pattern in [(0,1,'Sales',2032,'Which company recorded higher sales in FY2032: {} or {}?'),(2,3,'Inventories',2033,'Between {} and {}, which carried more inventory in FY2033?'),(0,3,'Gross margin',2034,'{} versus {}: which posted the higher gross margin for FY2034?'),(1,2,'Cash and cash equivalents',2034,'Put {} alongside {}. Which had more cash and cash equivalents at the end of 2034?'),(2,0,'Eastern Reach',2033,'Which had greater Eastern Reach revenue in FY2033, {} or {}?')]:
    q(pattern.format(names[j],names[k]),[names[j],names[k]],y,annual,[(j,key,y),(k,key,y)],'comparison',names[max(j,k)],'paired facts')
q(f"Which issuer had a higher combined FY2034 balance of inventory, cash and customer advances, {a} or {b}?",[a,b],2034,annual,[(j,k,2034) for j in (0,1) for k in ('Inventories','Cash and cash equivalents','Customer advances')],'comparison',b,'six inputs across ledgers')
q(f"How much was {a}'s peer capacity in FY2034, according to the research report?",[a],2034,broker,[(0,'peer capacity',2034)],case='peer-only evidence, known issuer')
q("According to the research report, what was Aurum Trellis's peer capacity for FY2034?",['Aurum Trellis'],2034,broker,[(4,'peer capacity',2034)],case='peer-only issuer')
q(f"For {a} (also styled {a} Ltd.), what is the most recently reported auditor's name?",[a],None,annual,[(0,'auditor',2034)],'fact',case='same issuer twice')
q(f"What was {a}'s operating income for FY2034?",[a],2034,annual,[(0,'Operating income',2034)],case='per-share trap')
q(f"What were {b}'s total assets in FY2033 compared with FY2034?",[b],None,annual,[(1,'Total assets',2033),(1,'Total assets',2034)],'table',ans=[val(1,2033,'Total assets'),val(1,2034,'Total assets')],case='two years, stress only')
for unknown in ['Vellum Piers','Thistle Gyre','Oriel-9 Kilns']:
    q(f"What was {unknown}'s revenue in FY2034?",[unknown],2034,annual,tag='unanswerable',case='unknown')
q(f"Which company held more inventory in FY2034: {a} or Thistle Gyre?",[a,'Thistle Gyre'],2034,annual,tag='unanswerable',case='missing comparison member')
for j,y in [(0,2011),(1,2013),(2,2031)]:
    q(f"What was {names[j]}'s revenue in FY{y}, in USD millions?",[names[j]],y,annual,tag='unanswerable',case='absent period / background')
for j,metric in [(0,'patent renewal expenditure'),(1,'revenue per active subscriber'),(2,'carbon credit forfeitures'),(3,'restricted cash margin')]:
    q(f"What was {names[j]}'s {metric} in FY2034?",[names[j]],2034,annual,tag='unanswerable',case='undisclosed')
q(f"What was {a}'s consolidated operating income in FY2031?",[a],2031,annual,tag='unanswerable',case='period belongs to margin, not income')
q(f"What revenue did {b} report in FY2035, in USD millions?",[b],2035,annual,tag='unanswerable',case='publication date / forecasts only')
save('questions.json',questions);save('expected.json',gold);save('doc_probes.json',docs);save('table_probes.json',tables)
save('protocol.json',dict(primary='All required fact groups: at least one prelisted source and printed value per group, using teacher contains. Precision cross-check: label and value occur on same line. No generated answers.',denominators='Recall and Kept on answerable questions; Rejected on unanswerable. Query names by teacher company_key. No priors or extrapolation to private distribution.',adversarial_controls=['S46: per-share note 17.61 is not absolute operating income','FY2031 20.4% qualifies satellite operating margin only','Known issuer peer capacity appears only in another issuer research note'],edge=['empty corpus','empty string question','None query direct stress','missing h1','alternate subtitle','empty table','oversize row','alternate corpus same process','empty question set teacher runner'],preregistered='Immutable inputs and expected values. Source code and prior public diagnostics informed mechanisms, synthetic outputs did not inform labels.'))
files=sorted(p for p in root.rglob('*') if p.is_file())
manifest={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
save('freeze.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha256=manifest))
print(len(questions),len(docs),len(tables),sum(len(t['cells']) for t in tables),len(files))
