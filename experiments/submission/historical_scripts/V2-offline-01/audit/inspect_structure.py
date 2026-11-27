"""Read-only audit of a frozen version. Run from the project root; no generation."""
import csv,json,os,sys,re
from pathlib import Path
from collections import Counter
from statistics import mean,median
sys.path.insert(0,str(Path.cwd()))
import run_ablation as ab
os.environ['PYTHON_DOTENV_DISABLED']='1'
sys.addaudithook(ab.offline_guard)
from bs4 import BeautifulSoup
version,out=sys.argv[1:3]
out=Path(out)
hw=ab.load_candidate(ab.materialize(version))
corpus=hw.load_corpus('public_test/corpus')
gold=hw.load_json('public_test/ground_truth.json')
qs=hw.load_json('public_test/questions.json')
ranks={r['id']:r for r in map(json.loads,Path('runs',version+'-offline-01','offline_top5.jsonl').read_text().splitlines())}
docs=hw.load_json('public_test/docs.json')
ct=Counter();lens=[];tokens=[];allc=[]; row_catalog={}
for f,h in corpus.items():
    chunks=hw.chunk_document(f,h);texts=[c.page_content for c in chunks];allc.extend(chunks)
    lens.extend(map(len,texts));tokens.extend(len(x.lower().split()) for x in texts)
    s=BeautifulSoup(h,'lxml'); section=None; labels=[set() for _ in chunks]; matches=[set() for _ in chunks]
    tables_by_block=[set() for _ in chunks]; source_rows=[]
    original=s.find_all(['p','h1','h2','h3','h4','h5','h6','table'])
    for i,node in enumerate(original):
        value=node.get_text().strip()
        if node.name.startswith('h'):
            section=i
            if i+1<len(original) and original[i+1].name=='p':
                ct['heading_first_para_pairs']+=1
                nxt=original[i+1].get_text().strip()
                ct['heading_first_para_separate']+=not any(value in x and nxt in x for x in texts)
        elif node.name=='p':
            for j,x in enumerate(texts):
                if value and value in x: labels[j].add(section)
            if re.search(r'succeeding|as auditor for .*replacing',value,re.I):
                ct['succession_sentences']+=1
                ct['succession_not_intact']+=not any(value in x for x in texts)
        elif node.name=='table':
            cap=hw._cell_text(node.caption)
            rows=hw.table_to_text(str(node)).splitlines()
            # In this corpus caption and single thead line precede the data.
            data=[r for r in rows[2:] if ' | ' in r]
            ct['tables']+=1
            ct['table_not_whole_in_one_chunk']+=not any(all(row in x for row in rows) for x in texts)
            ct['data_rows']+=len(data)
            for row in data:
                rowblocks=[j for j,x in enumerate(texts) if row in x]
                source_rows.append(row)
                ct['data_rows_not_intact']+=not rowblocks
                ct['rows_with_no_caption_together']+=not any(cap in texts[j] for j in rowblocks)
                for j in rowblocks:
                    tables_by_block[j].add(i); labels[j].add(section)
            for c in node.select('caption,th,td'):
                v=hw._cell_text(c)
                if v:
                    ct['nonempty_table_cells_and_captions']+=1
                    ct['missing_table_strings']+=not any(v in x for x in texts)
    row_catalog[f]=source_rows
    ct['chunks_mixing_sections']+=sum(len(z)>1 for z in labels)
    ct['chunks_with_multiple_tables']+=sum(len(z)>1 for z in tables_by_block)
    ct['probes']+=len(docs[f]['probes'])
    ct['missing_probes']+=sum(not any(hw.squash(p) in hw.squash(x) for x in texts) for p in docs[f]['probes'])
groups=[]
for k,g in gold.items():
    if not g['evidence']:continue
    r=ranks[k]; top=r['top_chunks']; q=g['query']
    row_matches=[]
    for group in g['evidence']:
        row_matches.append(any(c['metadata']['source']==f and any(row in c['page_content'] and hw.contains(row,val) for row in row_catalog[f])
                          for f,val in group for c in top))
    available=[hw.retrieval_hit(allc,{'evidence':[grp]}) for grp in g['evidence']]
    groups.append(dict(id=k,category=g['category'],question=qs[k],hit=r['retrieval_hit'],
      companies=q['companies'],year=q['fiscal_year'],wanted_type=q['doc_type'],
      group_hits=r['evidence_group_hits'],available=available,matching_complete_table_row=row_matches,
      eligible_source=[any(c['metadata']['source'] in {f for f,_ in grp} for c in top) for grp in g['evidence']],
      ranked_meta=[c['metadata'] for c in top]))
stats=dict(counts=ct,lengths=dict(n=len(lens),min=min(lens),mean=mean(lens),median=median(lens),max=max(lens),
     below_200=sum(x<200 for x in lens),tokens_mean=mean(tokens),tokens_median=median(tokens)),
     single_table_q_with_complete_matching_row=sum(r['category']=='table' and all(r['matching_complete_table_row']) for r in groups),
     comparison_q_with_both_complete_matching_rows=sum(r['category']=='comparison' and all(r['matching_complete_table_row']) for r in groups),
     questions=groups)
(out/(version+'_structure.json')).write_text(json.dumps(stats,indent=2)+'\n')
print(ct,stats['lengths'])
for r in groups:
 if r['hit']:continue
 m=r['ranked_meta']
 print(r['id'],r['group_hits'],r['eligible_source'],'target/company/type/year',r['companies'],r['wanted_type'],r['year'],'top 1',m[0]['company'],m[0]['doc_type'],m[0]['fiscal_year'])
