"""Offline corpus coverage and two frozen retrievers. Run from the HW4 repository root."""
from pathlib import Path
import json,os,sys
from collections import Counter
sys.path.insert(0,str(Path.cwd()))
import run_ablation as ab
os.environ["PYTHON_DOTENV_DISABLED"]="1"
sys.addaudithook(ab.offline_guard)
from bs4 import BeautifulSoup
get=lambda path:json.loads(Path(path).read_text())
b,v=[ab.load_candidate(ab.materialize(version)) for version in ("B0","V1")]
cor=v.load_corpus("public_test/corpus")
d=get("public_test/docs.json")
counters=Counter()
table_loss=[]; prose_split=[]
by_file={}
for f,html in cor.items():
    soup=BeautifulSoup(html,"lxml")
    chunks=v.chunk_document(f,html)
    by_file[f]=chunks
    text="\n".join(c.page_content for c in chunks)
    mark="__AUDIT_TABLE_PLACEHOLDER__"
    assert mark not in html
    tables=soup.find_all("table")
    encoded=[]
    for table in tables:
        s=v.table_to_text(str(table))
        counters["tables"]+=1
        counters["table_lines_over_400"]+=sum(len(line)>400 for line in s.splitlines())
        for cell in table.select("caption, th, td"):
            raw=v._cell_text(cell)
            if not raw:
                continue
            counters["nonempty_caption_or_cell_instances"]+=1
            if not any(raw in ln for ln in s.splitlines()) or raw not in text:
                table_loss.append([f,raw])
        encoded.append(s)
        table.replace_with(mark)
    segments=soup.get_text().split(mark)
    assert len(segments)==len(encoded)+1
    transformed=segments[0]+"".join("\n"+s+"\n"+seg for s,seg in zip(encoded,segments[1:]))
    assert [c.page_content for c in chunks]==b.B0_SPLITTER.split_text(transformed)
    assert all(c.page_content in transformed and c.metadata["source"]==f and len(c.page_content)<=1500 for c in chunks)
    for item in soup.strings:
        s=str(item).strip()
        if s and s!=mark and s in transformed and not any(s in c.page_content for c in chunks):
            prose_split.append([f,len(s)])
    counters["documents"]+=1
    counters["chunks"]+=len(chunks)
    counters["probes"]+=len(d[f]["probes"])
    counters["matched_probes"]+=sum(v.squash(x) in v.squash(text) for x in d[f]["probes"])
gold=get("public_test/ground_truth.json")
old={r["id"]:r for r in map(json.loads,Path("runs/B0-live-02/per_question_review.jsonl").read_text().splitlines())}
offline={r["id"]:r for r in map(json.loads,Path("runs/V1-offline-01/offline_top5.jsonl").read_text().splitlines())}
all_chunks=[c for cs in by_file.values() for c in cs]
ids={}
categories=Counter()
def bucket(name,k): ids.setdefault(name,[]).append(k)
for k,g in gold.items():
    if not g["evidence"]:
        continue
    r=offline[k]
    prev=old[k]
    available=v.retrieval_hit(all_chunks,g)
    hit=r["retrieval_hit"]
    if not all(prev["group_available"]):
        bucket("old_unmatchable",k)
        if available: bucket("restored_anywhere",k)
        if hit: bucket("restored_and_in_top5",k)
        if available and not hit: bucket("restored_but_outside_top5",k)
    if not available: bucket("still_unmatchable",k)
    if available and not hit: bucket("available_but_outside_top5",k)
    if hit and not prev["hit"]: bucket("new_hits",k)
    if prev["hit"] and not hit: bucket("lost_hits",k)
    if g["category"]=="comparison": bucket(f"comparison_{sum(r['evidence_group_hits'])}_groups",k)
    if hit: categories[g["category"]]+=1
s=get("runs/V1-offline-01/offline_summary.json")
report=dict(coverage=counters,missing_cell_strings=table_loss,source_text_nodes_spanning_chunks=prose_split,
            per_table=[dict(caption=t["caption"],source=t["source"],cells=len(t["cells"]),share=val) for t,val in zip(get("public_test/tables.json"),s["table_scores"])],
            transitions=ids,category_hits=categories)
Path("runs/V1-offline-01/table_and_evidence_audit.json").write_text(json.dumps(report,indent=2)+"\n")
print('coverage',counters,'missing cells',len(table_loss),'split narrative nodes',len(prose_split));print('transitions',ids,'hits',categories);print({k:s[k] for k in ("chunks","mean_chunk_chars","max_chunk_chars","points","table_scores")})
assert not table_loss and counters['table_lines_over_400']==0 and counters['matched_probes']==counters['probes']
