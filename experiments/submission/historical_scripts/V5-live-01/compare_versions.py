"""Post-run comparison of two saved teacher runs. Requires no model or external data."""
from pathlib import Path
from collections import Counter
import csv,json,sys,os
sys.path.insert(0,str(Path.cwd()))
import run_ablation as ab
os.environ['PYTHON_DOTENV_DISABLED']='1'
sys.addaudithook(ab.offline_guard)
hw=ab.load_candidate(ab.materialize('V5'))
root=Path('runs');out=root/'V5-offline-01';live=root/'V5-live-01'
def load(p):return json.loads(p.read_text())
def records(p):return {r['id']:r for r in map(json.loads,p.read_text().splitlines())}
def save(p,rows):
 with p.open('x',encoding='utf-8-sig',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def prompt(r):
 cs=[hw.Document(page_content=c['page_content'],metadata=c['metadata']) for c in r['top_chunks']]
 return hw.GENERATOR_PROMPT.format(context=hw.format_context(cs),question=r['question'])
e=load(out/'audit/evidence.json');a=load(out/'audit/year_scores.json')
reviews=[records(root/(v+'-live-01')/'per_question_review.jsonl') for v in ('V4','V5')]
ranks=[records(root/(v+'-offline-01')/'offline_top5.jsonl') for v in ('V4','V5')]
# Human diagnostic annotations only. These are never imported by a student snapshot.
notes={
'q004':'V4 文种偏好把一方 FY2024A 净利润研报挤至第6；全部五席为同一公司。年份奖励找回研报，另一方仍缺。',
'q013':'两份 FY2025 研报均含 FY2024A 净利润。V4 只召回一方；V5 使另一方正确列进入前五。',
'q015':'V4 中 FY2025 年报已在前五，审计机构签署意见的段落排第11。正确封面年度不足以定位审计意见。',
'q016':'FY2024 毛利原值行排第18；前五包含收入、毛利率，V4 的近似数值通过容差。加分后原值仍在前五外。',
'q017':'两份合格 FY2025 总资产行刚好在 V4 第6、7名。同文种、同年度仍有其他账项竞争。',
'q020':'同年同分部的收入占比与收入金额竞争，前五有占比。金额行升至第6名。',
'q021':'五席被一方占满。现金余额在期初、期末及相邻年度重复，需辨别行名与时点；双方合格值仍在五名外。',
'q022':'FY2024 年末总资产可藏于次年报表对照列，两方主体已在 V4 前五，所需数值均在前五外。',
'q023':'V4 五席同一主体；年末余额会作为次年期初余额出现。单纯匹配年度不能保证双方证据。',
'q024':'FY2023 的 Asia Pacific 收入来自 FY2024 年报对照列，正确来源存在；地理分部行仍低于前五。',
'q031':'双方 FY2024A 净利润在 FY2025 研报中；五席来自一方，两组所需事实仍在前五外。',
'q037':'五席来自一方；其研报历史 A 列可用，另一方在 V4 最早第23，单靠年份仍未入选。',
'q040':'FY2025 目标公司的年报已在前五，具体 Inventories 行远低于门槛；同年其他财务块竞争。',
'q043':'Intermodal 分部名称和 FY2025 占比进入前五；问题要求美元金额。',
'q045':'FY2024 分部金额可在 FY2025 年报对照列找到，正文中同年 Bakery 占比也获得奖励，单位不同。',
'q046':'目标 FY2023 毛利位于 FY2024 年报；V4 首批块混含其他期间/指标，原值行仍靠后。',
'q050':'FY2024 年报中地区行的 FY2023 对照值原排第8，V5 进入第5。',
'q054':'正确年份的目标公司年报已选到，库存数值行排第20，主要缺口是表行定位。',
'q055':'FY2023 期末现金在 FY2024 年报中呈现，也等于次年期初。V5 命中的块含独立标注的 FY2023 期末单元格。',
'q060':'FY2024 年末权益列在当年与次年报表中可用，同一报表内的正确 Total equity 行原排第10。'}
pairs=[];misses=[]
for k,r in e.items():
 x,y=[t[k] for t in reviews]; ra,rb=[t[k] for t in ranks]
 assert ra['parsed']==rb['parsed'] and x['hit']==r['V4_hit'] and y['hit']==r['V5_hit']
 pr,ps=prompt(ra),prompt(rb)
 pairs.append(dict(id=k,question=r['question'],category=r['category'],question_year=r['parsed']['fiscal_year'],
        V4_answer=x['prediction'],V5_answer=y['prediction'],expected=y['expected'],V4_correct=x['correct'],V5_correct=y['correct'],
        V4_full_hit=x['hit'],V5_full_hit=y['hit'],V4_group_ranks=r['V4_best'],V5_group_ranks=r['V5_best'],
        V4_direct_cross_year_groups=r['V4_cross_groups'],V5_direct_cross_year_groups=r['V5_cross_groups'],
        identical_prompt=pr==ps,V4_prompt_sha256=ab.digest(pr.encode()),V5_prompt_sha256=ab.digest(ps.encode())))
 if x['hit'] is False:
  earliest=[min(group,key=lambda z:z['V4_rank']) for group in r['facts']]
  misses.append(dict(id=k,question=r['question'],category=r['category'],question_year=r['parsed']['fiscal_year'],
       V4_best=r['V4_best'],V5_best=r['V5_best'],V4_best_sources=[c['source'] for c in earliest],
       V4_best_report_years=[c['report_year'] for c in earliest],V4_printed_evidence=[c['original_lines'] for c in earliest],
       V4_top5_sources=[c['source'] for c in r['V4_top']],V4_top5_report_years=[c['report_year'] for c in r['V4_top']],
       V4_top5_subjects=[c['subject'] for c in r['V4_top']],diagnostic_observations=notes[k],V5_repaired=y['hit']))
save(live/'paired_questions.csv',pairs);save(out/'V4_misses.csv',misses)
s=load(live/'independent_review.json');o=load(out/'offline_summary.json');gen=s['usage']['generator']
assert s['unique_ids']==s['logical_generator_calls']==gen['llm_calls']==60 and s['reconstructed_rank_positions']==300
assert s['usage']['student']['llm_calls']==0 and not s['api_error_question_ids'] and not s['empty_answers']
hist=list(csv.DictReader((root/'V4-live-01/ablation.csv').open(encoding='utf-8-sig')))
prev=next(r for r in hist if r['version']=='V4')
hist.append(dict(version='V5',parent='V4',change='证据年份软排序',**{'task_'+k:n for k,n in s['points'].items()},
    total_75=s['total_out_of_75'],hits=o['hits'],answerable=46,recall=s['recall_at_5'],correct=s['correct'],questions=60,accuracy=s['accuracy'],
    kept=s['kept'],rejected=s['rejected'],parse_enabled=True,**{k:v for k,v in prev.items() if k.startswith('parse_') and k.endswith('_correct')},
    **{k+'_correct':s['by_category'][k]['correct'] for k in ('fact','table','comparison','unanswerable')},
    **{k+'_hits':s['by_category'][k]['hits'] for k in ('fact','table','comparison')},chunks=o['chunks'],generator_calls=gen['llm_calls'],
    student_calls=0,input_tokens=gen['llm_input_tokens'],output_tokens=gen['llm_output_tokens'],estimated_usd=gen['cost_usd'],wall_seconds=s['execution']['wall_seconds'],logged_api_errors=0))
save(live/'ablation.csv',hist)
print('Identical prompts',sum(m['identical_prompt'] for m in pairs),'raw answers changed on identical prompts',[(m['id'],m['V4_answer'],m['V5_answer']) for m in pairs if m['identical_prompt'] and m['V4_answer']!=m['V5_answer']])
