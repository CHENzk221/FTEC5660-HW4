"""Compare two saved runs from the repository root. Writes only to a fresh directory."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return {r['id']:r for r in map(json.loads,path.read_text().splitlines())}


def save(path, records):
    with path.open('x',newline='',encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


# Post-run annotations, maintained apart from all student code.
NOTES = {
    'q015':'年报审计意见使用 audited ... issued an unqualified opinion。正确公司及年度的年报在前五，签署意见段仍排第11。',
    'q016':'毛利原值行第12；收入或毛利率不能作为原印刷毛利证据。',
    'q017':'强势一方总资产行原公司内第4、全局第4，被2+2+1撤下；另一方的资产行已在。',
    'q020':'Midstream 营收金额行第6；前五出现同一分部的收入占比和增长率。',
    'q021':'V5 五席同一公司，自身正确现金行公司内第6。V6 找回另一方公司内第1，但仍缺强势一方。涉及期末余额与次年期初余额。',
    'q023':'V5 五席同一公司且两组都缺。V6 找回弱势方公司内第1，另一方正确余额公司内第10。最终选择正确仍缺一个原值。',
    'q024':'FY2024 年报中的 FY2023 Asia Pacific 地区列可用，地区表行排第10。',
    'q031':'两份 FY2025 研报都含 FY2024A 净利润。V5 一方无席，V6 两方有席，但正确块在公司内第9和第6。',
    'q037':'适用 FY2024 的营业利润也在 FY2025 研报历史列。V6 两方有席，弱势方的合格块公司内第4，仍在两席之外。',
    'q040':'Inventories 原值行第14；排名第一的风险正文也使用 inventories，邻接逗号并描述客户库存。单个词项不能确定口径。',
    'q043':'Intermodal 营收金额行第6，分部讨论和占比措辞占据前列。',
    'q045':'Bakery 的 FY2024 金额对照列第9，同分部百分比不能回答金额。',
    'q046':'毛利原值在 FY2024 年报的 FY2023 对照列，排第11；同年度其他指标及文本竞争。',
    'q054':'Inventories 的年末余额行第14，背景说明和报表同用库存词。正确公司、文种和年度仍不足。',
}
OLD_MISSES = {
    'q004':'V5 单方占五席，另一方在公司内第1。配额找回该年报，与另一方研报中的 FY2024A 净利润配对。',
    **{k:NOTES[k] for k in ('q021','q023','q031','q037')},
}
MISSING_METRICS = {
    'q019':'游说费用','q025':'碳抵消购买支出','q033':'最大单一客户收入','q039':'客户流失率'
}


def compare(output):
    root = Path('runs')
    prev, live = [root/f'{v}-live-01' for v in ('V5','V6')]
    off = root/'V6-offline-01'
    audit = read(off/'audit.json')
    first, second = [rows(p/'per_question_review.jsonl') for p in (prev,live)]
    summary = read(live/'independent_review.json')
    offline = read(off/'offline_summary.json')
    assert set(first)==set(second)==set(audit) and len(second)==60
    output.mkdir(exist_ok=False)
    paired, comparisons, misses, unavailable = [], [], [], []
    for k,r in audit.items():
        a,b = first[k],second[k]
        rec = dict(id=k,category=r['category'],question=r['question'],companies=r['parsed']['companies'],
                   V5_answer=a['prediction'],V6_answer=b['prediction'],expected=b['expected'],
                   V5_correct=a['correct'],V6_correct=b['correct'],V5_hit=r['V5_hit'],V6_hit=r['V6_hit'],
                   V5_ids=r['V5_ids'],V6_ids=r['V6_ids'],V5_seats=r['V5_seats'],V6_seats=r['V6_seats'],
                   identical_prompt=r['identical_prompt'],V5_prompt_sha256=r['prompt_sha256'][0],V6_prompt_sha256=r['prompt_sha256'][1])
        paired.append(rec)
        if r['category']=='comparison':
            comparisons.append(dict(**rec,candidates=r['candidates_by_company'],
                    evidence_ranks=[g['best_global_rank'] for g in r['groups']],
                    issuer_ranks=[g['best_within_company'] for g in r['groups']],
                    V5_group_hits=[bool(g['selected']['V5']) for g in r['groups']],
                    V6_group_hits=[bool(g['selected']['V6']) for g in r['groups']],
                    diagnosis=OLD_MISSES.get(k, NOTES.get(k,'两版均召齐'))))
        if r['V6_hit'] is False:
            misses.append(dict(id=k,question=r['question'],category=r['category'],details=NOTES[k],
                groups=r['groups'],V6_seats=r['V6_seats']))
        if r['category']=='unanswerable':
            reason = ('主体缺失' if r['scope_mode']=='unknown_or_partial' else
                      '指标未披露' if k in MISSING_METRICS else '所问期间缺证据')
            unavailable.append(dict(id=k,question=r['question'],classification=reason,
                asked_year=r['parsed']['fiscal_year'],detail=MISSING_METRICS.get(k,''),
                scope=r['scope_mode'],V6_prediction=b['prediction'],teacher_correct=b['correct']))
    assert {r['id'] for r in misses}==NOTES.keys()
    assert {r['id'] for r in comparisons if not r['V5_hit']}==OLD_MISSES.keys()
    save(output/'paired_questions.csv',paired)
    save(output/'comparison_audit.csv',comparisons)
    save(output/'remaining_misses.csv',misses)
    save(output/'unanswerables.csv',unavailable)
    with (prev/'ablation.csv').open(encoding='utf-8-sig') as f:
        ledger = list(csv.DictReader(f))
    tests = {'B0':20,'V1':32,'V2':42,'V3a':52,'V3b':61,'V4':71,'V5':82,'V6':94}
    for previous in ledger:
        previous['tests_passed'] = tests[previous['version']]
    usage = summary['usage']['generator']
    with (live/'results.csv').open() as f:
        official = list(csv.DictReader(f))
    assert summary['unique_ids']==len(official)==60
    assert all(float(r['parse_score'])==1.0 for r in official)
    ledger.append(dict(version='V6',parent='V5',change='双公司原块2+2+1名额分配',
        **{'task_'+k:v for k,v in summary['points'].items()},total_75=summary['total_out_of_75'],
        hits=offline['hits'],answerable=offline['answerable'],recall=summary['recall_at_5'],correct=summary['correct'],
        questions=summary['unique_ids'],accuracy=summary['accuracy'],kept=summary['kept'],rejected=summary['rejected'],
        parse_enabled=True,parse_companies_correct=60,parse_fiscal_year_correct=60,parse_doc_type_correct=60,
        parse_all_fields_correct=60,**{k+'_correct':v['correct'] for k,v in summary['by_category'].items()},
        **{k+'_hits':v['hits'] for k,v in summary['by_category'].items() if k!='unanswerable'},
        chunks=offline['chunks'],generator_calls=usage['llm_calls'],student_calls=summary['usage']['student']['llm_calls'],
        input_tokens=usage['llm_input_tokens'],output_tokens=usage['llm_output_tokens'],estimated_usd=usage['cost_usd'],
        wall_seconds=summary['execution']['wall_seconds'],logged_api_errors=len(summary['api_error_question_ids']),tests_passed=94))
    save(output/'ablation.csv',ledger)
    print(Counter((r['V5_correct'],r['V6_correct']) for r in paired))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    compare(parser.parse_args().output)
