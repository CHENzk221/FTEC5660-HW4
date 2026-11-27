"""Post-run comparison only. Read the two frozen reviews and write a new output directory."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def trace(path):
    return {r["id"]:r for r in map(json.loads,path.read_text().splitlines())}


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save(path,rows):
    with path.open("x",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(out):
    base=Path("runs")
    live=base/"V7-live-01"
    old=base/"V6-live-01"
    off=base/"V7-offline-01"
    audit=read_json(off/"audit/decisions.json")
    summary=read_json(live/"independent_review.json")
    offline=read_json(off/"offline_summary.json")
    prior,now=[trace(p/"per_question_review.jsonl") for p in (old,live)]
    strata={r["id"]:r for r in read_csv(old/"comparison/unanswerables.csv")}
    official={r["id"]:r for r in read_csv(live/"results.csv")}
    assert set(official)==set(audit)==set(now)==set(prior) and len(now)==60
    out.mkdir(exist_ok=False)
    rows=[]
    for k,r in audit.items():
        a,b=prior[k],now[k]
        if r["rejected"]:
            assert official[k]["valid"]=="True" and not official[k]["retrieved"] and b["prediction"]=="NOT_FOUND"
        else:
            assert r["V6_prompt_sha256"]==r["V7_prompt_sha256"] and r["V6_ids"]==r["V7_ids"]
        rows.append(dict(id=k,question=r["question"],category=b["category"],answerable=r["answerable"],
                    unanswerable_class=strata.get(k,{}).get("classification",""),
                    decision=r["reason"],returned_empty=r["rejected"],company_resolution=r["scope_mode"],
                    V6_ids=r["V6_ids"],V7_ids=r["V7_ids"],V6_prompt_sha256=r["V6_prompt_sha256"],
                    V7_prompt_sha256=r["V7_prompt_sha256"],V6_hit=r["V6_hit"],V7_hit=r["V7_hit"],
                    V6_prediction=a["prediction"],V7_prediction=b["prediction"],expected=b["expected"],
                    V6_correct=a["correct"],V7_correct=b["correct"]))
    save(out/"paired_questions.csv",rows)
    save(out/"unanswerables.csv",[r for r in rows if not r["answerable"]])
    counts=Counter((r["answerable"],r["returned_empty"]) for r in rows)
    save(out/"confusion.csv",[dict(actual="answerable" if a else "unanswerable",kept=counts[a,False],
                                   rejected=counts[a,True]) for a in (True,False)])
    ledger=read_csv(old/"ablation.csv")
    usage=summary["usage"]["generator"]
    assert usage["llm_calls"]==sum(not r["returned_empty"] for r in rows)
    assert all(float(r["parse_score"])==1 for r in official.values())
    ledger.append(dict(version="V7",parent="V6",change="检索端主动拒答",**{"task_"+k:v for k,v in summary["points"].items()},
            total_75=summary["total_out_of_75"],hits=offline["hits"],answerable=offline["answerable"],recall=summary["recall_at_5"],
            correct=summary["correct"],questions=summary["unique_ids"],accuracy=summary["accuracy"],
            kept=summary["kept"],rejected=summary["rejected"],parse_enabled=True,
            parse_companies_correct=60,parse_fiscal_year_correct=60,parse_doc_type_correct=60,parse_all_fields_correct=60,
            **{k+"_correct":v["correct"] for k,v in summary["by_category"].items()},
            **{k+"_hits":v["hits"] for k,v in summary["by_category"].items() if k!="unanswerable"},
            chunks=offline["chunks"],generator_calls=usage["llm_calls"],student_calls=summary["usage"]["student"]["llm_calls"],
            input_tokens=usage["llm_input_tokens"],output_tokens=usage["llm_output_tokens"],estimated_usd=usage["cost_usd"],
            wall_seconds=summary["execution"]["wall_seconds"],logged_api_errors=len(summary["api_error_question_ids"]),tests_passed=109))
    save(out/"ablation.csv",ledger)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    compare(parser.parse_args().output)
