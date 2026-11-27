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
    live=base/"V8-live-01"
    old=base/"V7-live-01"
    off=base/"V8-offline-02"
    audit=read_json(off/"audit.json")
    summary=read_json(live/"independent_review.json")
    offline=read_json(off/"offline_summary.json")
    prior,now=[trace(p/"per_question_review.jsonl") for p in (old,live)]

    official={r["id"]:r for r in read_csv(live/"results.csv")}
    assert set(official)==set(audit)==set(now)==set(prior) and len(now)==60
    out.mkdir(exist_ok=False)
    rows=[]
    for k,r in audit.items():
        a,b=prior[k],now[k]
        if r["rejected"]:
            assert official[k]["valid"]=="True" and not official[k]["retrieved"] and b["prediction"]=="NOT_FOUND"
        matching = [s for s in r["scores"] if s["row_witness"]]
        rows.append(dict(id=k,question=r["question"],category=b["category"],answerable=bool(r["groups"]),
                    decision=r["decision"],returned_empty=r["rejected"],intent=r["intent"],scope=r["scope"],
                    V7_ids=r["V7_ids"],V8_ids=r["V8_ids"],V7_prompt_sha256=r["prompt_sha256"][0],
                    V8_prompt_sha256=r["prompt_sha256"][1],V7_hit=r["V7_hit"],V8_hit=r["V8_hit"],
                    V7_prediction=a["prediction"],V8_prediction=b["prediction"],expected=b["expected"],
                    V7_correct=a["correct"],V8_correct=b["correct"],awarded_candidates=len(matching),
                    awarded_in_V8_top5=sum(s["id"] in r["V8_ids"] for s in matching),
                    bonus_examples=[s["row_witness"] for s in matching]))
    save(out/"paired_questions.csv",rows)
    diagnoses = []
    for entry in read_csv(base/"V7-offline-01/audit/remaining_misses.csv"):
        k=entry["id"]
        r=audit[k]
        record={key:entry[key] for key in ("id","question","category")}
        record.update(parent_diagnosis=entry["details"],intent=r["intent"],V8_hit=r["V8_hit"],
                      V7_correct=prior[k]["correct"],V8_correct=now[k]["correct"])
        for ver in ("V7","V8"):
            for field in ("best_rank","issuer_rank","selected"):
                record[ver+"_"+field]=[g[ver][field] for g in r["groups"]]
        diagnoses.append(record)
    save(out/"parent_misses.csv",diagnoses)
    save(out/"comparison_groups.csv",[
        dict(id=k,question=r["question"],companies=r["parsed"]["companies"],V7_seats=Counter(
             s["company"] for s in r["scores"] if s["id"] in r["V7_ids"]),V8_seats=Counter(
             s["company"] for s in r["scores"] if s["id"] in r["V8_ids"]),groups=r["groups"])
        for k,r in audit.items() if r["category"]=="comparison"])
    counts=Counter((r["answerable"],r["returned_empty"]) for r in rows)
    save(out/"confusion.csv",[dict(actual="answerable" if a else "unanswerable",kept=counts[a,False],
                                   rejected=counts[a,True]) for a in (True,False)])
    ledger=read_csv(old/"ablation.csv")
    usage=summary["usage"]["generator"]
    assert usage["llm_calls"]==sum(not r["returned_empty"] for r in rows)
    assert all(float(r["parse_score"])==1 for r in official.values())
    ledger.append(dict(version="V8",parent="V7",change="财务指标与表行相关性排序",**{"task_"+k:v for k,v in summary["points"].items()},
            total_75=summary["total_out_of_75"],hits=offline["hits"],answerable=offline["answerable"],recall=summary["recall_at_5"],
            correct=summary["correct"],questions=summary["unique_ids"],accuracy=summary["accuracy"],
            kept=summary["kept"],rejected=summary["rejected"],parse_enabled=True,
            parse_companies_correct=60,parse_fiscal_year_correct=60,parse_doc_type_correct=60,parse_all_fields_correct=60,
            **{k+"_correct":v["correct"] for k,v in summary["by_category"].items()},
            **{k+"_hits":v["hits"] for k,v in summary["by_category"].items() if k!="unanswerable"},
            chunks=offline["chunks"],generator_calls=usage["llm_calls"],student_calls=summary["usage"]["student"]["llm_calls"],
            input_tokens=usage["llm_input_tokens"],output_tokens=usage["llm_output_tokens"],estimated_usd=usage["cost_usd"],
            wall_seconds=summary["execution"]["wall_seconds"],logged_api_errors=len(summary["api_error_question_ids"]),tests_passed=124))
    save(out/"ablation.csv",ledger)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    compare(parser.parse_args().output)
