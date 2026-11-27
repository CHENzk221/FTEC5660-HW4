"""Evidence-year tests on invented issuers and fiscal periods."""
import ast
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import run_ablation as ab
os.environ["PYTHON_DOTENV_DISABLED"]="1"
v=ab.load_candidate(ab.materialize("V5"))
p=ab.load_candidate(ab.materialize("V4"))


def ask(body, question):
    return v._year_match(body,v._year_request(question,v.parse_query(question)))[0]


def doc(text, year=2032, company="Amber Spire Ltd.", kind="annual_report"):
    return v.Document(page_content=text,metadata={"source":"letter.html","company":company,
                      "doc_type":kind,"fiscal_year":year})


class EvidenceYearTests(unittest.TestCase):
    def test_prior_year_column_and_two_valid_report_vintages(self):
        q="What was Amber Spire's revenue for FY2031?"
        cs=[doc("Revenue | 2032: 700 | 2031: 680",2032),
            doc("Revenue | 2031: 680 | 2030: 620",2031)]
        self.assertTrue(all(ask(c.page_content,q)==1 for c in cs))
        result=v.retrieve(v.build_index(cs),q)
        self.assertEqual({id(c) for c in result},set(map(id,cs)))

    def test_actual_estimate_and_forecast_horizon(self):
        mixed="Revenue | FY 2031A: 44 | FY2032E: 51 | FY2033E: 58"
        for year in (2032,2033):
            self.assertEqual(ask(mixed,f"What was the revenue forecast for Amber Spire in FY{year}?"),1)
            self.assertEqual(ask(mixed,f"What was Amber Spire's revenue in FY{year}?"),0)
        self.assertEqual(ask(mixed,"What was Amber Spire's revenue in FY2031?"),1)
        self.assertEqual(ask(mixed,"What was the revenue forecast for Amber Spire in FY2031?"),0)

    def test_prior_current_estimates_and_revisions(self):
        prev="Revenue | Prior FY 2035E forecast: 32"
        curr="Revenue | Updated FY2035E: 36"
        q1="What was Amber Spire's previous FY2035 revenue forecast?"
        q2="What is Amber Spire's revised FY2035 revenue forecast?"
        self.assertEqual((ask(prev,q1),ask(curr,q1),ask(prev,q2),ask(curr,q2)),(1,0,0,1))
        revision="We raised our FY2035 revenue forecast from USD 32 million to USD 36 million."
        self.assertEqual((ask(revision,q1),ask(revision,q2)),(.5,.5))

    def test_call_guidance_in_an_earlier_report(self):
        q="What revenue growth guidance did Amber Spire provide for FY2033?"
        text="For FY 2033 we expect revenue growth of 7 percent."
        cs=[doc(text,2032,kind="earnings_call"),doc("Report for FY2033",2033)]
        self.assertEqual((ask(text,q),ask(cs[1].page_content,q)),(.5,0))
        self.assertIn(cs[0],v.retrieve(v.build_index(cs),q))

    def test_complete_dates_in_headers_and_financial_sentences(self):
        q="What was Amber Spire's revenue in FY2032?"
        for date in ("31 December 2032","December 31, 2032"):
            self.assertEqual(ask(f"Revenue | {date}: 41.3",q),1)
            self.assertEqual(ask(f"Revenue for the year ended {date} was USD 41.3 million.",q),.5)

    def test_nonfinancial_and_numeric_lookalikes(self):
        q="What was Amber Spire's revenue in FY2032?"
        for body in ("Founded in 2032 with revenue of 50 million.", "Copyright 2032. Revenue was 80.",
                     "Published 31 December 2032: Revenue was 72 million.",
                     "The director joined in 2032 with revenue of 20 million.",
                     "Revenue | FY2030: 2032", "Revenue was 2032 million.",
                     "Revenue | Date of publication 2032: 50", "Revenue | USD 2032: 50",
                     "Revenue | report date 31 December 2032: 72", "Revenue | 2032 | 2031",
                     "Revenue for the year ended 31 December 2032.", "FY2032"):
            self.assertEqual(ask(body,q),0,body)
        self.assertEqual(ask("Revenue in FY2032 was USD 2031 million.",q),.5)

    def test_local_row_or_clause_and_repetition(self):
        q="What was Amber Spire's operating profit in FY2032?"
        for body in ("Net income | 2032: 49\nOperating profit | 2031: 44",
                     "Operating profit rose to 49, while revenue in FY2032 was 91.",
                     "Operating profit was 49 in 2031 and 56 in 2032."):
            self.assertEqual(ask(body,q),0)
        row="Operating profit | 2032: 49 | 2031: 44"
        self.assertEqual(ask((row+"\n")*20,q),1)

    def test_no_year_or_reliable_period_reproduces_parent(self):
        cs=[doc("Profit | FY2031A: 36"),doc("Forecast for the group",kind="research_report"),
            doc("Copyright 2034",2034,kind="earnings_call")]
        idx=v.build_index(cs)
        for q in ("Where is Amber Spire headquartered?","What was Amber Spire's profit in FY2034?"):
            self.assertEqual(list(map(id,v.retrieve(idx,q))),list(map(id,p.retrieve(idx,q))))

    def test_score_sign_scale_and_bounded_bonus(self):
        cs=[doc(str(i)) for i in range(7)]
        ids=list(range(7));parsed={"companies":["Amber Spire"],"doc_type":"annual_report"}
        strengths=dict.fromkeys(ids,0);strengths[0]=1
        for raw in ([-.2,-.1,-3,-4,9,5,2],[-6,-5.9,-10,-20,-1,-2,-3]):
            order=v._type_order(cs,ids,raw,parsed,strengths)
            self.assertLess(order.index(0),order.index(1))
            self.assertEqual(order[0],4)
            self.assertEqual(order,v._type_order(cs,ids,[100*s-3 for s in raw],parsed,strengths))
        self.assertEqual(v._type_order(cs,ids,[0]*7,parsed,strengths),ids)
        self.assertEqual(v._type_order(cs,ids,[-4]*7,parsed,strengths),ids)

    def test_union_globals_original_chunks_and_no_data_or_model_access(self):
        cs=[doc("Cash | FY2031A: 50",2032,company=name) for name in
            ["Amber Spire Ltd."]*4+["Flint Haven Inc."]*4+["Granite Isle Ltd."]]
        idx=v.build_index(cs);saved=[(c.page_content,dict(c.metadata)) for c in cs]
        for q in ("Which had more cash in FY2031: Amber Spire or Flint Haven?",
                  "How much cash did Amber Spiral hold in FY2031?"):
            with patch.object(Path,"open",side_effect=AssertionError("unexpected file")), \
                 patch.object(v,"make_llm",side_effect=AssertionError("LLM")):
                self.assertEqual(v._issuer_scope(cs,q),p._issuer_scope(cs,q))
                top=v.retrieve(idx,q)
            self.assertEqual(len(top),5)
            self.assertTrue(all(any(c is x for x in cs) for c in top))
        self.assertEqual(saved,[(c.page_content,dict(c.metadata)) for c in cs])
        self.assertEqual(v.retrieve(v.build_index([]),"What happened in FY2030?"),[])

    def test_parent_base_order_and_frozen_functions(self):
        cs=[doc("A"),doc("B",kind="earnings_call"),doc("C",kind="research_report")]
        for kind in ("annual_report","earnings_call","research_report"):
            parsed={"companies":["Amber Spire"],"doc_type":kind}
            self.assertEqual(v._type_order(cs,[0,1,2],[.1,-.1,1],parsed),p._type_order(cs,[0,1,2],[.1,-.1,1],parsed))
        def defs(s):
            t=s.decode()
            return {n.name:ast.get_source_segment(t,n) for n in ast.parse(t).body if isinstance(n,ast.FunctionDef)}
        a,b=map(lambda name:defs(ab.materialize(name)),("V4","V5"))
        for fn in a.keys()-{"_type_order","retrieve"}: self.assertEqual(a[fn],b[fn],fn)
        self.assertEqual(v.TYPE_WEIGHTS,p.TYPE_WEIGHTS)
        self.assertEqual(ab.digest(ab.materialize("V4")),"2ee51f873cec42e1d4ba02ae79f818b088a051b4eca986c6596df83f9e0e5aeb")
        for name in ab.VERSIONS:
            protected=ab.protected(ab.materialize(name))
            self.assertEqual((len(protected),ab.digest(protected)),(20449,ab.PROTECTED_SHA))
