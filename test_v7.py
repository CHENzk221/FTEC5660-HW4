"""Synthetic negative evidence, conservative keeps and equivalence to frozen V6."""
import ast
import os
import unittest
from unittest.mock import patch

import run_ablation as ab

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
v = ab.load_candidate(ab.materialize("V7"))
parent = ab.load_candidate(ab.materialize("V6"))
ISSUER = "Aster Loom Ltd."
OLD = "What was Aster Loom's operating income in FY2030, in USD millions?"
TABLE = "Operating income | FY2035A: 72 | FY2034A: 61"
ABSENT = "What was Aster Light's operating income in FY2030?"


def document(text, company=ISSUER, year=2035, source="annual"):
    return v.Document(page_content=text, metadata=dict(company=company,fiscal_year=year,
                       doc_type="annual_report",source=source))


class AbstentionTests(unittest.TestCase):
    def expect(self, chunks, question, reason):
        with patch("builtins.open", side_effect=AssertionError), patch.object(v,"make_llm",side_effect=AssertionError):
            self.assertEqual(v._abstention(chunks,question),reason)
            index=v.build_index(chunks)
            returned=v.retrieve(index,question)
            if reason in {"KEEP","UNCERTAIN"}:
                self.assertEqual(list(map(id,returned)),list(map(id,parent.retrieve(index,question))))
            else:
                self.assertEqual(returned,[])

    def test_unknown_similar_subject_requires_exact_entity(self):
        self.expect([document(TABLE)],ABSENT,"UNKNOWN_COMPANY")

    def test_legal_suffixes_case_and_ambiguous_subject(self):
        docs=[document("We reported revenue.")]
        for name in ("Aster Loom Limited","aster loom","Aster-Loom"):
            self.expect(docs,f"What was {name}'s revenue?","UNCERTAIN")
        self.expect(docs+[document("Letter","Aster Loom Inc.")],"What was Aster Loom's revenue?","UNCERTAIN")

    def test_empty_incomplete_and_acronym_are_kept(self):
        for q in ("","What was the value?","What was AL's revenue?","What was aster light's revenue?"):
            self.expect([document(TABLE)],q,"UNCERTAIN")

    def test_partial_comparison_and_coverage_in_peer_document(self):
        q="Which had higher revenue: Aster Loom or Aster Light?"
        self.expect([document(TABLE)],q,"UNKNOWN_COMPANY")
        docs=[document(TABLE),document("Peers: Aster-Light Limited",source="research"),
              document("Revenue | 2030: 32",source="research")]
        self.expect(docs,q,"UNCERTAIN")
        self.expect(docs,ABSENT,"UNCERTAIN")

    def test_prior_columns_and_relative_time_keep(self):
        self.expect([document(TABLE+"\nOperating income | FY2030A: 38")],OLD,"KEEP")
        for text in ("Two years prior operating profit was 14.","Across 2029–2032 the series was stable.",
                     "Profit for FY’30 was 16.","Audit fees were unchanged in the previous period."):
            self.expect([document(TABLE+"\n"+text)],OLD,"UNCERTAIN")

    def test_forward_estimates_and_call_guidance(self):
        for year in (2036,2037):
            q=f"What was Aster Loom's revenue forecast for FY{year}?"
            self.expect([document(f"Revenue | FY{year}E: 82")],q,"KEEP")
        q="What revenue growth guidance did Aster Loom provide for FY2036?"
        self.assertIn(v._abstention([document("We expect revenue growth of 9% in FY2036.")],q),{"KEEP","UNCERTAIN"})

    def test_older_series_and_incidental_background(self):
        for background in ("Founded in 2030.","Published on 2 May 2030.","Copyright 2030."):
            self.expect([document(TABLE+"\n"+background)],OLD,"MISSING_EVIDENCE_YEAR")
        self.expect([document(TABLE+"\nPublished on 2 May 2030, operating income was 32.")],OLD,"UNCERTAIN")

    def test_report_year_is_not_proof(self):
        self.expect([document("FY2035 financial statements.")],OLD,"UNCERTAIN")
        self.expect([document(TABLE,year=2030)],OLD,"UNCERTAIN")
        self.expect([document(TABLE)],"Who was Aster Loom's CFO at the end of FY2030?","UNCERTAIN")

    def test_before_first_period_but_peer_disclosure_in_other_chunk(self):
        peer="Cirrus Beacon plc"
        docs=[document(TABLE), document("Peers include Aster Loom.",peer,source="peer"),
              document("Operating income | 2030: 14",peer,source="peer")]
        self.expect(docs,OLD,"KEEP")

    def test_no_year_and_unseen_metric_are_insufficient(self):
        self.expect([document(TABLE)],"What was Aster Loom's operating income?","UNCERTAIN")
        self.expect([document(TABLE)],"What was Aster Loom's kiln utilization in FY2034?","UNCERTAIN")

    def test_explicit_issuer_denial_and_same_period(self):
        docs=[document("We do not disclose kiln utilization for FY2035.")]
        self.expect(docs,"What was Aster Loom's kiln utilization for FY2035?","UNDISCLOSED_METRIC")
        self.expect(docs,"What was Aster Loom's kiln utilization for FY2034?","UNCERTAIN")

    def test_different_measures_and_synonyms_keep(self):
        for statement,metric in (("operating profit margin","operating profit"),("cash flow","cash balance"),
                                 ("sales growth","sales"),("turnover","revenue")):
            docs=[document(f"We do not disclose {statement} for FY2035.")]
            self.expect(docs,f"What was Aster Loom's {metric} for FY2035?","UNCERTAIN")
        docs=[document("We do not disclose sales for FY2035.\nTurnover reached 540.")]
        self.expect(docs,"What was Aster Loom's sales for FY2035?","UNCERTAIN")

    def test_zero_score_and_evidence_outside_five(self):
        q=OLD
        docs=[document("Plain unrelated passage.") for _ in range(7)]+[document("Operating income | FY2030A: 21")]
        from unittest.mock import Mock
        model=Mock()
        model.get_scores.return_value=[0]*len(docs)
        with patch("builtins.open", side_effect=AssertionError):
            actual=v.retrieve((docs,model),q)
        self.assertEqual(list(map(id,actual)),list(map(id,docs[:5])))
        self.assertEqual(v._abstention(docs,q),"KEEP")

    def test_empty_skips_model_construction_and_invocation(self):
        with patch.object(v,"_chat",side_effect=AssertionError):
            self.assertEqual(v.generate(ABSENT,v.retrieve(v.build_index([document(TABLE)]),ABSENT)),"NOT_FOUND")

    def test_frozen_parent_retrieval_and_all_snapshots(self):
        def tree(version):
            return {n.name:n for n in ast.parse(ab.materialize(version)).body if isinstance(n,ast.FunctionDef)}
        a,b=tree("V6"),tree("V7")
        for name,n in a.items():
            if name=="retrieve":
                guard=b[name].body.pop(1)
                self.assertIsInstance(guard,ast.If)
                self.assertEqual(ast.unparse(guard.body[0]),"return []")
            self.assertEqual(ast.dump(n),ast.dump(b[name]))
        for ver in ab.VERSIONS:
            self.assertEqual(ab.protected(ab.materialize(ver)),ab.protected(ab.materialize("V6")))
