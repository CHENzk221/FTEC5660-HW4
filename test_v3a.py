"""Role-based parsing on fictional subjects, independent of an index or dataset."""
import ast
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import run_ablation as ab

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
hw = ab.load_candidate(ab.materialize("V3a"))


class QueryTests(unittest.TestCase):
    def check(self, question, names, year=None, kind="annual_report"):
        result = hw.parse_query(question)
        self.assertEqual(set(result), {"companies", "fiscal_year", "doc_type"})
        self.assertEqual({hw.company_key(n) for n in result["companies"]},
                         {hw.company_key(n) for n in names})
        self.assertEqual((result["fiscal_year"], result["doc_type"]), (year, kind))

    def test_unknown_possessive_and_suffix(self):
        self.check("What was Umber Basin Logistics Ltd.’s gross margin in FY2032?",
                   ["Umber Basin Logistics"], 2032)

    def test_punctuation_and_lowercase_roles(self):
        self.check("How much did o'brien-star labs report in FY2031?", ["O'Brien-Star Labs"], 2031)
        self.check("Where is Delta & Fen Corp. headquartered?", ["Delta & Fen"])
        self.check("What was fir ridge systems' expense in 2030?", ["Fir Ridge Systems"],2030)

    def test_two_similar_companies(self):
        self.check("Which business grew faster: Umber Basin Power or Umber Basin Ports?",
                   ["Umber Basin Ports", "Umber Basin Power"])
        self.check("Between Alder Forge and Frost Peak, which had more cash in FY2033?",
                   ["Alder Forge","Frost Peak"],2033)

    def test_broker_and_forward_year(self):
        self.check("What FY2034 revenue does Bronze Tree Analytics forecast for Ash Fen Solar, in dollars?",
                   ["Ash Fen Solar"],2034,"research_report")
        self.check("What rating did Atlas Street assign to Red Peak Logistics?",
                   ["Red Peak Logistics"],kind="research_report")

    def test_auditor_and_person_are_sources(self):
        self.check("Had Grey & Shore audited East Pier Energy by 2031?",["East Pier Energy"],2031)
        self.check("Who succeeded Mara Lane as CFO at Dune Ferry Ltd.?",["Dune Ferry"])

    def test_call_more_specific_than_forecast(self):
        self.check("On its earnings call, what forecast did Terra Vale provide for FY2035?",
                   ["Terra Vale"],2035,"earnings_call")

    def test_year_absence_date_and_out_of_contract(self):
        self.check("In which city is Indigo Stone headquartered?",["Indigo Stone"])
        self.check("How much did Indigo Stone hold at 31 December 2030?",["Indigo Stone"],2030)
        self.assertIsNone(hw.parse_query("Compare FY2030 with FY2031")["fiscal_year"])

    def test_compound_issuer_and_broker_direct_object(self):
        self.check("What rating did Bronze Tree give Vale and Flint?", ["Vale and Flint"],kind="research_report")
        self.check("Of East Dunes and Grey Bay, which had higher margins?",["East Dunes","Grey Bay"])

    def test_no_question_or_index(self):
        for value in (None, "", 24):
            self.check(value,[])
        with patch.object(Path, "open", side_effect=AssertionError("file access")), \
             patch.object(hw, "make_llm", side_effect=AssertionError("model access")):
            self.check("What was Sand-Wave Motors' credit rating in FY2031?", ["Sand-Wave Motors"],2031)

    def test_only_parser_changes(self):
        before,after=[ab.materialize(v) for v in ("V1","V3a")]
        self.assertEqual(ab.protected(before),ab.protected(after))
        def defs(s):
            t=s.decode()
            return {n.name:ast.get_source_segment(t,n) for n in ast.parse(t).body if isinstance(n,ast.FunctionDef)}
        old,new=defs(before),defs(after)
        for f in old.keys()-{"parse_query"}:
            self.assertEqual(old[f],new[f],f)
