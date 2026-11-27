"""Synthetic counterexamples for an additive document-type preference."""
import ast
import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import run_ablation as ab

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
hw = ab.load_candidate(ab.materialize("V4"))
parent = ab.load_candidate(ab.materialize("V3b"))
ANNUAL, CALL, RESEARCH = "annual_report", "earnings_call", "research_report"


def doc(kind, company="Cinder Loom Ltd.", year=2031):
    return hw.Document(page_content="An original passage.", metadata={
        "doc_type":kind,"company":company,"source":company+".html","fiscal_year":year})


def order(scores, kinds, target, companies=("Cinder Loom",)):
    return hw._type_order([doc(k) for k in kinds], list(range(len(kinds))), scores,
                          {"companies":list(companies),"doc_type":target})


class TypeTests(unittest.TestCase):
    def test_explicit_types_and_weaker_annual_prior(self):
        # With eleven items P10=0 and P90=8 exactly. Bonus is 1 or 0.5.
        scores=[8,.0,0,0,0,0,0,0,7.25,8,12]
        for target,other,win in [(CALL,ANNUAL,True),(RESEARCH,ANNUAL,True),(ANNUAL,CALL,False)]:
            kinds=[other]*len(scores); kinds[8]=target
            ranked=order(scores,kinds,target)
            self.assertEqual(ranked.index(8)<ranked.index(0),win)
            self.assertEqual(ranked[0],10)
        scores[8]=7.75
        self.assertLess(order(scores,[CALL]*8+[ANNUAL,CALL,CALL],ANNUAL).index(8),2)

    def test_negative_and_mixed_sign_scores(self):
        self.assertEqual(order([-1.01,-1,-4,-9,-16],[CALL,RESEARCH,ANNUAL,ANNUAL,ANNUAL],CALL)[0],0)
        self.assertEqual(order([0.0,0.1,-2,-3,5],[CALL,RESEARCH,ANNUAL,ANNUAL,ANNUAL],CALL)[:2],[4,0])

    def test_zero_flat_and_flat_central_deciles(self):
        for value in (0,6,-7):
            self.assertEqual(order([value]*7,[RESEARCH,CALL,ANNUAL,ANNUAL,CALL,CALL,CALL],CALL),list(range(7)))
        self.assertEqual(order([0]*10+[10],[RESEARCH]+[CALL]*10,CALL),[10,*range(10)])

    def test_positive_scale_and_translation_invariance(self):
        raw=[2,3.06,3.05,1,-4,8]
        kinds=[ANNUAL,ANNUAL,CALL,CALL,RESEARCH,RESEARCH]
        expected=order(raw,kinds,CALL)
        for factor,offset in [(1000,0),(.01,8),(1,-50)]:
            self.assertEqual(order([factor*s+offset for s in raw],kinds,CALL),expected)

    def test_adjusted_tie_keeps_candidate_order(self):
        raw=[0]*8+[7,8,10]
        # P90=8 and the call bonus is 1. The tied adjusted scores follow corpus order.
        self.assertEqual(order(raw,[ANNUAL]*8+[CALL,ANNUAL,ANNUAL],CALL)[:3],[10,8,9])
        self.assertEqual(order([0]*8+[8,7,10],[ANNUAL]*9+[CALL,ANNUAL],CALL)[:3],[10,8,9])

    def test_invalid_type_empty_subject_or_single_candidate(self):
        for kind in (None,"unrecognized",[]):
            self.assertEqual(order([0,1,3],[CALL,ANNUAL,RESEARCH],kind),[2,1,0])
        self.assertEqual(order([.99,1,-6],[CALL,ANNUAL,RESEARCH],CALL,companies=()),[1,0,2])
        self.assertEqual(order([4],[CALL],CALL),[0])
        self.assertEqual(hw._type_order([doc(CALL),doc(RESEARCH)],[0,1],[1,2],{"companies":["Leaf"]}),[1,0])

    def test_global_scores_original_chunks_and_mixed_top_five(self):
        chunks=[doc(CALL),doc(RESEARCH),doc(ANNUAL),doc(CALL),doc(ANNUAL),doc(RESEARCH),doc(CALL)]
        q="On its earnings call, what did Cinder Loom announce?"
        model=Mock();model.get_scores.return_value=[.1,25,4,4,8,16,5]
        with patch.object(Path,"open",side_effect=AssertionError("file read")), \
             patch.object(hw,"make_llm",side_effect=AssertionError("LLM")):
            result=hw.retrieve((chunks,model),q)
        model.get_scores.assert_called_once_with(q.lower().split())
        self.assertEqual(len(result),5)
        self.assertIs(result[0],chunks[1])
        self.assertTrue(any(c.metadata["doc_type"]==CALL for c in result))
        self.assertTrue(all(any(c is original for original in chunks) for c in result))

    def test_issuer_scopes_union_and_global_fallback(self):
        cs=[doc(ANNUAL),doc(CALL),doc(ANNUAL,"Cinder Lens plc"),doc(CALL,"Ice Lake Inc.")]
        fixtures=[("What was Cinder Loom's revenue?",{0,1}),
                  ("Which company grew: Cinder Loom or Cinder Lens?",{0,1,2}),
                  ("How much did Cinder Loop earn?",{0,1,2,3}),
                  ("Which grew faster: Cinder Loom or Cinder Loop?",{0,1,2,3})]
        for q,indices in fixtures:
            self.assertEqual(hw._issuer_scope(cs,q),parent._issuer_scope(cs,q))
            result=hw.retrieve(hw.build_index(cs),q)
            self.assertEqual(set(map(id,result)),{id(cs[i]) for i in indices})

    def test_year_metadata_and_parsed_year_cannot_change_order(self):
        cs=[doc(CALL),doc(ANNUAL),doc(RESEARCH)]
        model=Mock();model.get_scores.return_value=[2.01,2,0]
        q="What was Cinder Loom's operating margin?"
        ids=lambda: list(map(id,hw.retrieve((cs,model),q)))
        baseline=ids()
        for c in cs: c.metadata["fiscal_year"]=2043
        with patch.object(hw,"parse_query",return_value={"doc_type":ANNUAL,"companies":["Cinder Loom"],"fiscal_year":2043}):
            self.assertEqual(ids(),baseline)

    def test_frozen_history_and_only_retrieval_delta(self):
        def defs(source):
            text=source.decode()
            return {n.name:ast.get_source_segment(text,n) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
        base=defs(ab.materialize("V3b"));v4=defs(ab.materialize("V4"))
        self.assertEqual(set(v4)-set(base),{"_type_order"})
        for name in base.keys()-{"retrieve"}:
            self.assertEqual(base[name],v4[name],name)
        for v in ab.VERSIONS:
            src=ab.materialize(v)
            self.assertEqual((len(ab.protected(src)),ab.digest(ab.protected(src))),(20449,ab.PROTECTED_SHA))
        pins = {"B0":"1285fb6ba6e329b5b71a9d7b54c78cb3bd6a2fc439a8a2d2eee642fb9c368d07",
                "V1":"9f289eb861aca992da78e0058596a523338a49616a5be4608c38876026d5b4e8",
                "V2":"20829d9198c24559d7bbde2c219bb12dc0232e1a2356c9622a5333cf07438b13",
                "V3a":"099690b0ec82925a7120fb46fe8087a2037afe7182d3504d00a90e8d3bd107e2",
                "V3b":"28b123c2126ffbd162377d3b53367846366e2fd43df7acf10d3e7b7af42a86a4"}
        for version, pin in pins.items():
            self.assertEqual(ab.digest(ab.materialize(version)),pin)
